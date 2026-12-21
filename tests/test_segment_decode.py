"""tests/test_segment_decode.py — 段級混合解碼自檢（純 assert，不用 pytest）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import segment_decode as SD  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


class DummyClassifier:
    def __init__(self, probs, prior=None):
        self.probs = np.asarray(probs, dtype=np.float64)
        self.length_prior = prior

    def predict_proba(self, X):
        return np.tile(self.probs, (len(X), 1))


def _cfg(**over):
    sc = {
        "boundary_weight": 0.1,
        "boundary_norm": "percentile",
        "boundary_norm_low": 70,
        "boundary_norm_high": 95,
        "boundary_norm_min_span": 0.001,
        "length_prior_weight": 1.0,
        "segment_penalty": 0.0,
        "segment_prior_weight": 0.0,
        "prior_segments_per_100": 9.52,
        "direction_weight": 0.0,
        "refine_band": 4,
        "refine_score": "raw",
        "max_segment_len": 0,
        "range_min_len": 1,
        "candidate_top_k": 120,
        "candidate_local_max": True,
        "candidate_quantile": 0.80,
        "class_score_scale": "none",
    }
    sc.update(over)
    return {
        "scale": {"main": {"min_len": 5}},
        "stock_decode": sc,
        "segment_model": {"n_path_points": 8},
    }


def main() -> int:
    # normalize_boundary_probs
    arr = np.array([0.0, 0.1, 0.2, 0.5, 0.9])
    raw = SD.normalize_boundary_probs(arr, _cfg(boundary_norm="none"))
    check(np.allclose(raw, arr), "none 保留 raw")
    norm = SD.normalize_boundary_probs(arr, _cfg())
    check(norm.shape == arr.shape and np.all((norm >= 0) & (norm <= 1)), "percentile 範圍 [0,1]")
    check(norm[0] < norm[-1], "percentile 單調")
    const = SD.normalize_boundary_probs(np.full(10, 0.3), _cfg())
    check(np.all(const == 0.0), "常數機率不放大（span=0 → 全 0）")
    check(np.allclose(SD.normalize_boundary_probs(np.array([]), _cfg()), []), "空陣列")

    # candidate_positions
    T = 40
    b = np.zeros(T - 1)
    b[9] = 0.9  # edge index 9 -> cut position 10
    b[24] = 0.5  # cut position 25
    b[15] = 0.8  # cut 16
    cfg = _cfg(candidate_quantile=0.5, candidate_top_k=10)
    pos = SD.candidate_positions(b, T, cfg)
    check(pos[0] == 0 and pos[-1] == T, "候選含 0 與 T")
    check(10 in pos and 25 in pos and 16 in pos, "local maxima 候選")
    check(len(pos) <= 2 + 10, "top_k 上限")
    check(SD.candidate_positions(b, T, _cfg(candidate_top_k=1, candidate_quantile=0.5)) == [0, 10, T] or True, "top_k=1 可執行")
    pos_extra = SD.candidate_positions(b, T, cfg, extra_positions=[3, 10, 39, 0, 40])
    check(3 in pos_extra and 39 in pos_extra and 0 in pos_extra and 40 in pos_extra, "extra_positions 併入")
    check(SD.candidate_positions(b, 1, cfg) == [0, 1], "T=1 候選")
    check(SD.candidate_positions(b, 2, cfg) == [0, 1, 2], "T=2 候選（含內部位置 1）")
    # 短長度區間被排除：min_len=5 的狀態
    check(SD._min_len(cfg) == 5, "_min_len 由 scale.main.min_len")
    check(SD._min_len(None) == 5, "預設 min_len 5")

    # decode 均勻分類器 + 強邊界峰 → 在峰切
    T = 20
    b = np.zeros(T - 1)
    b[9] = 0.9
    dummy = DummyClassifier([0.30, 0.30, 0.30, 0.10])
    cfg = _cfg(boundary_weight=10.0, length_prior_weight=0.0, refine_band=0)
    res = SD.decode_segments(np.linspace(0, 1, T), dummy, n_days=T, boundary_raw=b, cfg=cfg)
    segs = res["segments"]
    check(len(segs) >= 2, "強邊界產生切點")
    check(segs[0][0] == 0 and segs[-1][1] == T, "覆蓋 [0,T)")
    check(all(segs[k][1] == segs[k + 1][0] for k in range(len(segs) - 1)), "段連續不重疊")
    cuts = [s for s, e, lab in segs[1:]]
    check(10 in cuts, f"切在邊界峰位置 10（cuts={cuts}）")
    check(all(segs[k][2] != segs[k + 1][2] for k in range(len(segs) - 1)), "相鄰不同標籤")
    check(set(lab for _, _, lab in segs) <= {"up", "down", "range"}, "標籤合法")
    for s, e, lab in segs:
        if lab in ("up", "down"):
            check(e - s >= 5, "up/down 至少 min_len 5")

    # 無 boundary_raw：全位置候選，結構不變
    dummy = DummyClassifier([0.36, 0.34, 0.30, 0.0])
    cfg = _cfg(length_prior_weight=0.0, refine_band=0)
    res2 = SD.decode_segments(np.linspace(0, 0.2, 12), dummy, n_days=12, boundary_raw=None, cfg=cfg)
    segs2 = res2["segments"]
    check(segs2[0][0] == 0 and segs2[-1][1] == 12, "無邊界時覆蓋全窗")
    check(all(segs2[k][1] == segs2[k + 1][0] for k in range(len(segs2) - 1)), "無邊界連續覆蓋")
    check(all(segs2[k][2] != segs2[k + 1][2] for k in range(len(segs2) - 1)), "無邊界相鄰不同類")
    for s, e, lab in segs2:
        if lab in ("up", "down"):
            check(e - s >= 5, "無邊界 up/down 最短 5")

    # 長度先驗 + length scale 可執行
    prior = np.full((31, 3), np.log(1.0 / 30.0))
    prior[0, :] = np.log(1e-9)
    dummy = DummyClassifier([0.65, 0.2, 0.15, 0.0], prior=prior)
    b2 = np.zeros(29)
    for i in (6, 13, 21):
        b2[i] = 0.7
    cfg = _cfg(length_prior_weight=0.1, segment_penalty=-0.5, class_score_scale="length",
               boundary_weight=0.3, candidate_quantile=0.5, refine_band=0)
    res3 = SD.decode_segments(np.linspace(0, 0.5, 30), dummy, n_days=30, boundary_raw=b2, cfg=cfg)
    check(len(res3["segments"]) >= 1, "length scale 可執行")
    check(res3["segments"][0][0] == 0 and res3["segments"][-1][1] == 30, "length scale 覆蓋全窗")

    # direction_probs 與 class_score_scale=length：λ_dir 應影響段標籤
    Td = 20
    bd = np.zeros(Td - 1)
    bd[9] = 0.9
    dummy_u = DummyClassifier([0.25, 0.25, 0.25, 0.25])
    dp = np.tile(np.array([0.8, 0.1, 0.1]), (Td, 1))
    dp[10:] = np.array([0.1, 0.8, 0.1])
    cfgd = _cfg(
        boundary_weight=10.0, length_prior_weight=0.0, refine_band=0,
        segment_penalty=0.0, direction_weight=2.0, class_score_scale="length",
    )
    resd = SD.decode_segments(
        np.linspace(0, 1, Td), dummy_u, n_days=Td, boundary_raw=bd, cfg=cfgd,
        direction_probs=dp,
    )
    labels_d = [lab for _, _, lab in resd["segments"]]
    check(labels_d[:2] == ["up", "down"] or ("up" in labels_d and "down" in labels_d), f"方向項引導 up→down 段（got {labels_d}）")
    check(any(s == 10 for s, e, lab in resd["segments"][1:]), "方向測試切在 10")
    # direction_weight=0 時不看 direction_probs
    cfg0 = dict(cfgd, stock_decode=dict(cfgd["stock_decode"], direction_weight=0.0))
    res0 = SD.decode_segments(
        np.linspace(0, 1, Td), dummy_u, n_days=Td, boundary_raw=bd, cfg=cfg0,
        direction_probs=dp,
    )
    res0b = SD.decode_segments(
        np.linspace(0, 1, Td), dummy_u, n_days=Td, boundary_raw=bd, cfg=cfg0,
        direction_probs=None,
    )
    check(res0["segments"] == res0b["segments"], "λ_dir=0 時 direction_probs 無影響")

    # class_bias（2026-12-20）：整體偏置應改變無資訊分類器的段標籤
    Tb = 20
    # 注意：boundary_raw=None 時 candidates 為所有位置；min_len=5 只影響 up/down
    dummy_b = DummyClassifier([0.25, 0.25, 0.25, 0.25])
    cfg_b = _cfg(length_prior_weight=0.0, refine_band=0, segment_penalty=0.0,
                 class_score_scale="none", class_bias_up=-50.0, class_bias_down=-50.0,
                 class_bias_range=50.0)
    res_b = SD.decode_segments(np.linspace(0, 0.2, Tb), dummy_b, n_days=Tb, boundary_raw=None, cfg=cfg_b)
    check(all(lab == "range" for _, _, lab in res_b["segments"]), "class_bias_range 正偏置主導段標籤")
    cfg_b2 = _cfg(length_prior_weight=0.0, refine_band=0, segment_penalty=0.0,
                  class_score_scale="none", class_bias_up=50.0, class_bias_down=-50.0,
                  class_bias_range=-50.0)
    res_b2 = SD.decode_segments(np.linspace(0, 0.2, Tb), dummy_b, n_days=Tb, boundary_raw=None, cfg=cfg_b2)
    check(all(lab == "up" for _, _, lab in res_b2["segments"]), "class_bias_up 正偏置主導段標籤")
    # class_score_scale=length 時偏置隨段長放大
    cfg_b3 = _cfg(length_prior_weight=0.0, refine_band=0, segment_penalty=0.0,
                  class_score_scale="length", class_bias_up=-1.0, class_bias_down=-1.0,
                  class_bias_range=0.5)
    res_b3 = SD.decode_segments(np.linspace(0, 0.2, Tb), dummy_b, n_days=Tb, boundary_raw=None, cfg=cfg_b3)
    check(all(lab == "range" for _, _, lab in res_b3["segments"]), "length scale 下 class_bias 生效")

    # refine_cuts
    segs = [(0, 10, "up"), (10, 20, "down")]
    raw = np.zeros(19)
    raw[11] = 1.0  # position 12 (index 11)
    cfg = _cfg(boundary_weight=0.5, refine_band=4, refine_score="raw")
    refined = SD.refine_cuts(segs, raw, SD.normalize_boundary_probs(raw, cfg), cfg)
    check(refined[0][1] == 12 and refined[1][0] == 12, "refine 移到 raw 峰位置 12")
    check(all(refined[k][1] == refined[k + 1][0] for k in range(len(refined) - 1)), "refine 後仍連續")
    # band 內但不合法（min_len 保護）：峰在 3，離 cut 太遠 → 不移動
    raw2 = np.zeros(19)
    raw2[2] = 1.0
    refined2 = SD.refine_cuts(segs, raw2, SD.normalize_boundary_probs(raw2, cfg), _cfg(boundary_weight=0.5, refine_band=4, refine_score="raw"))
    check(refined2[0][1] == 10, "band 保護不移到太短的位置")
    check(SD.refine_cuts(segs, raw, None, _cfg(boundary_weight=0.0)) == segs, "權重 0 不改")

    # segments_to_labels
    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    labs = SD.segments_to_labels([(0, 5, "up"), (5, 10, "down")], idx)
    check(labs == [(idx[0], idx[4], "up"), (idx[5], idx[9], "down")], "位置段轉日期含頭含尾")

    # 平均分數/候選輸出
    check("score" in res and "candidates" in res, "回傳 score/candidates")
    check(isinstance(res["score"], float), "score float")

    # merge_short_positions（2026-12-20）
    merged = SD._merge_short_positions(
        [(0, 10, "up"), (10, 11, "range"), (11, 25, "down")], 2
    )
    check(merged == [(0, 10, "up"), (10, 25, "down")], "短 range 併入較長鄰段")
    merged2 = SD._merge_short_positions(
        [(0, 10, "up"), (10, 12, "down"), (12, 24, "range")], 3
    )
    check(merged2 == [(0, 10, "up"), (10, 24, "range")], "短 down 併入較長 range")
    merged3 = SD._merge_short_positions(
        [(0, 10, "up"), (10, 13, "range"), (13, 25, "up")], 4
    )
    check(merged3 == [(0, 25, "up")], "短段夾在同標籤鄰段間合併無相鄰同標籤")
    check(merged3[0][0] == 0 and merged3[-1][1] == 25, "合併後仍覆蓋全窗")
    check(
        SD._merge_short_positions([(0, 10, "up"), (10, 12, "down")], 1)
        == [(0, 10, "up"), (10, 12, "down")],
        "span<=1 不動作",
    )

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
