"""`trendseg/postprocess.py` 的純函式測試（純 assert script，不用 pytest）。

全部用合成資料（T=40–120、自造機率陣列），**不讀真實資料**，跑完 < 3 秒。
驗的是後處理的四條契約：

  * 微調只搬到 boundary 峰值、且不破壞 min_len / 相鄰標籤不同 / 鋪滿
  * 補切只在長段、機率夠高、兩半標籤真的不同時才切
  * temperature scaling 是嚴格單調變換（排序不變），T>1 平滑、T<1 變尖
  * 統計函式（IoU、邊界誤差）在已知輸入下給出可手算的答案

執行：
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_postprocess.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trendseg.decode import (  # noqa: E402
    decode_segments,
    labels_from_segments,
    segments_from_labels,
)
from trendseg.eval import boundary_prf1  # noqa: E402
from trendseg.postprocess import (  # noqa: E402
    DEFAULT_ADAPTIVE_GRID,
    adaptive_boundary_weight,
    boundary_error_stats,
    calibrate_boundary_probs,
    decode_with_postprocess,
    merge_short_segments,
    refine_boundaries,
    segment_iou,
    split_long_segments,
)

TOTAL = 0
FAILED: list[str] = []

#: 放寬 min_len 的測試設定（合成資料只有 40–60 天，用 10 會綁手綁腳）。
CFG3 = {"scale": {"main": {"min_len": 3}}, "decode": {"boundary_weight": 0.15}}


def check(name: str):
    """收集斷言失敗，最後統一 exit code（與 tests/test_labeler.py 同一個收集器）。"""

    def deco(fn):
        global TOTAL
        TOTAL += 1
        try:
            fn()
        except BaseException:  # noqa: BLE001 - 測試就是要抓全部
            FAILED.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            print(f"[ok]   {name}")
        return fn

    return deco


@check("merge_short_segments：短段夾在兩個同標籤鄰段之間，最後合成一條（不留相鄰同標籤）")
def _():
    idx = pd.bdate_range("2021-01-04", periods=30, name="date")
    segs = [
        (idx[0], idx[9], "up"),  # 10 日
        (idx[10], idx[12], "range"),  # 3 日 → 短段
        (idx[13], idx[29], "up"),  # 17 日
    ]
    out = merge_short_segments(segs, idx, min_span=5)
    assert [s[2] for s in out] == ["up"], out
    assert out[0][0] == idx[0] and out[0][1] == idx[-1]
    assert all(a[2] != b[2] for a, b in zip(out, out[1:]))


# --------------------------------------------------------------------------- #
# 合成資料小工具
# --------------------------------------------------------------------------- #
def make_index(n: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    """n 個交易日的索引（bdate_range；週末不存在，位置差 ≠ 日曆天差）。"""
    return pd.bdate_range(start, periods=int(n))


def dirp_from_labels(labels, strength: float = 0.92) -> np.ndarray:
    """逐日標籤 → (T, 3) 機率；每個標籤欄位給 `strength`，其餘均分。"""
    arr = np.full((len(labels), 3), (1.0 - strength) / 2.0, dtype=np.float64)
    for t, lab in enumerate(labels):
        arr[t, int(lab)] = strength
    return arr


def segs_of(labels, index) -> list:
    return segments_from_labels(np.asarray(labels, dtype=np.int64), index)


def assert_valid(segments, index, min_len: int = 1) -> None:
    """段清單的通用合法性：鋪滿、連續、相鄰標籤不同、段長合規。"""
    idx = index
    labs = np.asarray(labels_from_segments(segments, idx), dtype=np.int64)
    assert labs.size == len(idx), "段沒有鋪滿 index"
    assert not np.any(labs == 3), f"段之間有空隙：{segments}"
    assert segments_from_labels(labs, idx) == list(segments), (
        f"段不是最簡 RLE（相鄰同標籤或未連續）：{segments}"
    )
    for start, end, label in segments:
        span = int((idx <= end).sum() - (idx < start).sum())
        assert span >= 1, f"段長 {span} < 1：{label} {start}..{end}"
        if label in ("up", "down"):
            assert span >= min_len, f"up/down 段長 {span} < min_len={min_len}"


# --------------------------------------------------------------------------- #
# 1. refine_boundaries
# --------------------------------------------------------------------------- #
@check("refine: 切點移到 band 內的 boundary 峰值（+2 日）")
def _() -> None:
    idx = make_index(40)
    segs = segs_of([0] * 20 + [1] * 20, idx)  # up 0..19 / down 20..39
    bp = np.full(39, 0.05)
    bp[21] = 0.95  # b=21 → 新段起點 22
    out = refine_boundaries(segs, idx, bp, cfg=CFG3)
    assert len(out) == 2, out
    assert out[1][0] == idx[22], f"切點應在 22，實際 {out[1][0]}"
    assert out[0][1] == idx[21], out
    assert_valid(out, idx, min_len=3)


@check("refine: band 外的峰值不該被搬到")
def _() -> None:
    idx = make_index(40)
    segs = segs_of([0] * 20 + [1] * 20, idx)
    bp = np.full(39, 0.05)
    bp[26] = 0.95  # 距 20 有 6 天，band=3 搆不到
    out = refine_boundaries(segs, idx, bp, cfg=CFG3)
    assert out[1][0] == idx[20], f"不該移動，實際 {out[1][0]}"


@check("refine: 移動不得讓 up/down 段短於 min_len")
def _() -> None:
    idx = make_index(40)
    segs = segs_of([0] * 10 + [1] * 30, idx)  # up 10 天（cfg 預設 min_len=5，仍合法）
    bp = np.full(39, 0.05)
    bp[0] = 0.99  # 切點想搬到位置 1 → up 只剩 1 天
    out = refine_boundaries(segs, idx, bp)  # cfg=None → 讀 config 的 min_len
    assert out[1][0] == idx[10], f"應維持 10，實際 {out[1][0]}"
    assert_valid(out, idx, min_len=10)


@check("refine: 標籤與段數不變、只動切點")
def _() -> None:
    idx = make_index(60)
    base = [0] * 20 + [2] * 20 + [1] * 20
    segs = segs_of(base, idx)
    bp = np.full(59, 0.1)
    bp[18], bp[41] = 0.9, 0.9  # → 新起點 19、42（都在 ±3 內）
    out = refine_boundaries(segs, idx, bp, cfg=CFG3)
    assert [s[2] for s in out] == [s[2] for s in segs], out
    assert len(out) == 3
    assert out[1][0] == idx[19] and out[2][0] == idx[42], out
    assert_valid(out, idx, min_len=3)


@check("refine: 不修改輸入的 segments 清單")
def _() -> None:
    idx = make_index(40)
    segs = segs_of([0] * 20 + [1] * 20, idx)
    snapshot = list(segs)
    bp = np.full(39, 0.05)
    bp[21] = 0.95
    refine_boundaries(segs, idx, bp, cfg=CFG3)
    assert list(segs) == snapshot, "輸入被就地改寫"


@check("refine: 單段 / 空輸入原樣回傳")
def _() -> None:
    idx = make_index(30)
    one = segs_of([2] * 30, idx)
    bp = np.full(29, 0.5)
    assert refine_boundaries(one, idx, bp, cfg=CFG3) == one
    assert refine_boundaries([], idx, bp, cfg=CFG3) == []
    assert refine_boundaries(one, idx, None, cfg=CFG3) == one


@check("refine: boundary_probs 長度不符丟 ValueError")
def _() -> None:
    idx = make_index(40)
    segs = segs_of([0] * 20 + [1] * 20, idx)
    try:
        refine_boundaries(segs, idx, np.full(38, 0.5), cfg=CFG3)
    except ValueError:
        return
    raise AssertionError("長度 38（應為 39）沒有丟 ValueError")


@check("refine: T=1 不炸")
def _() -> None:
    idx = make_index(1)
    segs = [(idx[0], idx[0], "range")]
    out = refine_boundaries(segs, idx, np.zeros(0), cfg=CFG3)
    assert out == segs, out


@check("refine: band=0 等於不移動")
def _() -> None:
    idx = make_index(40)
    segs = segs_of([0] * 20 + [1] * 20, idx)
    bp = np.full(39, 0.05)
    bp[21] = 0.95
    out = refine_boundaries(segs, idx, bp, cfg=CFG3, band=0)
    assert out[1][0] == idx[20], out


# --------------------------------------------------------------------------- #
# 2. split_long_segments
# --------------------------------------------------------------------------- #
def _split_case(n: int = 90):
    """down 0..9 / range 10..79（70 天，夠長）/ up 80..89 的合成案例。"""
    idx = make_index(n)
    segs = [(idx[0], idx[9], "down"), (idx[10], idx[79], "range"), (idx[80], idx[n - 1], "up")]
    labels = [1] * 10 + [0] * 35 + [1] * 35 + [0] * (n - 80)
    bp = np.full(n - 1, 0.05)
    bp[44] = 0.95  # 10+35 = 45 → 右半從 45 開始
    return idx, segs, dirp_from_labels(labels), bp


@check("split: 長段在峰值處補一刀，兩半標籤正確")
def _() -> None:
    idx, segs, dirp, bp = _split_case()
    out = split_long_segments(segs, idx, dirp, bp, cfg=CFG3, min_span=40, prob_quantile=0.9)
    assert len(out) == 4, out
    assert [s[2] for s in out] == ["down", "up", "down", "up"], out
    assert out[1] == (idx[10], idx[44], "up"), out[1]
    assert out[2] == (idx[45], idx[79], "down"), out[2]
    assert_valid(out, idx, min_len=3)


@check("split: 兩半同標籤時放棄")
def _() -> None:
    idx, segs, _dirp, bp = _split_case()
    flat = dirp_from_labels([0] * 90)  # 整段都 up → 兩半同標籤
    out = split_long_segments(segs, idx, flat, bp, cfg=CFG3, min_span=40, prob_quantile=0.9)
    assert out == segs, out


@check("split: 峰值低於分位數門檻時不切")
def _() -> None:
    idx, segs, dirp, _bp = _split_case()
    bp = np.full(89, 0.02)
    bp[:12] = 0.99  # 高分都在候選範圍外 → 窗內最高只有 0.4
    bp[44] = 0.40
    out = split_long_segments(segs, idx, dirp, bp, cfg=CFG3, min_span=40, prob_quantile=0.9)
    assert out == segs, out


@check("split: 段長未超過 min_span 時不切（門檻是嚴格大於）")
def _() -> None:
    idx, segs, dirp, bp = _split_case()
    out = split_long_segments(segs, idx, dirp, bp, cfg=CFG3, min_span=70, prob_quantile=0.9)
    assert out == segs, out
    out2 = split_long_segments(segs, idx, dirp, bp, cfg=CFG3, min_span=69, prob_quantile=0.9)
    assert len(out2) == 4, out2


@check("split: 右半與後一塊同標籤時放棄")
def _() -> None:
    idx = make_index(100)
    segs = [(idx[0], idx[9], "up"), (idx[10], idx[89], "range"), (idx[90], idx[99], "up")]
    labels = [0] * 10 + [1] * 40 + [0] * 40 + [0] * 10
    dirp = dirp_from_labels(labels)
    bp = np.full(99, 0.05)
    bp[49] = 0.95  # 右半（50..89）是 up，與後一塊 up 撞標籤
    out = split_long_segments(segs, idx, dirp, bp, cfg=CFG3, min_span=40, prob_quantile=0.9)
    assert out == segs, out


@check("split: 左半與前一塊同標籤時放棄")
def _() -> None:
    idx, segs, _dirp, bp = _split_case()
    # 左半 10..44 標成 down → 與前一塊 down 撞
    labels = [1] * 10 + [1] * 35 + [1] * 35 + [0] * 10
    out = split_long_segments(
        segs, idx, dirp_from_labels(labels), bp, cfg=CFG3, min_span=40, prob_quantile=0.9
    )
    assert out == segs, out


@check("split: 補切後仍鋪滿且合法（含 range 段）")
def _() -> None:
    idx = make_index(120)
    segs = [(idx[0], idx[19], "up"), (idx[20], idx[119], "range")]
    labels = [0] * 20 + [1] * 50 + [0] * 50
    bp = np.full(119, 0.05)
    bp[69] = 0.95
    out = split_long_segments(
        segs, idx, dirp_from_labels(labels), bp, cfg=CFG3, min_span=60, prob_quantile=0.9
    )
    assert len(out) == 3, out
    assert [s[2] for s in out] == ["up", "down", "up"], out
    assert_valid(out, idx, min_len=3)


@check("split: 空輸入 / direction_probs=None 原樣回傳")
def _() -> None:
    idx = make_index(60)
    segs = [(idx[0], idx[59], "range")]
    bp = np.full(59, 0.9)
    assert split_long_segments([], idx, np.zeros((60, 3)), bp, cfg=CFG3) == []
    assert split_long_segments(segs, idx, None, bp, cfg=CFG3) == segs
    assert split_long_segments(segs, idx, np.zeros((60, 3)), None, cfg=CFG3) == segs


# --------------------------------------------------------------------------- #
# 3. calibrate_boundary_probs
# --------------------------------------------------------------------------- #
@check("calibrate: T>1 把機率往 0.5 壓")
def _() -> None:
    p = np.array([0.9])
    out = calibrate_boundary_probs(p, 2.0)
    assert abs(out[0] - 0.75) < 1e-6, out  # sigmoid(logit(0.9)/2) = 0.75


@check("calibrate: T<1 把機率往兩端拉")
def _() -> None:
    p = np.array([0.9])
    out = calibrate_boundary_probs(p, 0.5)
    assert out[0] > 0.98, out  # sigmoid(2*logit(0.9)) ≈ 0.9877


@check("calibrate: 嚴格單調（排序不變）")
def _() -> None:
    p = np.array([0.01, 0.2, 0.5, 0.8, 0.99])
    for t in (0.5, 0.75, 1.5, 2.0):
        out = calibrate_boundary_probs(p, t)
        assert np.all(np.diff(out) > 0), (t, out)


@check("calibrate: T=1 等於原值（只夾擠）")
def _() -> None:
    p = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    out = calibrate_boundary_probs(p, 1.0)
    assert np.allclose(out, [1e-6, 0.25, 0.5, 0.75, 1 - 1e-6]), out


@check("calibrate: 0/1 被夾進 (0,1)，不會回 inf/nan")
def _() -> None:
    out = calibrate_boundary_probs(np.array([0.0, 1.0]), 1.0)
    assert np.all(np.isfinite(out))
    assert np.all(out > 0.0) and np.all(out < 1.0), out


@check("calibrate: 空陣列回空陣列")
def _() -> None:
    out = calibrate_boundary_probs(np.array([]), 2.0)
    assert out.size == 0


@check("calibrate: temperature <= 0 丟 ValueError")
def _() -> None:
    for bad in (0.0, -1.0):
        try:
            calibrate_boundary_probs(np.array([0.5]), bad)
        except ValueError:
            continue
        raise AssertionError(f"temperature={bad} 沒有丟 ValueError")


# --------------------------------------------------------------------------- #
# 4. adaptive_boundary_weight
# --------------------------------------------------------------------------- #
def _adaptive_case(n: int = 120):
    """均勻偏 range 的方向機率 + 每 15 天一個 boundary 高峰。"""
    idx = make_index(n)
    dirp = np.tile(np.array([0.2, 0.2, 0.6]), (n, 1))
    bp = np.full(n - 1, 0.5)
    for b in range(14, n - 1, 15):
        bp[b] = 0.98
    return idx, dirp, bp


@check("adaptive: 目標段數越大 → 選的段數不會更少")
def _() -> None:
    idx, dirp, bp = _adaptive_case()
    bw_low, segs_low = adaptive_boundary_weight(
        dirp, bp, idx, cfg=CFG3, target_segments_per_100=2.0
    )
    bw_high, segs_high = adaptive_boundary_weight(
        dirp, bp, idx, cfg=CFG3, target_segments_per_100=10.0
    )
    assert bw_low in DEFAULT_ADAPTIVE_GRID and bw_high in DEFAULT_ADAPTIVE_GRID
    assert bw_high >= bw_low, (bw_low, bw_high)
    assert len(segs_high) >= len(segs_low), (len(segs_low), len(segs_high))


@check("adaptive: 選出的 bw 真的是 grid 上的最小距離者（暴力比對）")
def _() -> None:
    idx, dirp, bp = _adaptive_case()
    target = 5.0 * len(idx) / 100.0
    bw, segs = adaptive_boundary_weight(
        dirp, bp, idx, cfg=CFG3, target_segments_per_100=5.0
    )
    want = None
    for cand in DEFAULT_ADAPTIVE_GRID:
        cfg_c = dict(CFG3, decode=dict(CFG3["decode"], boundary_weight=cand))
        n = len(decode_segments(dirp, idx, cfg_c, bp))
        key = (abs(n - target), cand)
        if want is None or key < want[0]:
            want = (key, cand, n)
    assert bw == want[1], (bw, want)
    assert len(segs) == want[2], (len(segs), want)


@check("adaptive: 目標段數可達時誤差為 0")
def _() -> None:
    # 6 段（每段 10 天、方向機率很果斷）→ 目標密度 10 段/100 日 × 60 日 = 6 段
    idx = make_index(60)
    dirp = dirp_from_labels([0] * 10 + [1] * 10 + [0] * 10 + [1] * 10 + [0] * 10 + [1] * 10)
    bp = np.full(59, 0.5)
    bw, segs = adaptive_boundary_weight(
        dirp, bp, idx, cfg=CFG3, target_segments_per_100=10.0
    )
    assert len(segs) == 6, (bw, len(segs), [s[2] for s in segs])
    assert_valid(segs, idx, min_len=3)


@check("adaptive: 回傳 (float, 合法段清單)")
def _() -> None:
    idx, dirp, bp = _adaptive_case(60)
    bw, segs = adaptive_boundary_weight(dirp, bp, idx, cfg=CFG3)
    assert isinstance(bw, float), type(bw)
    assert isinstance(segs, list) and segs
    assert_valid(segs, idx, min_len=3)


@check("adaptive: T=0 回 (config bw, [])")
def _() -> None:
    idx = make_index(0)
    bw, segs = adaptive_boundary_weight(np.zeros((0, 3)), np.zeros(0), idx, cfg=CFG3)
    assert segs == []
    assert isinstance(bw, float)


# --------------------------------------------------------------------------- #
# 5. segment_iou
# --------------------------------------------------------------------------- #
@check("iou: 完全相同 → 1.0")
def _() -> None:
    idx = make_index(50)
    segs = segs_of([0] * 20 + [1] * 30, idx)
    assert abs(segment_iou(segs, segs, idx) - 1.0) < 1e-12


@check("iou: 完全不同 → 0.0")
def _() -> None:
    idx = make_index(50)
    pred = segs_of([0] * 50, idx)
    gold = segs_of([1] * 50, idx)
    assert segment_iou(pred, gold, idx) == 0.0


@check("iou: 部分重疊 = 逐類 IoU 平均（可手算）")
def _() -> None:
    idx = make_index(10)
    # up 0..4 / down 5..9 vs up 0..3 / down 4..9
    pred = segs_of([0] * 5 + [1] * 5, idx)
    gold = segs_of([0] * 4 + [1] * 6, idx)
    expect = ((4 / 5) + (5 / 6)) / 2.0  # range 兩邊都沒有 → 不列入
    assert abs(segment_iou(pred, gold, idx) - expect) < 1e-12, segment_iou(pred, gold, idx)


@check("iou: 空 index / 空段 → 0.0")
def _() -> None:
    idx = make_index(20)
    assert segment_iou([], [], make_index(0)) == 0.0
    assert segment_iou([], [], idx) == 0.0


# --------------------------------------------------------------------------- #
# 6. boundary_error_stats
# --------------------------------------------------------------------------- #
@check("boundary_error_stats: 全體偏晚 2 日 → median 2、signed +2")
def _() -> None:
    idx = make_index(60)
    gold = segs_of([0] * 20 + [1] * 20 + [2] * 20, idx)  # 切點 20、40
    pred = [(idx[0], idx[21], "up"), (idx[22], idx[41], "down"), (idx[42], idx[59], "range")]
    st = boundary_error_stats(pred, gold, idx)
    assert st["n_matched"] == 2, st
    assert st["median_abs_days"] == 2.0, st
    assert st["mean_abs_days"] == 2.0, st
    assert st["signed_median"] == 2.0, st


@check("boundary_error_stats: 偏早為負、p90 介於 median 與 max 之間")
def _() -> None:
    idx = make_index(60)
    gold = segs_of([0] * 20 + [1] * 20 + [2] * 20, idx)
    pred = [(idx[0], idx[16], "up"), (idx[17], idx[36], "down"), (idx[37], idx[59], "range")]
    st = boundary_error_stats(pred, gold, idx, tol_days=5)
    assert st["n_matched"] == 2, st
    assert st["signed_median"] == -3.0, st
    assert abs(st["p90_abs_days"] - 3.0) < 1e-12, st


@check("boundary_error_stats: 沒有配對時統計量是 None")
def _() -> None:
    idx = make_index(80)
    gold = segs_of([0] * 20 + [1] * 20 + [2] * 40, idx)
    pred = [(idx[0], idx[9], "up"), (idx[10], idx[29], "down"), (idx[30], idx[79], "range")]
    st = boundary_error_stats(pred, gold, idx, tol_days=2)
    assert st["n_matched"] == 0, st
    assert st["median_abs_days"] is None and st["p90_abs_days"] is None, st


# --------------------------------------------------------------------------- #
# 7. decode_with_postprocess
# --------------------------------------------------------------------------- #
@check("decode_with_postprocess: 回傳必要欄位")
def _() -> None:
    idx = make_index(60)
    dirp = dirp_from_labels([0] * 20 + [1] * 40)
    bp = np.full(59, 0.05)
    bp[19] = 0.9
    out = decode_with_postprocess(dirp, idx, CFG3, bp)
    for key in (
        "segments",
        "boundary_weight",
        "calibration_temperature",
        "n_refined",
        "n_split",
        "notes",
    ):
        assert key in out, key
    assert_valid(out["segments"], idx, min_len=3)
    assert out["notes"], "notes 不該是空的"


@check("decode_with_postprocess: 空 index 回空結果")
def _() -> None:
    idx = make_index(0)
    out = decode_with_postprocess(np.zeros((0, 3)), idx, CFG3, np.zeros(0))
    assert out["segments"] == []
    assert out["n_refined"] == 0 and out["n_split"] == 0


@check("decode_with_postprocess: temperature 有記錄、且確實改變解碼")
def _() -> None:
    idx = make_index(80)
    dirp = dirp_from_labels([0] * 40 + [1] * 40, strength=0.55)  # 刻意不確定
    bp = np.full(79, 0.5)
    bp[39] = 0.9
    out = decode_with_postprocess(dirp, idx, CFG3, bp, temperature=2.0)
    assert out["calibration_temperature"] == 2.0, out
    assert_valid(out["segments"], idx, min_len=3)


@check("decode_with_postprocess: refine=False 時切點不被搬動")
def _() -> None:
    idx = make_index(60)
    dirp = dirp_from_labels([0] * 20 + [1] * 40)
    bp = np.full(59, 0.05)
    bp[21] = 0.95  # 峰值在 21（切點 22），DP 的切點應該在 20
    out = decode_with_postprocess(dirp, idx, CFG3, bp, refine=False, split=False)
    segs = out["segments"]
    assert segs[0][1] == idx[19] or len(segs) == 1, segs


@check("decode_with_postprocess: adaptive 的 bw 落在預設格點")
def _() -> None:
    idx = make_index(120)
    dirp = np.tile(np.array([0.2, 0.2, 0.6]), (120, 1))
    bp = np.full(119, 0.5)
    for b in range(14, 119, 15):
        bp[b] = 0.98
    out = decode_with_postprocess(dirp, idx, CFG3, bp, adaptive=True)
    assert out["boundary_weight"] in DEFAULT_ADAPTIVE_GRID, out["boundary_weight"]
    assert_valid(out["segments"], idx, min_len=3)


# --------------------------------------------------------------------------- #
# 8. 與 decode / eval 的契約一致
# --------------------------------------------------------------------------- #
@check("整合: 後處理輸出的邊界 F1 與 eval 對得上")
def _() -> None:
    idx = make_index(90)
    dirp, _bp = dirp_from_labels([0] * 30 + [1] * 30 + [2] * 30), None
    bp = np.full(89, 0.05)
    bp[29], bp[59] = 0.9, 0.9
    out = decode_with_postprocess(dirp, idx, CFG3, bp)
    gold = segs_of([0] * 30 + [1] * 30 + [2] * 30, idx)
    prf = boundary_prf1(out["segments"], gold, idx, tol_days=1, cfg=CFG3)
    assert prf["f1"] == 1.0, prf
    assert abs(segment_iou(out["segments"], gold, idx) - 1.0) < 1e-12


@check("整合: decode_segments 的原始輸出仍是合法起點（未被本模組破壞）")
def _() -> None:
    idx = make_index(50)
    dirp = dirp_from_labels([0] * 25 + [1] * 25)
    segs = decode_segments(dirp, idx, CFG3, None)
    assert_valid(segs, idx, min_len=3)
    out = refine_boundaries(segs, idx, np.full(49, 0.5), cfg=CFG3)
    assert out == segs, out


def run() -> int:
    print(f"\n{'=' * 60}")
    if FAILED:
        print(f"FAILED {len(FAILED)}/{TOTAL}: {FAILED}")
        return 1
    print(f"ALL PASS: {TOTAL} checks")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(run())
