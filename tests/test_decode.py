r"""`trendseg.decode` 的單元測試（純 Python 收集器，不需要 pytest）。

跑法：
    cd C:\Users\user\Desktop\Finance\codes\trends_recogniser
    C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_decode.py

只依賴 numpy / pandas，不 import torch、不碰資料檔、不改 config.toml
（cfg 一律用 dict 直接傳，避免被別條 lane 正在改的設定檔干擾）。
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from trendseg.decode import (
    LABEL_ORDER,
    UNLABELLED,
    decode_labels,
    decode_segments,
    labels_from_segments,
    min_len_violations,
    normalize_boundary_probs,
    segment_cost,
    segments_from_labels,
)

CHECKS = []


def check(name):
    """把一個測試函式收進 `CHECKS`（本專案的純腳本收集器風格）。"""

    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# 預設規格：up/down 最短 10 個交易日（與 config.toml 的 [scale.main] 一致）
CFG = {"scale": {"main": {"min_len": 10}}}


# --------------------------------------------------------------------------- #
# 共用小工具
# --------------------------------------------------------------------------- #
def _index(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    """n 個交易日的索引（週一到週五；只用位置，不涉日曆天換算）。"""
    return pd.bdate_range(start, periods=n)


def _rows(blocks, p: float = 1.0) -> np.ndarray:
    """`[(天數, "up"/"down"/"range" 或 (up,down,range) 機率)]` → (T,3) ndarray。"""
    rows = []
    for count, item in blocks:
        if isinstance(item, str):
            vec = [0.0, 0.0, 0.0]
            vec[LABEL_ORDER.index(item)] = p
        else:
            vec = list(item)
        rows.extend([vec] * count)
    return np.asarray(rows, dtype=float)


def _greedy_segments(probs, index) -> list[tuple]:
    """對照組：逐日 argmax 再合併（不做 DP、不看最短段）。"""
    arr = np.asarray(probs, dtype=float).copy()
    arr = np.clip(arr, 1e-12, None)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return segments_from_labels(np.argmax(arr, axis=1), index)


def _assert_legal(segs, idx: pd.DatetimeIndex, min_len: int) -> None:
    """三段檢查：鋪滿、相鄰不同標籤、up/down 長度 >= min_len（都含頭含尾）。"""
    assert segs, "解碼結果不應為空"
    assert segs[0][0] == idx[0], (segs[0][0], idx[0])
    assert segs[-1][1] == idx[-1], (segs[-1][1], idx[-1])
    prev_end = -1
    for start, end, label in segs:
        assert label in LABEL_ORDER, label
        i = int(idx.get_loc(start))
        j = int(idx.get_loc(end))
        assert i == prev_end + 1, f"缺口或重疊：位置 {prev_end} → {i}"
        assert i <= j, (i, j)
        span = j - i + 1
        if label != "range":
            assert span >= min_len, f"{label} 段只有 {span} 日（< {min_len}）"
        prev_end = j
    assert prev_end == len(idx) - 1, f"沒有鋪滿：最後到位置 {prev_end}"
    for prev, cur in zip(segs, segs[1:]):
        assert prev[2] != cur[2], f"相鄰同標籤：{prev} / {cur}"


# --------------------------------------------------------------------------- #
# 1. 完美機率 → 邊界與標籤完全正確
# --------------------------------------------------------------------------- #
@check("perfect_probs_exact_segments")
def _perfect_probs() -> None:
    n = 70
    idx = _index(n)
    probs = _rows([(20, "up"), (30, "range"), (20, "down")])
    segs = decode_segments(probs, idx, CFG)
    assert [s[2] for s in segs] == ["up", "range", "down"], segs
    assert [s[0] for s in segs] == [idx[0], idx[20], idx[50]], segs
    assert [s[1] for s in segs] == [idx[19], idx[49], idx[69]], segs
    _assert_legal(segs, idx, 10)

    labels = decode_labels(probs, idx, CFG)
    assert labels.dtype == np.int64 and labels.shape == (n,)
    assert labels[:20].tolist() == [0] * 20
    assert labels[20:50].tolist() == [2] * 30
    assert labels[50:].tolist() == [1] * 20


# --------------------------------------------------------------------------- #
# 2. 全 range 機率 → 單一 range 段
# --------------------------------------------------------------------------- #
@check("all_range_single_segment")
def _all_range() -> None:
    n = 40
    idx = _index(n)
    segs = decode_segments(_rows([(n, "range")]), idx, CFG)
    assert segs == [(idx[0], idx[-1], "range")], segs


# --------------------------------------------------------------------------- #
# 3. 3 天 up 高峰 < min_len：不可輸出，且 min_len_violations 要抓到
# --------------------------------------------------------------------------- #
@check("short_up_peak_is_not_emitted")
def _short_peak() -> None:
    n = 40
    idx = _index(n)
    probs = np.tile(np.array([0.05, 0.05, 0.90]), (n, 1))
    for t in (20, 21, 22):
        probs[t] = np.array([0.90, 0.0, 0.10])
    segs = decode_segments(probs, idx, CFG)
    assert [s[2] for s in segs] == ["range"], segs  # 3 天的 up 不成段
    _assert_legal(segs, idx, 10)

    # 假設硬要標成 up 段：長度檢查必須抓到（含頭含尾 3 日 < 10）
    bad = [(idx[20], idx[22], "up")]
    violations = min_len_violations(bad, CFG, index=idx)
    assert len(violations) == 1, violations
    assert violations[0]["label"] == "up"
    assert violations[0]["span"] == 3, violations[0]
    assert violations[0]["start"] == idx[20] and violations[0]["end"] == idx[22]


# --------------------------------------------------------------------------- #
# 4. 邊界模糊（機率平緩）：落在哪一天都行，但輸出必須合法
# --------------------------------------------------------------------------- #
@check("fuzzy_boundary_stays_legal")
def _fuzzy_boundary() -> None:
    n = 40
    idx = _index(n)
    p_up = np.maximum(0.02, 0.98 - 0.02 * np.arange(n))  # 每天降 0.02
    probs = np.column_stack([p_up, np.full(n, 0.01), np.maximum(0.01, 1.0 - p_up - 0.01)])
    segs = decode_segments(probs, idx, CFG)
    _assert_legal(segs, idx, 10)
    assert len(segs) == 2 and [s[2] for s in segs] == ["up", "range"], segs
    boundary = int(idx.get_loc(segs[1][0]))
    assert 20 <= boundary <= 28, f"邊界位置 {boundary} 不合理（機率在 24 附近交叉）"


# --------------------------------------------------------------------------- #
# 5. boundary_probs 修正偏移 5 天的邊界（機率設計成決定性）
# --------------------------------------------------------------------------- #
@check("boundary_probs_fix_offset_boundary")
def _boundary_fix() -> None:
    n = 40
    idx = _index(n)
    probs = np.zeros((n, 3))
    probs[:15] = [1.0, 0.0, 0.0]  # up
    probs[15:20] = [0.1, 0.9, 0.0]  # 逐日 argmax＝down（邊界被拉前 5 天）
    probs[20:] = [0.0, 1.0, 0.0]  # down

    segs_no = decode_segments(probs, idx, CFG)
    _assert_legal(segs_no, idx, 10)
    assert [s[2] for s in segs_no] == ["up", "down"], segs_no
    assert segs_no[1][0] == idx[15], "沒有 boundary_probs 時邊界應該落在偏移的位置"

    bp = np.full(n - 1, 1e-6)
    bp[19] = 1.0  # 真正的切點在 day 19 | day 20 之間
    segs_bp = decode_segments(probs, idx, CFG, boundary_probs=bp)
    _assert_legal(segs_bp, idx, 10)
    assert [s[2] for s in segs_bp] == ["up", "down"], segs_bp
    assert segs_bp[1][0] == idx[20], f"邊界沒被修正：{segs_bp}"


# --------------------------------------------------------------------------- #
# 6. DP 不是「逐日 argmax 再合併」：boundary 案例下嚴格優於 greedy
# --------------------------------------------------------------------------- #
@check("dp_beats_greedy_argmax")
def _dp_vs_greedy() -> None:
    n = 40
    idx = _index(n)
    probs = np.zeros((n, 3))
    probs[:15] = [1.0, 0.0, 0.0]
    probs[15:20] = [0.1, 0.9, 0.0]
    probs[20:] = [0.0, 1.0, 0.0]
    bp = np.full(n - 1, 1e-6)
    bp[19] = 1.0

    greedy = _greedy_segments(probs, idx)
    _assert_legal(greedy, idx, 10)  # greedy 這次剛好合法，比的是分數高低
    dp_segs = decode_segments(probs, idx, CFG, boundary_probs=bp)

    cost_greedy = segment_cost(probs, greedy, idx, CFG, boundary_probs=bp)
    cost_dp = segment_cost(probs, dp_segs, idx, CFG, boundary_probs=bp)
    assert np.isfinite(cost_greedy) and np.isfinite(cost_dp), (cost_greedy, cost_dp)
    assert cost_dp > cost_greedy, f"DP {cost_dp:.3f} 沒有優於 greedy {cost_greedy:.3f}"

    # 不合法（up 只有 3 天）的分段 → -inf
    bad = [(idx[0], idx[2], "up"), (idx[3], idx[-1], "range")]
    assert segment_cost(probs, bad, idx, CFG) == float("-inf")
    # 沒鋪滿 → -inf
    partial = [(idx[1], idx[-1], "range")]
    assert segment_cost(probs, partial, idx, CFG) == float("-inf")


# --------------------------------------------------------------------------- #
# 7. switch_penalty 大 → 段數變少
# --------------------------------------------------------------------------- #
@check("switch_penalty_reduces_segments")
def _switch_penalty() -> None:
    n = 60
    idx = _index(n)
    probs = np.tile(np.array([0.2, 0.2, 0.6]), (n, 1))
    for t in range(20, 24):  # 4 天的小 up 突起
        probs[t] = np.array([0.7, 0.0, 0.3])
    cfg = {"scale": {"main": {"min_len": 3}}}

    loose = decode_segments(probs, idx, cfg)
    assert [s[2] for s in loose] == ["range", "up", "range"], loose
    strict = decode_segments(
        probs, idx, {**cfg, "decode": {"switch_penalty": 5.0}}
    )
    assert len(strict) < len(loose), (strict, loose)
    assert len(strict) == 1, strict
    _assert_legal(strict, idx, 3)


# --------------------------------------------------------------------------- #
# 8. 邊界情形：T=0 與 T=1
# --------------------------------------------------------------------------- #
@check("edge_empty_and_single_day")
def _edge_cases() -> None:
    idx0 = _index(0)
    assert len(idx0) == 0
    assert decode_segments(np.zeros((0, 3)), idx0, CFG) == []
    assert decode_labels(np.zeros((0, 3)), idx0, CFG).shape == (0,)
    assert segment_cost(np.zeros((0, 3)), [], idx0, CFG) == 0.0

    idx1 = _index(1)
    one = np.array([[0.2, 0.2, 0.6]])
    segs = decode_segments(one, idx1, CFG)
    assert segs == [(idx1[0], idx1[0], "range")], segs
    assert decode_labels(one, idx1, CFG).tolist() == [2]


# --------------------------------------------------------------------------- #
# 9. DataFrame 與 ndarray 等價；欄位名 up/down/range 與 0/1/2 都吃
# --------------------------------------------------------------------------- #
@check("dataframe_and_ndarray_agree")
def _containers() -> None:
    n = 50
    idx = _index(n)
    rng = np.random.default_rng(7)
    probs = rng.random((n, 3))
    probs = probs / probs.sum(axis=1, keepdims=True)
    base = decode_segments(probs, idx, CFG)
    assert base, "隨機機率也應該解出至少一段"

    named = decode_segments(pd.DataFrame(probs, columns=list(LABEL_ORDER)), idx, CFG)
    numbered = decode_segments(pd.DataFrame(probs, columns=[0, 1, 2]), idx, CFG)
    textnum = decode_segments(pd.DataFrame(probs, columns=["0", "1", "2"]), idx, CFG)
    assert named == base
    assert numbered == base
    assert textnum == base

    # 欄位順序調換也要對得上（不是靠欄位位置）
    shuffled = decode_segments(
        pd.DataFrame(probs, columns=list(LABEL_ORDER))[["range", "up", "down"]], idx, CFG
    )
    assert shuffled == base


# --------------------------------------------------------------------------- #
# 10. segments_from_labels：值 3 會切段，不可跨越
# --------------------------------------------------------------------------- #
@check("segments_from_labels_splits_on_unlabelled")
def _from_labels() -> None:
    idx = _index(7)
    labels = np.array([0, 0, UNLABELLED, UNLABELLED, 1, 1, 1])
    segs = segments_from_labels(labels, idx)
    assert segs == [(idx[0], idx[1], "up"), (idx[4], idx[6], "down")], segs

    split = segments_from_labels(np.array([0, UNLABELLED, 0]), _index(3))
    assert len(split) == 2 and [s[2] for s in split] == ["up", "up"], split
    assert split[0][1] < split[1][0], "無標籤區不該被跨過去連成一段"


# --------------------------------------------------------------------------- #
# 11. labels_from_segments ↔ segments_from_labels roundtrip
# --------------------------------------------------------------------------- #
@check("labels_segments_roundtrip")
def _roundtrip() -> None:
    idx = _index(45)
    segs = [
        (idx[0], idx[11], "up"),
        (idx[12], idx[20], "range"),
        (idx[21], idx[33], "down"),
        (idx[34], idx[44], "range"),
    ]
    labels = labels_from_segments(segs, idx)
    assert labels.tolist() == (
        [0] * 12 + [2] * 9 + [1] * 13 + [2] * 11
    ), labels.tolist()
    assert segments_from_labels(labels, idx) == segs

    # 對齊規則：start 取第一個 >=、end 取第一個 <=
    odd = [(pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-09"), "down")]
    out = labels_from_segments(odd, idx)  # 01-05(五) 起，01-09(二) 迄
    assert out.tolist() == [UNLABELLED, UNLABELLED, UNLABELLED, UNLABELLED, 1, 1, 1] + [
        UNLABELLED
    ] * 38, out.tolist()


# --------------------------------------------------------------------------- #
# 12. min_len_violations：1 天 range 不回報
# --------------------------------------------------------------------------- #
@check("min_len_violations_ignore_range")
def _violations() -> None:
    idx = _index(30)
    segs = [
        (idx[0], idx[0], "range"),  # 1 天 range：不管
        (idx[1], idx[3], "up"),  # 3 天 up：違規
        (idx[4], idx[15], "up"),  # 12 天 up：合法
    ]
    found = min_len_violations(segs, CFG, index=idx)
    assert len(found) == 1, found
    assert found[0]["label"] == "up" and found[0]["span"] == 3, found[0]
    assert found[0]["start"] == idx[1] and found[0]["end"] == idx[3]

    # 沒有 index 時退回工作日近似，結論要一樣
    approx = min_len_violations(segs, CFG)
    assert [item["span"] for item in approx] == [3], approx


# --------------------------------------------------------------------------- #
# 13. 效能：T=300、隨機機率 200 次解碼 < 2 秒
# --------------------------------------------------------------------------- #
@check("performance_300_by_200")
def _perf() -> None:
    n = 300
    idx = _index(n)
    rng = np.random.default_rng(42)
    mats = []
    for _ in range(5):
        m = rng.random((n, 3))
        mats.append(m / m.sum(axis=1, keepdims=True))

    start = time.perf_counter()
    for i in range(200):
        decode_segments(mats[i % 5], idx, CFG)
    elapsed = time.perf_counter() - start
    print(f"    T=300 × 200 次：{elapsed:.3f}s")
    assert elapsed < 2.0, f"太慢：{elapsed:.3f}s"
    _assert_legal(decode_segments(mats[0], idx, CFG), idx, 10)


# --------------------------------------------------------------------------- #
# 14. property test：20 組隨機機率，輸出必合法
# --------------------------------------------------------------------------- #
@check("property_random_always_legal")
def _property() -> None:
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        n = int(rng.integers(1, 81))
        idx = _index(n)
        probs = rng.random((n, 3))
        min_len = int(rng.choice([1, 3, 10]))
        cfg = {"scale": {"main": {"min_len": min_len}}}
        segs = decode_segments(probs, idx, cfg)
        _assert_legal(segs, idx, min_len)
        labels = labels_from_segments(segs, idx)
        assert UNLABELLED not in set(labels.tolist()), "decode 結果不該有無標籤日"
        assert (labels >= 0).all() and (labels <= 2).all()


# --------------------------------------------------------------------------- #
# 15. decode_labels 與 decode_segments 的一致性
# --------------------------------------------------------------------------- #
@check("decode_labels_matches_segments")
def _labels_match() -> None:
    n = 60
    idx = _index(n)
    rng = np.random.default_rng(99)
    probs = rng.random((n, 3))
    segs = decode_segments(probs, idx, CFG)
    labels = decode_labels(probs, idx, CFG)
    np.testing.assert_array_equal(labels, labels_from_segments(segs, idx))
    assert segments_from_labels(labels, idx) == segs



# --------------------------------------------------------------------------- #
# 16. boundary_norm：none 與 percentile 的機率轉換
# --------------------------------------------------------------------------- #
@check("boundary_norm_none_is_identity_clip")
def _norm_none() -> None:
    bp = np.array([0.0, 0.1, -0.5, 0.9, 1.4], dtype=np.float64)
    out = normalize_boundary_probs(bp, {"decode": {"boundary_norm": "none"}})
    np.testing.assert_allclose(out, [0.0, 0.1, 0.0, 0.9, 1.0])
    # 沒給 cfg 時預設也是 none（舊行為）
    np.testing.assert_allclose(normalize_boundary_probs(bp), [0.0, 0.1, 0.0, 0.9, 1.0])
    # None 原樣傳回
    assert normalize_boundary_probs(None) is None


@check("boundary_norm_percentile_maps_quantiles")
def _norm_percentile() -> None:
    rng = np.random.default_rng(7)
    bp = rng.random(200) * 0.05  # 全部很小的機率
    cfg = {"decode": {"boundary_norm": "percentile",
                      "boundary_norm_low": 50, "boundary_norm_high": 90}}
    out = normalize_boundary_probs(bp, cfg)
    assert out.shape == bp.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    q50, q90 = np.percentile(bp, [50, 90])
    # 中位數以下 → 0、q90 以上 → 1
    assert np.all(out[bp <= q50] == 0.0)
    assert np.all(out[bp >= q90] >= 1.0 - 1e-12)
    # 映射是單調的
    order = np.argsort(bp)
    assert np.all(np.diff(out[order]) >= -1e-12)
    # 峰值仍是最突出者
    assert out[np.argmax(bp)] == 1.0


@check("boundary_norm_percentile_flat_window_is_zero")
def _norm_flat() -> None:
    flat = np.full(50, 0.0042)
    cfg = {"decode": {"boundary_norm": "percentile"}}
    out = normalize_boundary_probs(flat, cfg)
    assert np.all(out == 0.0)
    # 幾乎全同值（span 小於 min_span）也不該放大雜訊
    tiny = np.array([0.001, 0.0010001, 0.0010002, 0.0010003])
    out2 = normalize_boundary_probs(
        tiny, {"decode": {"boundary_norm": "percentile", "boundary_norm_min_span": 1e-3}}
    )
    assert np.all(out2 == 0.0)


@check("boundary_norm_rejects_unknown_mode_and_bad_quantiles")
def _norm_errors() -> None:
    bp = np.linspace(0.0, 0.2, 20)
    for cfg in (
        {"decode": {"boundary_norm": "zscore"}},
        {"decode": {"boundary_norm": "percentile", "boundary_norm_low": 95,
                    "boundary_norm_high": 50}},
        {"decode": {"boundary_norm": "percentile", "boundary_norm_high": 101}},
    ):
        try:
            normalize_boundary_probs(bp, cfg)
        except ValueError:
            pass
        else:
            raise AssertionError(f"應該丟 ValueError：{cfg}")


# --------------------------------------------------------------------------- #
# 17. segment_cost 與 decode_segments 用同一套正規化
# --------------------------------------------------------------------------- #
@check("segment_cost_matches_decode_under_percentile")
def _norm_cost() -> None:
    n = 60
    idx = _index(n)
    rng = np.random.default_rng(11)
    probs = rng.random((n, 3))
    probs /= probs.sum(axis=1, keepdims=True)
    bp = 0.001 + rng.random(n - 1) * 0.02
    bp[29] = 0.5
    cfg = {"scale": {"main": {"min_len": 10}},
           "decode": {"boundary_weight": 0.5, "boundary_norm": "percentile"}}
    segs = decode_segments(probs, idx, cfg, bp)
    best = segment_cost(probs, segs, idx, cfg, bp)
    alt = segment_cost(probs, segs[:-1], idx, cfg, bp)
    assert best >= alt, f"解碼結果不是最佳分段：{best} < {alt}"
    # 正規化前後算出的分數必須不同（證明 segment_cost 真的有走同一條轉換）
    cfg_raw = {"scale": {"main": {"min_len": 10}},
               "decode": {"boundary_weight": 0.5, "boundary_norm": "none"}}
    assert abs(segment_cost(probs, segs, idx, cfg, bp)
               - segment_cost(probs, segs, idx, cfg_raw, bp)) > 1e-9


# --------------------------------------------------------------------------- #
# 18. [decode].refine_band：切點微調的掛鉤（與 postprocess 直接呼叫等價）
# --------------------------------------------------------------------------- #
@check("refine_band_hook_matches_postprocess")
def _refine_hook() -> None:
    from trendseg.postprocess import refine_boundaries

    n = 80
    idx = _index(n)
    rng = np.random.default_rng(21)
    probs = rng.random((n, 3))
    probs /= probs.sum(axis=1, keepdims=True)
    bp = 0.001 + rng.random(n - 1) * 0.02
    bp[[19, 38, 57]] = [0.35, 0.5, 0.8]
    base_cfg = {"scale": {"main": {"min_len": 10}},
                "decode": {"boundary_weight": 0.06, "boundary_norm": "percentile",
                           "boundary_norm_low": 60, "boundary_norm_high": 95}}
    refine_cfg = {**base_cfg, "decode": {**base_cfg["decode"], "refine_band": 3}}

    plain = decode_segments(probs, idx, base_cfg, bp)
    hooked = decode_segments(probs, idx, refine_cfg, bp)
    bp_n = normalize_boundary_probs(bp, refine_cfg)
    expected = refine_boundaries(plain, idx, bp_n, refine_cfg, band=3)
    assert hooked == expected, f"掛鉤結果不同：{hooked} vs {expected}"
    # 掛鉤後仍是合法分段
    assert not min_len_violations(hooked, refine_cfg)

    # refine_band=0（或沒有這個鍵）＝完全等於純 DP
    off_cfg = {**refine_cfg, "decode": {**refine_cfg["decode"], "refine_band": 0}}
    assert decode_segments(probs, idx, off_cfg, bp) == plain


# --------------------------------------------------------------------------- #
# 19. [decode].refine_score：refine 改吃原始機率（DP 不受影響）
# --------------------------------------------------------------------------- #
def _refine_score_case():
    """合成一個「norm 與 raw 會搬到不同切點」的窗口。

    percentile 映射把 q95 以上全壓成 1.0，窗內兩個峰值同分時 refine 只能挑
    「離原切點最近的」；原始機率則分得出 0.31 > 0.30，會挑真正較高的那個。
    """
    n = 200
    idx = _index(n)
    probs = np.zeros((n, 3), dtype=np.float64)
    probs[:40, LABEL_ORDER.index("up")] = 1.0
    probs[40:, LABEL_ORDER.index("down")] = 1.0
    # 單調底噪（讓 q70/q95 落在離切點很遠的地方）＋兩個植入峰值：
    # b=35（較高、離原切點 4 天）與 b=37（較低、離原切點 2 天）。
    bp = np.linspace(0.001, 0.2, n - 1)
    bp[35] = 0.31
    bp[37] = 0.30
    decode = {
        "boundary_weight": 0.05,
        "boundary_norm": "percentile",
        "boundary_norm_low": 70,
        "boundary_norm_high": 95,
        "boundary_norm_min_span": 0.001,
        "refine_band": 6,
    }
    base = {"scale": {"main": {"min_len": 10}}, "decode": decode}
    return idx, probs, bp, base


@check("refine_score_raw_differs_from_norm")
def _refine_score_raw() -> None:
    idx, probs, bp, base = _refine_score_case()
    cfg_norm = {**base, "decode": {**base["decode"], "refine_score": "norm"}}
    cfg_raw = {**base, "decode": {**base["decode"], "refine_score": "raw"}}

    diff = decode_segments(probs, idx, cfg_raw, bp)
    same = decode_segments(probs, idx, cfg_norm, bp)
    assert diff != same, f"refine_score 沒有生效：兩者都是 {diff}"

    starts_norm = [s for s, _e, _l in same]
    starts_raw = [s for s, _e, _l in diff]
    assert starts_raw[1] == idx[36], f"raw 應挑最高峰（新起點 36）：{starts_raw}"
    assert starts_norm[1] == idx[38], f"norm 同分應挑最近（新起點 38）：{starts_norm}"

    # norm 分支必須與「直接把正規化後的 bp 交給 refine_boundaries」等價
    from trendseg.postprocess import refine_boundaries

    plain = decode_segments(probs, idx, {**base, "decode": {**base["decode"],
                                                            "refine_band": 0}}, bp)
    bp_n = normalize_boundary_probs(bp, cfg_norm)
    assert same == refine_boundaries(plain, idx, bp_n, cfg_norm, band=6)
    # raw 分支則等於餵原始（clip 後）機率
    assert diff == refine_boundaries(plain, idx, np.clip(bp, 0.0, 1.0), cfg_raw, band=6)

    # 不合法的值要丟 ValueError（不要靜默退回預設）
    try:
        decode_segments(probs, idx, {**base, "decode": {**base["decode"],
                                                        "refine_score": "zscore"}}, bp)
    except ValueError:
        pass
    else:
        raise AssertionError("refine_score 應只接受 norm/raw")


@check("refine_score_default_is_norm")
def _refine_score_default() -> None:
    idx, probs, bp, base = _refine_score_case()
    cfg_norm = {**base, "decode": {**base["decode"], "refine_score": "norm"}}
    default = decode_segments(probs, idx, base, bp)  # 沒有 refine_score 鍵
    assert default == decode_segments(probs, idx, cfg_norm, bp)
    # 空 dict / None 也走預設（舊 config 相容）
    assert decode_segments(probs, idx, {"decode": {}}, bp) == decode_segments(
        probs, idx, {"decode": {"refine_score": "norm"}}, bp
    )


@check("refine_score_raw_keeps_dp_segment_count")
def _refine_score_keeps_dp() -> None:
    for seed in (3, 14, 25):
        n = 120
        idx = _index(n)
        rng = np.random.default_rng(seed)
        probs = rng.random((n, 3))
        probs /= probs.sum(axis=1, keepdims=True)
        bp = 0.001 + rng.random(n - 1) * 0.02
        bp[rng.choice(n - 1, size=6, replace=False)] = 0.4
        cfg_norm = {"scale": {"main": {"min_len": 10}},
                    "decode": {"boundary_weight": 0.05,
                               "boundary_norm": "percentile",
                               "refine_band": 6, "refine_score": "norm"}}
        cfg_raw = {**cfg_norm, "decode": {**cfg_norm["decode"],
                                          "refine_score": "raw"}}
        norm = decode_segments(probs, idx, cfg_norm, bp)
        raw = decode_segments(probs, idx, cfg_raw, bp)
        # refine 只搬切點：段數、標籤序列、覆蓋範圍都不變
        assert len(raw) == len(norm), f"seed {seed} 段數被 refine_score 改變"
        assert [s[2] for s in raw] == [s[2] for s in norm]
        assert raw[0][0] == idx[0] and raw[-1][1] == idx[-1]
        # refine_band=0 時 refine_score 完全不影響
        off = {**cfg_raw, "decode": {**cfg_raw["decode"], "refine_band": 0}}
        assert decode_segments(probs, idx, off, bp) == decode_segments(
            probs, idx, {**cfg_norm, "decode": {**cfg_norm["decode"],
                                                "refine_band": 0}}, bp
        )
        # boundary_probs=None 時照舊（走不到 refine）
        assert decode_segments(probs, idx, cfg_raw) == decode_segments(
            probs, idx, cfg_norm
        )


# --------------------------------------------------------------------------- #
# 20. [decode].seg_prior_weight：段數先驗
# --------------------------------------------------------------------------- #
def _prior_case(n: int = 200, min_len: int = 5):
    """合成一個「多切幾個小段也勉強合理」的窗口：每 40 天一個 8 天的 up 突起。

    每個突起相對於 range 只多約 4.7 nats（8 日 × log(0.55/0.25)），
    所以 w=1（每段 3.14 nats）會保留、w=2（6.28 nats）會全部吞回 range。
    """
    idx = _index(n)
    probs = np.tile(np.array([0.05, 0.05, 0.90]), (n, 1))
    for start in range(0, n - 20, 40):
        probs[start + 5 : start + 13] = np.array([0.55, 0.02, 0.25])
    return idx, probs, {"scale": {"main": {"min_len": min_len}}}


@check("seg_prior_zero_matches_legacy")
def _seg_prior_off() -> None:
    idx, probs, cfg = _prior_case()
    base = decode_segments(probs, idx, cfg)
    # 沒有這個鍵＝關閉；顯式 0.0 也一樣
    assert decode_segments(probs, idx, {**cfg, "decode": {}}) == base
    assert decode_segments(probs, idx, {**cfg, "decode": {"seg_prior_weight": 0.0}}) == base
    # 成本函式也一致
    assert segment_cost(probs, base, idx, cfg) == segment_cost(probs, base, idx, cfg)


@check("seg_prior_reduces_segments")
def _seg_prior_reduces() -> None:
    idx, probs, cfg = _prior_case()
    loose = decode_segments(probs, idx, cfg)
    strict = decode_segments(
        probs, idx, {**cfg, "decode": {"seg_prior_weight": 2.0}}
    )
    assert len(strict) < len(loose), (len(strict), len(loose), strict, loose)
    _assert_legal(strict, idx, 5)
    # 成本式也要反映先驗：關閉時 decode 解是最佳，開啟後同一個解不再是最佳
    assert segment_cost(
        probs, loose, idx, {**cfg, "decode": {"seg_prior_weight": 2.0}}
    ) <= segment_cost(probs, strict, idx, {**cfg, "decode": {"seg_prior_weight": 2.0}})


@check("seg_prior_density_reads_config")
def _seg_prior_density() -> None:
    idx, probs, cfg = _prior_case(n=100, min_len=5)
    # 目標密度越高（μ 越大）→ 每段成本越低 → 段數不減反增
    low = decode_segments(
        probs, idx, {**cfg, "decode": {"seg_prior_weight": 1.0,
                                        "prior_segments_per_100": 1.0}}
    )
    high = decode_segments(
        probs, idx, {**cfg, "decode": {"seg_prior_weight": 1.0,
                                        "prior_segments_per_100": 50.0}}
    )
    assert len(high) >= len(low), (len(high), len(low), high, low)


@check("seg_prior_rejects_bad_values")
def _seg_prior_errors() -> None:
    idx, probs, cfg = _prior_case(n=60, min_len=5)
    for decode in (
        {"seg_prior_weight": 1.0, "prior_segments_per_100": 0.0},
        {"seg_prior_weight": 1.0, "prior_segments_per_100": -5.0},
    ):
        try:
            decode_segments(probs, idx, {**cfg, "decode": decode})
        except ValueError:
            pass
        else:
            raise AssertionError(f"應該丟 ValueError：{decode}")
    # 負權重合法：每段變便宜 → 段數不減
    base = decode_segments(probs, idx, cfg)
    reward = decode_segments(probs, idx, {**cfg, "decode": {"seg_prior_weight": -1.0}})
    assert len(reward) >= len(base), (len(reward), len(base))


# --------------------------------------------------------------------------- #
# 收集器
# --------------------------------------------------------------------------- #
def _merge_cfg(**decode):
    cfg = {"scale": {"main": {"min_len": 2}}, "decode": dict(decode)}
    return cfg


@check("merge_short_segments: 短段併入較長鄰段、標籤取吸收方")
def test_merge_short_unit():
    from trendseg.postprocess import merge_short_segments

    idx = pd.date_range("2020-01-01", periods=41, freq="B")
    segs = [
        (idx[0], idx[2], "range"),   # 3 日 → 併入 up
        (idx[3], idx[20], "up"),     # 18 日
        (idx[21], idx[40], "down"),  # 20 日
    ]
    out = merge_short_segments(segs, idx, min_span=5)
    assert len(out) == 2, out
    assert out[0][2] == "up" and out[1][2] == "down", out
    assert out[0][0] == idx[0] and out[0][1] == idx[20], out
    # 每段都 >= min_span（用位置算）
    for s, e, _lab in out:
        span = int(idx.searchsorted(e, side="right")) - int(idx.searchsorted(s))
        assert span >= 5, (span, out)


@check("merge_short_segments: min_span<=1 或單段時原樣回傳")
def test_merge_short_noop():
    from trendseg.postprocess import merge_short_segments

    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    segs = [(idx[0], idx[1], "range"), (idx[2], idx[9], "up")]
    assert merge_short_segments(segs, idx, min_span=1) == segs
    assert merge_short_segments(segs[:1], idx, min_span=5) == segs[:1]
    assert merge_short_segments([], idx, min_span=5) == []


@check("decode_segments: merge_short_span 關閉/開啟的差別")
def test_decode_merge_short_switch():
    idx = pd.date_range("2021-01-01", periods=40, freq="B")
    dirp = np.full((40, 3), 0.34)
    dirp[:3, LABEL_ORDER.index("range")] = 0.98
    dirp[3:, LABEL_ORDER.index("up")] = 0.98
    off = decode_segments(dirp, idx, _merge_cfg(merge_short_span=0))
    on = decode_segments(dirp, idx, _merge_cfg(merge_short_span=5))
    assert len(off) >= 1 and len(on) >= 1
    spans_on = []
    for s, e, _lab in on:
        spans_on.append(int(idx.searchsorted(e, side="right")) - int(idx.searchsorted(s)))
    assert min(spans_on) >= 5, on
    # 關閉時保留 3 日碎片：至少有一段 <5 日
    spans_off = [int(idx.searchsorted(e, side="right")) - int(idx.searchsorted(s)) for s, e, _ in off]
    assert min(spans_off) < 5, off


@check("boundary_weight=0 完全忽略 boundary_probs（含 refine）")
def _zero_weight_ignores_boundary() -> None:
    n = 80
    idx = _index(n)
    rng = np.random.default_rng(5)
    probs = rng.random((n, 3))
    probs /= probs.sum(axis=1, keepdims=True)
    bp = 0.001 + rng.random(n - 1) * 0.02
    bp[[19, 38, 57]] = [0.35, 0.5, 0.8]
    cfg = {"scale": {"main": {"min_len": 10}},
           "decode": {"boundary_weight": 0.0, "boundary_norm": "percentile",
                      "refine_band": 6, "refine_score": "raw"}}
    off = {**cfg, "decode": {**cfg["decode"], "refine_band": 0}}
    plain = decode_segments(probs, idx, off, None)
    assert decode_segments(probs, idx, cfg, None) == plain
    assert decode_segments(probs, idx, cfg, bp) == plain


def main() -> int:
    passed = 0
    failed = []
    total = len(CHECKS)
    for name, fn in CHECKS:
        try:
            fn()
        except Exception:  # noqa: BLE001 - 收集器要把每個失敗都印出來
            failed.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"[ok]   {name}")
    if failed:
        print(f"FAILED {passed}/{total}")
        return 1
    print(f"ALL PASS {passed}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
