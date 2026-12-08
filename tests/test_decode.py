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
# 收集器
# --------------------------------------------------------------------------- #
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
