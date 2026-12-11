"""`trendseg/eval.py` 的純邏輯測試（純 assert script，不用 pytest）。

驗的是「指標算錯就等於模型好壞被誤判」的那幾條：
  * 邊界一律用交易日位置對齊（週末 → 下一個交易日），不用日曆日
  * 窗口第一段起點不是預測目標
  * 一對一貪婪匹配（不可讓多個 pred 搶同一個 gold）
  * tol=0 完全相同 → F1=1.0；整體平移 6 個交易日、tol=5 → F1=0.0
  * 空集合 / 全 range / 段超出 index 都要安全（不得丟例外）
  * 忽略帶內外的逐日方向一致率
  * aggregate 的 micro 與 macro 差異
  * 用真實金標（161725 最新窗口）跑 evaluate_all

執行：
    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_eval.py
"""

from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from trendseg import dataio
from trendseg import eval as E
from trendseg.labeling import COLUMNS, load_labels

CHECKS: list[tuple[str, object]] = []


def check(name: str):
    """收集測試案例（與 tests/test_labeler.py 一致的寫法）。"""

    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# --------------------------------------------------------------------------- #
# 測試輔助
# --------------------------------------------------------------------------- #
def make_index(n: int = 60) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=n)


def label_frame(rows, fund: str = "TEST") -> pd.DataFrame:
    """`rows` 是 `(start, end, label, scale)`；造出與 data/labelled 同格式的表。"""
    return pd.DataFrame(
        [
            {
                "fund": fund,
                "start_date": s,
                "end_date": e,
                "label": lab,
                "scale": scale,
                "source": "human",
                "note": "",
            }
            for s, e, lab, scale in rows
        ],
        columns=COLUMNS,
    )


def segments_at(index: pd.DatetimeIndex, cuts, labels=("up", "down", "range")):
    """依「段起點位置」切出鋪滿整個窗口的段（第一段一定從 0 開始）。"""
    bounds = [0]
    for c in sorted({int(c) for c in cuts if 0 < int(c) < len(index)}):
        if c > bounds[-1]:
            bounds.append(c)
    out = []
    for k, a in enumerate(bounds):
        b = bounds[k + 1] - 1 if k + 1 < len(bounds) else len(index) - 1
        out.append((index[a], index[b], labels[k % len(labels)]))
    return out


def _shift_cuts(index: pd.DatetimeIndex, segments, k: int) -> list[int]:
    """把「內點」邊界的位置各平移 k 天（第一個段起點釘在窗口第一天，不算邊界）。"""
    cuts = [
        int(np.searchsorted(index.values, np.datetime64(s, "ns"), side="left"))
        for s, _e, _lab in segments
    ]
    return [c + k for c in cuts[1:]]


# --------------------------------------------------------------------------- #
# 1. 段與逐日標籤
# --------------------------------------------------------------------------- #
@check("segments_from_labels：只取 main、依 start 排序、空表回 []")
def test_segments_from_labels() -> None:
    idx = make_index(30)
    df = label_frame(
        [
            (idx[10], idx[19], "down", "main"),
            (idx[0], idx[9], "up", "main"),
            (idx[20], idx[29], "range", "sub"),  # 子段不該混進來
        ]
    )
    segs = E.segments_from_labels(df)
    assert segs == [(idx[0], idx[9], "up"), (idx[10], idx[19], "down")], segs
    assert all(isinstance(s, pd.Timestamp) for s in segs[0][:2]), segs[0]
    assert E.segments_from_labels(df, scale="sub") == [(idx[20], idx[29], "range")]
    assert E.segments_from_labels(label_frame([])) == []
    assert E.segments_from_labels(pd.DataFrame()) == []
    assert E.segments_from_labels(None) == []


@check("day_labels_from_segments：空隙填 3、值為 LABEL_ORDER 索引、空輸入安全")
def test_day_labels() -> None:
    idx = make_index(10)
    segs = [(idx[0], idx[2], "up"), (idx[5], idx[7], "down")]
    got = E.day_labels_from_segments(segs, idx)
    assert got.dtype == np.int64, got.dtype
    assert got.shape == (10,), got.shape
    assert got.tolist() == [0, 0, 0, 3, 3, 1, 1, 1, 3, 3], got.tolist()
    # range 是 2
    assert E.day_labels_from_segments([(idx[0], idx[-1], "range")], idx).tolist() == [2] * 10
    # 段之間的空隙就是 3，不會被自動補起來
    assert E.day_labels_from_segments([], idx).tolist() == [3] * 10
    assert E.day_labels_from_segments(segs, idx[:0]).shape == (0,)
    # 超出窗口的段整段忽略
    beyond = pd.Timestamp(idx[-1]) + pd.Timedelta(days=400)
    assert E.day_labels_from_segments([(beyond, beyond, "up")], idx).tolist() == [3] * 10


# --------------------------------------------------------------------------- #
# 2. 邊界位置
# --------------------------------------------------------------------------- #
@check("boundary_positions：排除首日、週末對齊下一交易日、重複去重、窗口外略過")
def test_boundary_positions() -> None:
    idx = make_index(20)
    saturday = pd.Timestamp("2024-01-06")
    assert saturday not in idx, "前提：2024-01-06 是週六"
    segs = [
        (idx[0], idx[4], "up"),  # 位置 0：不是預測目標
        (saturday, idx[9], "down"),  # 週六 → 對齊 idx[5]（2024-01-08）
        (pd.Timestamp("2024-01-08"), idx[12], "range"),  # 同一天 → 去重
        (idx[15], idx[-1], "up"),
        (pd.Timestamp("2030-01-01"), pd.Timestamp("2030-02-01"), "up"),  # 窗口外
    ]
    got = E.boundary_positions(segs, idx)
    assert got.tolist() == [5, 15], got.tolist()
    assert got.dtype == np.int64, got.dtype
    assert E.boundary_positions([(idx[0], idx[-1], "up")], idx).tolist() == []
    assert E.boundary_positions([], idx).tolist() == []
    assert E.boundary_positions(segs, idx[:0]).tolist() == []


# --------------------------------------------------------------------------- #
# 3. 一對一匹配（硬要求 3、4）
# --------------------------------------------------------------------------- #
@check("match_boundaries：兩金標相距 8 日、一個預測在中間 → 只能 1 個 TP")
def test_match_one_to_one() -> None:
    got = E.match_boundaries([14], [10, 18], 5)
    assert len(got) == 1, got
    assert got[0]["dist"] == 4 and got[0]["pred"] == 14, got
    # 反向同理：兩個預測搶一個金標也只能算一次
    assert len(E.match_boundaries([10, 18], [14], 5)) == 1
    # 取最近的：12 對 10 距離 2，不該被吃掉
    assert E.match_boundaries([12], [10, 40], 5) == [{"pred": 12, "gold": 10, "dist": 2}]


@check("match_boundaries：pred/gold 都不重複使用、tol 邊界含等號")
def test_match_greedy() -> None:
    got = E.match_boundaries([10, 11, 12], [11], 5)
    assert len(got) == 1 and got[0]["pred"] == 11, got
    assert E.match_boundaries([10], [15], 5) == [{"pred": 10, "gold": 15, "dist": 5}]
    assert E.match_boundaries([10], [16], 5) == []
    assert E.match_boundaries([], [1, 2], 5) == []
    assert E.match_boundaries([3, 4], [], 5) == []


@check("boundary_prf1：tol=0 完全相同 → F1=1.0；tol=6 時平移 6 日才命中")
def test_prf1_perfect() -> None:
    idx = make_index(60)
    gold = segments_at(idx, [20, 40])
    got = E.boundary_prf1(gold, gold, idx, tol_days=0)
    assert (got["tp"], got["fp"], got["fn"]) == (2, 0, 0), got
    assert abs(got["f1"] - 1.0) < 1e-12 and abs(got["precision"] - 1.0) < 1e-12
    assert got["n_pred"] == 2 and got["n_gold"] == 2
    assert len(got["matches"]) == 2 and got["tol_days"] == 0


@check("boundary_prf1：整體平移 6 個交易日、tol=5 → F1=0.0")
def test_prf1_shifted() -> None:
    idx = make_index(60)
    gold = segments_at(idx, [20, 40])
    pred = segments_at(idx, [26, 46])
    got = E.boundary_prf1(pred, gold, idx, tol_days=5)
    assert got["tp"] == 0 and got["f1"] == 0.0, got
    assert got["fp"] == 2 and got["fn"] == 2, got
    assert got["matches"] == []
    # 容差放到 6 就該命中（證明真的是「交易日位置」而不是別的單位）
    assert E.boundary_prf1(pred, gold, idx, tol_days=6)["tp"] == 2


@check("boundary_prf1：預測空／金標空／全 range 都安全（nan 或 0，不丟例外）")
def test_prf1_empty() -> None:
    idx = make_index(30)
    gold = segments_at(idx, [15])
    flat = [(idx[0], idx[-1], "range")]

    both_empty = E.boundary_prf1([], [], idx, tol_days=5)
    assert both_empty["tp"] == 0
    assert math.isnan(both_empty["f1"]), both_empty
    assert math.isnan(both_empty["precision"]) and math.isnan(both_empty["recall"])

    only_gold = E.boundary_prf1([], gold, idx, tol_days=5)
    assert math.isnan(only_gold["precision"]) and only_gold["recall"] == 0.0
    assert only_gold["f1"] == 0.0 and only_gold["fn"] == 1

    only_pred = E.boundary_prf1(gold, [], idx, tol_days=5)
    assert only_pred["precision"] == 0.0 and math.isnan(only_pred["recall"])
    assert only_pred["f1"] == 0.0 and only_pred["fp"] == 1

    # 全 range 金標：沒有邊界，任何預測都是誤報
    got = E.boundary_prf1(gold, flat, idx, tol_days=5)
    assert got["n_gold"] == 0 and got["f1"] == 0.0, got
    assert math.isnan(E.boundary_prf1([], flat, idx, tol_days=5)["f1"])


@check("segment_count_ratio：n_pred/n_gold、金標 0 段回 nan")
def test_count_ratio() -> None:
    idx = make_index(60)
    gold = segments_at(idx, [20, 40])  # 3 段
    assert E.segment_count_ratio(gold, gold) == 1.0
    assert E.segment_count_ratio(segments_at(idx, [15, 30, 45]), gold) == 4 / 3
    assert math.isnan(E.segment_count_ratio(gold, []))
    assert E.segment_count_ratio([], gold) == 0.0


# --------------------------------------------------------------------------- #
# 4. 方向一致率與忽略帶
# --------------------------------------------------------------------------- #
@check("direction_agreement：忽略帶內不算、帶外才算（band=0 vs band=3）")
def test_direction_band() -> None:
    idx = make_index(60)
    gold = segments_at(idx, [20, 40], labels=("up", "up", "up"))
    # 19-21 與 39-41 被誤判成 down：正是切點附近最容易翻面的幾天
    pred = [
        (idx[0], idx[18], "up"),
        (idx[19], idx[21], "down"),
        (idx[22], idx[38], "up"),
        (idx[39], idx[41], "down"),
        (idx[42], idx[-1], "up"),
    ]

    strict = E.direction_agreement(pred, gold, idx, band_days=0)
    assert strict["total"] == 60 and strict["band_days"] == 0, strict
    assert strict["agree"] == 54 and strict["disagree"] == 6, strict
    assert abs(strict["rate"] - 0.9) < 1e-12

    loose = E.direction_agreement(pred, gold, idx, band_days=3)
    assert loose["band_days"] == 3
    assert loose["total"] == 60 - 7 - 7, loose  # 遮掉 17..23 與 37..43
    assert loose["disagree"] == 0 and abs(loose["rate"] - 1.0) < 1e-12, loose

    # 預測完全沒覆蓋 → 全算 disagree，不是「不算」
    empty = E.direction_agreement([], gold, idx, band_days=0)
    assert empty["agree"] == 0 and empty["total"] == 60 and empty["rate"] == 0.0


@check("direction_agreement：gold_df 與 gold_segments 等價（呼叫端不必先轉）")
def test_direction_gold_df() -> None:
    idx = make_index(40)
    gold = segments_at(idx, [20])
    df = label_frame([(s, e, lab, "main") for s, e, lab in gold])
    pred = segments_at(idx, [22])
    a = E.direction_agreement(pred, gold, idx, band_days=3)
    b = E.direction_agreement(pred, [], idx, band_days=3, gold_df=df)
    assert a == b, (a, b)


# --------------------------------------------------------------------------- #
# 5. 單窗與彙總
# --------------------------------------------------------------------------- #
@check("evaluate_window：keys 齊全、tol 來自 cfg、段數與天數正確")
def test_evaluate_window() -> None:
    idx = make_index(50)
    gold = segments_at(idx, [20])
    df = label_frame([(s, e, lab, "main") for s, e, lab in gold])
    cfg = {"labeling": {"boundary_tolerance_days": 0, "ignore_band_days": 3}}
    got = E.evaluate_window(idx, gold, df, cfg=cfg)
    for key in (
        "tp", "fp", "fn", "precision", "recall", "f1", "n_pred", "n_gold",
        "matches", "count_ratio", "pred_segments_count", "gold_segments_count",
        "direction", "tol_days", "n_days", "merged_pairs",
    ):
        assert key in got, key
    assert got["tol_days"] == 0 and got["n_days"] == 50
    assert got["gold_segments_count"] == 2 and got["pred_segments_count"] == 2
    assert abs(got["f1"] - 1.0) < 1e-12, got["f1"]
    assert got["count_ratio"] == 1.0
    assert got["direction"]["band_days"] == 3 and got["direction"]["rate"] == 1.0
    # 不給 cfg → 用 config.toml 的 boundary_tolerance_days = 5
    assert E.evaluate_window(idx, gold, df)["tol_days"] == 5


@check("aggregate：micro 用總 tp/fp/fn、macro 每窗平均（小窗不被大窗吃掉）")
def test_aggregate_micro_macro() -> None:
    rows = [
        {"f1": 1.0, "precision": 1.0, "recall": 1.0, "tp": 3, "fp": 0, "fn": 0,
         "count_ratio": 1.0, "direction": {"rate": 1.0}},
        {"f1": 0.0, "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 300,
         "count_ratio": 0.0, "direction": {"rate": 0.0}},
    ]
    got = E.aggregate(rows)
    assert got["windows"] == 2
    assert abs(got["macro_boundary_f1"] - 0.5) < 1e-12, got["macro_boundary_f1"]
    assert got["micro"]["f1"] < 0.05, got["micro"]
    assert got["micro"]["f1"] < got["macro_boundary_f1"], "micro 應該被大窗拖下來"
    assert got["micro"]["tp"] == 3 and got["micro"]["fn"] == 300
    assert got["windows_ge_0_6"] == 1
    assert got["count_ratio_median"] == 0.5
    assert got["windows_count_within_30pct"] == 1, got["windows_count_within_30pct"]
    assert abs(got["direction_rate_mean"] - 0.5) < 1e-12


@check("aggregate：nan 略過、空清單不炸（沒有樣本就回 nan）")
def test_aggregate_empty() -> None:
    got = E.aggregate([])
    assert got["windows"] == 0
    assert math.isnan(got["macro_boundary_f1"]) and math.isnan(got["median_boundary_f1"])
    assert math.isnan(got["micro"]["f1"]) and math.isnan(got["count_ratio_median"])
    assert math.isnan(got["direction_rate_mean"])
    assert got["windows_ge_0_6"] == 0 and got["windows_count_within_30pct"] == 0
    assert E.aggregate(None)["windows"] == 0

    mixed = [
        {"f1": float("nan"), "tp": 0, "fp": 0, "fn": 0, "count_ratio": float("nan"),
         "direction": {"rate": float("nan")}},
        {"f1": 0.8, "tp": 4, "fp": 1, "fn": 0, "count_ratio": 1.1,
         "direction": {"rate": 0.9}},
    ]
    got = E.aggregate(mixed)
    assert abs(got["macro_boundary_f1"] - 0.8) < 1e-12, got["macro_boundary_f1"]
    assert got["windows_ge_0_6"] == 1 and abs(got["direction_rate_mean"] - 0.9) < 1e-12


# --------------------------------------------------------------------------- #
# 6. 真實資料的邊界情況（012553：標注延伸到 NAV 之後）
# --------------------------------------------------------------------------- #
@check("段超出 index（012553 情況）：起點超出忽略、部分覆蓋照常裁切")
def test_segments_outside_index() -> None:
    idx = make_index(30)
    beyond = pd.Timestamp(idx[-1]) + pd.Timedelta(days=400)
    gold_df = label_frame([(idx[0], beyond, "up", "main")])
    got = E.evaluate_window(idx, [(idx[0], beyond, "up")], gold_df)
    assert got["n_gold"] == 0, "唯一一段的起點在 0 → 沒有邊界"
    assert math.isnan(got["f1"]), got["f1"]
    assert got["direction"]["total"] == 30, got["direction"]
    assert got["direction"]["agree"] == 30

    segs = [(beyond, beyond, "up")]
    assert E.boundary_positions(segs, idx).tolist() == []
    assert E.day_labels_from_segments(segs, idx).tolist() == [3] * 30


# --------------------------------------------------------------------------- #
# 6b. 相鄰同標籤的 flip-flop（逐日標籤上不可區分 → 必然的 FN）
# --------------------------------------------------------------------------- #
@check("合併規則：相接同標籤→1 段、相鄰不同標籤不合併、有 gap 同標籤不合併")
def test_merge_adjacent() -> None:
    idx = make_index(30)
    # (a) 相接（end_date 次日就是下一段 start_date）且同標籤 → 併成一段，邊界 0 個
    adj = label_frame(
        [
            (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10"), "range", "main"),
            (pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-20"), "range", "main"),
        ]
    )
    segs = E.segments_from_labels(adj)
    assert segs == [(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-20"), "range")], segs
    assert E.boundary_positions(segs, idx).tolist() == []
    # 原樣（merge=False）還是 2 段，第 2 段起點在 2024-01-11
    raw = E.segments_from_labels(adj, merge=False)
    assert len(raw) == 2 and E.boundary_positions(raw, idx).tolist() == [8], raw

    # (b) 相鄰但不同標籤 → 不合併
    diff = label_frame(
        [
            (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10"), "up", "main"),
            (pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-20"), "down", "main"),
        ]
    )
    assert len(E.segments_from_labels(diff)) == 2

    # (c) 同標籤但中間有 gap（空一天）→ 不合併，邊界保留
    gap = label_frame(
        [
            (idx[0], idx[9], "range", "main"),
            (idx[11], idx[20], "range", "main"),
        ]
    )
    got = E.segments_from_labels(gap)
    assert len(got) == 2, got
    assert E.boundary_positions(got, idx).tolist() == [11]

    # 重疊（end_date 伸進下一段）→ 合併，end 取較大者
    overlap = label_frame(
        [
            (idx[0], idx[15], "range", "main"),
            (idx[10], idx[20], "range", "main"),
        ]
    )
    assert E.segments_from_labels(overlap) == [(idx[0], idx[20], "range")]
    # 不同 scale 不會被湊在一起
    mixed = label_frame(
        [
            (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10"), "range", "main"),
            (pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-20"), "range", "sub"),
        ]
    )
    assert len(E.segments_from_labels(mixed)) == 1
    assert len(E.segments_from_labels(mixed, scale="sub")) == 1


@check("週五→週一同標籤（日曆不相接、逐日不可見）：gold 邊界被丟掉")
def test_weekend_adjacent_invisible() -> None:
    idx = make_index(30)  # bdate_range：idx[9]=週五、idx[10]=週一
    raw = [
        (idx[0], idx[9], "range"),
        (idx[10], idx[19], "range"),
    ]
    # 日曆合併規則不管它（跨週末），boundary_positions 仍然看得到位置 10
    assert E.boundary_positions(raw, idx).tolist() == [10]
    got = E.boundary_prf1([], raw, idx, tol_days=5)
    assert got["n_gold"] == 0, got
    assert got["merged_pairs"] == 1, got
    assert got["matches"] == []


@check("merged_pairs：boundary_prf1 回報、evaluate_window 帶出、aggregate 加總")
def test_merged_pairs_plumbing() -> None:
    idx = make_index(30)
    gold_df = label_frame(
        [
            (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10"), "range", "main"),
            (pd.Timestamp("2024-01-11"), pd.Timestamp("2024-01-20"), "range", "main"),
            (pd.Timestamp("2024-01-21"), pd.Timestamp("2024-01-31"), "range", "main"),
        ]
    )
    segs = E.segments_from_labels(gold_df)
    assert len(segs) == 1, segs
    raw = E.segments_from_labels(gold_df, merge=False)
    got = E.boundary_prf1(raw, raw, idx, tol_days=0)
    assert got["merged_pairs"] == 2 and got["merged_pairs_pred"] == 2, got
    assert got["n_gold"] == 0 and math.isnan(got["f1"])
    # 已合併過的段再丟進去 → 0（idempotent）
    assert E.boundary_prf1(segs, segs, idx, tol_days=0)["merged_pairs"] == 0

    win = E.evaluate_window(idx, segs, gold_df)
    assert win["merged_pairs"] == 2, win["merged_pairs"]
    assert win["gold_segments_count"] == 1
    summary = E.aggregate([win, win])
    assert summary["merged_pairs"] == 4, summary["merged_pairs"]
    assert E.aggregate([])["merged_pairs"] == 0


@check("count_ratio：分母用合併後的段數（12 段→6 段不再回 0.5）")
def test_count_ratio_merged_denominator() -> None:
    idx = make_index(30)
    days = pd.date_range("2024-01-01", periods=24, freq="D")
    # 每兩列日曆相接且同標籤 → 6 段；原樣 12 列
    rows = [
        (days[2 * k], days[2 * k + 1], E.LABEL_ORDER[(k // 2) % 3], "main")
        for k in range(12)
    ]
    gold_df = label_frame(rows)
    gold = E.segments_from_labels(gold_df)
    assert len(gold) == 6 and len(E.segments_from_labels(gold_df, merge=False)) == 12

    # 預測數量抓對了 → 1.0（修復前：6/12 = 0.5）
    assert E.segment_count_ratio(gold, gold_df, idx) == 1.0
    got = E.evaluate_window(idx, gold, gold_df)
    assert got["count_ratio"] == 1.0, got["count_ratio"]
    assert got["n_gold_segments"] == 6 and got["n_pred_segments"] == 6, got
    assert got["n_gold"] == 5  # 切點數是另一回事
    # 直接吃 7 欄 DataFrame 也走合併後的段數
    assert E.segment_count_ratio(gold_df, gold_df, idx) == 1.0
    # 真正過度切段（12 段、標籤交錯所以合併不了）→ 2.0
    over = [(idx[i], idx[i], E.LABEL_ORDER[i % 3]) for i in range(12)]
    assert E.segment_count_ratio(over, gold_df, idx) == 2.0


@check("count_ratio：週五→週一同標籤算 1 段（與 F1 同一份金標）")
def test_count_ratio_weekend() -> None:
    idx = make_index(30)
    raw_gold = [(idx[0], idx[9], "range"), (idx[10], idx[19], "range")]
    df = label_frame([(s, e, lab, "main") for s, e, lab in raw_gold])
    pred = [(idx[0], idx[19], "range")]  # 逐日標籤上正確答案就是一段
    got = E.evaluate_window(idx, pred, df)
    assert got["n_gold"] == 0, "邊界在逐日標籤上不可見，不是 F1 的目標"
    assert got["n_gold_segments"] == 1, got["n_gold_segments"]
    assert got["count_ratio"] == 1.0, got["count_ratio"]
    assert got["pred_segments_count"] == 1
    # 不給 index 就看不到週末接縫（文件已明說要精確對齊 F1 必須傳 index）
    assert E.segment_count_ratio(pred, raw_gold) == 0.5


@check("count_ratio：金標超出 NAV（012553）只算 NAV 蓋得到的段、零交易日段不計")
def test_count_ratio_truncated() -> None:
    idx = make_index(20)
    beyond = pd.Timestamp(idx[-1]) + pd.Timedelta(days=200)
    gold_df = label_frame(
        [
            (idx[0], idx[4], "up", "main"),
            (idx[5], idx[9], "down", "main"),
            (idx[10], idx[19], "range", "main"),
            # 只蓋到週末、一個交易日都沒有的段 → 不進分母
            (pd.Timestamp("2024-01-13"), pd.Timestamp("2024-01-14"), "up", "main"),
            # 整段落在 NAV 之後 → 不進分母
            (beyond, beyond + pd.Timedelta(days=10), "up", "main"),
        ]
    )
    gold = E.segments_from_labels(gold_df)
    assert len(gold) == 5, gold
    pred = [(idx[0], idx[4], "up"), (idx[5], idx[9], "down"), (idx[10], idx[19], "range")]
    got = E.evaluate_window(idx, pred, gold_df)
    assert got["n_gold_segments"] == 3, got["n_gold_segments"]
    assert got["n_pred_segments"] == 3, got["n_pred_segments"]
    assert got["count_ratio"] == 1.0, got["count_ratio"]
    assert got["n_gold"] == 2 and abs(got["f1"] - 1.0) < 1e-12, got["n_gold"]
    # 零交易日的段在 day_labels 上不會硬塞值；段數比的分母也不會把它算進去
    weekend = [(pd.Timestamp("2024-01-13"), pd.Timestamp("2024-01-14"), "up")]
    assert E.day_labels_from_segments(weekend, idx).tolist() == [3] * 20
    # boundary_positions 只負責對齊（週六 → 下一個交易日），可評分視圖才會丟掉它
    assert E.boundary_positions(weekend, idx).tolist() == [10]
    assert math.isnan(E.segment_count_ratio([], weekend, idx))


@check("evaluate_all：002910 oracle 機率解碼 → micro F1=1.0（GT 已無相鄰同標籤）")
def test_oracle_decode_real_flipflop() -> None:
    try:
        from trendseg import decode as D
    except Exception as exc:  # noqa: BLE001 - 解碼器不在就跳過，不硬失敗
        print(f"  [skip] 無法匯入 trendseg.decode：{exc}")
        return
    cfg = dataio.load_config()
    stem = "002910_20170125_20190630"
    entry = next((e for e in dataio.list_label_entries(cfg) if e.path.stem == stem), None)
    if entry is None:
        print(f"  [skip] data/labelled 找不到 {stem}")
        return
    try:
        nav = dataio.load_window_nav(entry.fund, entry.start, entry.end, cfg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"  [skip] 讀不到 {stem} 的淨值：{exc}")
        return

    gold_df = load_labels(entry.path)
    gold = E.segments_from_labels(gold_df)
    raw = E.segments_from_labels(gold_df, merge=False)
    # 2026-12-12 起這批 GT 已做過 leak/flip-flop 清理：窗口內不再有相鄰同標籤，
    # 因此 oracle 解碼要能 1:1 重現金標（原本用來驗證 flip-flop 合併的前提已不成立，
    # 合併邏輯改由既有的 segments_from_labels 單元測試覆蓋）。
    assert len(raw) == len(gold), "前提：清理後不應再有相鄰同標籤"

    idx = nav.index
    day = E.day_labels_from_segments(gold, idx)
    probs = np.zeros((len(idx), 3))
    probs[np.arange(len(idx)), day] = 1.0  # oracle：金標當天機率 1
    pred = D.decode_segments(probs, idx, cfg)

    res = E.evaluate_all({stem: pred}, windows=[entry], cfg=cfg)
    s = res["summary"]
    assert s["windows"] == 1
    assert s["micro"]["f1"] == 1.0, (s["micro"], res["windows"][0]["matches"])
    assert s["merged_pairs"] == 0, s["merged_pairs"]
    print(
        f"  [real] {stem}: {len(idx)} 交易日、pred {len(pred)} 段 / "
        f"{res['windows'][0]['n_pred']} 個邊界、micro F1={s['micro']['f1']:.4f}、"
        f"merged_pairs={s['merged_pairs']}"
    )


# --------------------------------------------------------------------------- #
# 7. 真實金標整合（161725 最新窗口）
# --------------------------------------------------------------------------- #
@check("evaluate_all：真實金標 161725 — 內點平移 2 日 F1 高、平移 6 日（tol=5）F1=0")
def test_evaluate_all_real() -> None:
    cfg = dataio.load_config()
    entries = [e for e in dataio.list_label_entries(cfg) if e.fund == "161725"]
    if not entries:
        print("  [skip] data/labelled 找不到 161725 的窗口，略過整合檢查")
        return
    entry = max(entries, key=lambda e: (e.start, e.end))
    key = entry.path.stem
    try:
        nav = dataio.load_window_nav(entry.fund, entry.start, entry.end, cfg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"  [skip] 讀不到 {key} 的淨值：{exc}")
        return

    gold_df = load_labels(entry.path)
    gold = E.segments_from_labels(gold_df)
    assert len(gold) >= 2, (key, gold)
    index = nav.index
    assert len(index) > 100, (key, len(index))

    near = E.evaluate_all(
        {key: segments_at(index, _shift_cuts(index, gold, 2))}, windows=[entry], cfg=cfg
    )
    # 負控制：全部內點平移 6 個交易日，tol=5 → 一個都對不上（硬要求 3）
    far = E.evaluate_all(
        {key: segments_at(index, _shift_cuts(index, gold, 6))}, windows=[entry], cfg=cfg
    )
    assert len(near["windows"]) == 1 and near["skipped"] == [], near["skipped"]
    assert near["windows"][0]["fund"] == "161725"
    assert near["windows"][0]["window"] == key

    nf1 = near["summary"]["micro"]["f1"]
    ff1 = far["summary"]["micro"]["f1"]
    assert nf1 >= 0.9, (key, nf1)
    assert ff1 == 0.0, (key, ff1)
    assert near["summary"]["windows"] == 1
    assert far["windows"][0]["tp"] == 0, far["windows"][0]["matches"]
    print(
        f"  [real] {key}: {len(index)} 交易日、金標 {len(gold)} 段 / "
        f"{near['windows'][0]['n_gold']} 個邊界；平移 2 日 micro F1={nf1:.4f}、"
        f"平移 6 日（tol=5）micro F1={ff1:.4f}"
    )


# --------------------------------------------------------------------------- #
def main() -> int:
    failed = 0
    for name, fn in CHECKS:
        try:
            fn()
            print(f"[ok] {name}")
        except Exception:
            failed += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(("ALL PASS " if failed == 0 else "FAILED ") + f"{len(CHECKS) - failed}/{len(CHECKS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001 - 舊環境不支援就算了
        pass
    sys.exit(main())
