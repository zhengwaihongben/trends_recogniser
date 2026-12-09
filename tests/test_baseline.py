"""tests/test_baseline.py — Stage 0 baseline 的純 assert 自檢（不使用 pytest）。

跑法::

    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B tests\\test_baseline.py

通過時最後印 ``PASS: n checks``。風格照 ``tests/test_core.py``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import baseline as bl  # noqa: E402
from trendseg import labeling, train_data  # noqa: E402
from trendseg.eval import day_labels_from_segments, segments_from_labels  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


# --------------------------------------------------------------------------- #
# 合成資料
# --------------------------------------------------------------------------- #


def make_nav(drifts, noise: float = 0.0015, seed: int = 7, start: str = "2020-01-02"):
    """用「逐段漂移 + 白噪」造 NAV；drifts 例如 [0.004]*60 + [-0.004]*60。"""
    rng = np.random.default_rng(seed)
    n = len(drifts)
    log_nav = np.cumsum(np.asarray(drifts, dtype=float) + rng.normal(0.0, noise, n))
    nav = np.exp(log_nav)
    index = pd.bdate_range(start, periods=n)
    df = pd.DataFrame(
        {
            "nav": nav,
            "log_nav": log_nav,
            "ret": np.concatenate([[0.0], np.diff(log_nav)]),
        },
        index=index,
    )
    df.index.name = "date"
    return df


def seg_labels(segments) -> list[str]:
    return [str(s[2]) for s in segments]


def assert_full_coverage(segments, index, name: str) -> None:
    assert segments, f"{name}: 沒有任何段"
    assert segments[0][0] == index[0], f"{name}: 未從第一天開始"
    assert segments[-1][1] == index[-1], f"{name}: 未到最後一天"
    for prev, cur in zip(segments, segments[1:]):
        assert cur[0] == next_trading(prev[1], index), \
            f"{name}: 段之間不連續（{prev[1]} → {cur[0]}）"
        assert prev[1] < cur[0], f"{name}: 段有重疊"
    for start, end, label in segments:
        assert start <= end, f"{name}: 段 {start}..{end} 起訖顛倒"
        assert label in labeling.LABELS, f"{name}: 非法標籤 {label}"


def next_trading(ts, index):
    pos = index.get_indexer([ts])[0]
    if pos < 0 or pos + 1 >= len(index):
        return None
    return index[pos + 1]


# --------------------------------------------------------------------------- #
# 1. 標籤編碼必須跟專案既有定義一致
# --------------------------------------------------------------------------- #


def test_label_order() -> None:
    check(bl.LABEL_ORDER == labeling.LABELS,
          f"LABEL_ORDER {bl.LABEL_ORDER} != labeling.LABELS {labeling.LABELS}")
    check(bl.CODE_OF == {"up": 0, "down": 1, "range": 2},
          f"逐日編碼錯誤：{bl.CODE_OF}（應為 up=0, down=1, range=2）")
    check(tuple(train_data.LABEL_ORDER) == bl.LABEL_ORDER,
          f"train_data.LABEL_ORDER {train_data.LABEL_ORDER} != {bl.LABEL_ORDER}")


# --------------------------------------------------------------------------- #
# 2. all-range baseline
# --------------------------------------------------------------------------- #


def test_all_range() -> None:
    nav = make_nav([0.001] * 40)
    index = nav.index

    labels = bl.all_range_predict(index)
    check(labels.shape == (40,) and np.issubdtype(labels.dtype, np.integer),
          f"all_range_predict 形狀/型別錯誤：{labels.shape} {labels.dtype}")
    check(np.all(labels == bl.CODE_OF["range"]), "all_range_predict 不是全部 range")

    segs = bl.labels_to_segments(labels, index)
    check(len(segs) == 1, f"all-range 應為 1 段，實際 {len(segs)} 段")
    check(segs[0][0] == index[0] and segs[0][1] == index[-1] and segs[0][2] == "range",
          f"all-range 段未覆蓋首尾：{segs[0]}")

    direct = bl.all_range_segments(index)
    check(direct == [(index[0], index[-1], "range")],
          f"all_range_segments 形式不對：{direct}")


# --------------------------------------------------------------------------- #
# 3. rule_slope 在合成 up-down-up 上切出 3 段
# --------------------------------------------------------------------------- #


def test_rule_slope_three_segments() -> None:
    up = [0.005] * 60
    down = [-0.005] * 60
    nav = make_nav(up + down + up, noise=0.0012, seed=11)
    index = nav.index

    labels = bl.rule_slope_predict(nav)
    check(labels.shape == (180,) and np.issubdtype(labels.dtype, np.integer),
          f"rule_slope_predict 形狀/型別錯誤：{labels.shape} {labels.dtype}")
    check(set(np.unique(labels)) <= {0, 1, 2}, f"出現非法標籤：{np.unique(labels)}")

    segs = bl.labels_to_segments(labels, index)
    assert_full_coverage(segs, index, "rule_slope up-down-up")
    check(len(segs) == 3, f"up-down-up 應切 3 段，實際 {len(segs)} 段：{seg_labels(segs)}")
    check(seg_labels(segs) == ["up", "down", "up"],
          f"段方向不對：{seg_labels(segs)}")

    min_len = 5  # config [scale.main].min_len（2026-12-09 由 10 下修）
    # 每段天數（含端點）都 >= min_len
    lengths = []
    for start, end, _ in segs:
        a = index.get_indexer([start])[0]
        b = index.get_indexer([end])[0]
        lengths.append(b - a + 1)
    check(min(lengths) >= min_len, f"有段短於 min_len={min_len}：{lengths}")

    # 邊界要落在真實轉折附近（±window 天內）
    turns = [index[60], index[120]]
    close = all(any(abs((s - t).days) <= 30 for s, _, _ in segs[1:]) for t in turns)
    check(close, f"切點離真實轉折太遠：{[str(s.date()) for s, _, _ in segs]}")


def test_rule_slope_flat_is_single() -> None:
    # 完全平坦（無噪）：斜率 0 → 全部 range，收斂成 1 段
    flat = make_nav([0.0] * 80, noise=0.0, seed=3)
    labels = bl.rule_slope_predict(flat)
    segs = bl.labels_to_segments(labels, flat.index)
    assert_full_coverage(segs, flat.index, "rule_slope flat")
    check(len(segs) == 1 and segs[0][2] == "range",
          f"平坦序列應為 1 段 range，實際 {seg_labels(segs)}")

    # 有噪的盤整：段數不該爆掉，且每段都 >= min_len（absorb 後的不變量）
    noisy = make_nav([0.0] * 200, noise=0.0008, seed=3)
    segs = bl.labels_to_segments(bl.rule_slope_predict(noisy), noisy.index)
    assert_full_coverage(segs, noisy.index, "rule_slope noisy flat")
    lengths = [noisy.index.get_indexer([e])[0] - noisy.index.get_indexer([s])[0] + 1
               for s, e, _ in segs]
    check(min(lengths) >= 5, f"有段短於 min_len=5：{lengths}")
    # 純 random walk 的斜率 t 值本來就常假性過門檻，段數多寡是 baseline 的
    # 誠實表現（由 count_ratio 量測），這裡只記錄、不當成 bug。
    print(f"  [info] 200 日盤整（noise=8e-4）→ {len(segs)} 段 {seg_labels(segs)}")


# --------------------------------------------------------------------------- #
# 4. hmm baseline 不崩且標籤合法
# --------------------------------------------------------------------------- #


def test_hmm_synthetic() -> None:
    nav = make_nav([0.004] * 120, noise=0.001, seed=5)
    index = nav.index
    labels = bl.hmm_predict(nav)
    check(labels.shape == (120,), f"hmm_predict 長度錯誤：{labels.shape}")
    check(np.issubdtype(labels.dtype, np.integer), f"hmm_predict dtype 非整數：{labels.dtype}")
    check(set(np.unique(labels)) <= {0, 1, 2}, f"hmm 出現非法標籤：{np.unique(labels)}")

    segs = bl.labels_to_segments(labels, index)
    assert_full_coverage(segs, index, "hmm rising")

    # 與 eval 的段轉換來回一致（同樣的 labels 走 eval 路線應得到同樣的逐日標籤）
    via_eval = segments_from_labels(
        pd.DataFrame(
            [(s, e, lb, "main") for s, e, lb in segs],
            columns=["start_date", "end_date", "label", "scale"],
        ).assign(fund="SYN", source="test", note=""),
        scale="main",
    )
    round_trip = day_labels_from_segments(via_eval, index)
    check(np.array_equal(round_trip.astype(int), labels),
          "labels → segments → eval → labels 來回不一致")


# --------------------------------------------------------------------------- #
# 5. labels_to_segments
# --------------------------------------------------------------------------- #


def test_labels_to_segments() -> None:
    index = pd.bdate_range("2021-01-04", periods=6)
    labels = np.array([0, 0, 2, 2, 1, 1])  # up up range range down down
    segs = bl.labels_to_segments(labels, index)
    check(len(segs) == 3, f"相鄰同標籤應合併成 3 段，實際 {len(segs)}：{seg_labels(segs)}")
    check(seg_labels(segs) == ["up", "range", "down"], f"段標籤錯誤：{seg_labels(segs)}")
    check(segs[0] == (index[0], index[1], "up"), f"第一段端點錯誤：{segs[0]}")
    check(segs[2] == (index[4], index[5], "down"), f"末段端點錯誤：{segs[2]}")

    single = bl.labels_to_segments(np.array([2, 2, 2]), index[:3])
    check(len(single) == 1 and single[0] == (index[0], index[2], "range"),
          f"全同標籤應為 1 段：{single}")

    raised = False
    try:
        bl.labels_to_segments(np.array([0, 1]), index)
    except ValueError:
        raised = True
    check(raised, "長度不符時應丟 ValueError")


# --------------------------------------------------------------------------- #
# 6. stage0_split 決定性 + 分割完整性
# --------------------------------------------------------------------------- #


def test_stage0_split_synthetic() -> None:
    codes = [f"SH00000{i}" for i in range(1, 10)] + [f"00{i}25{i}" for i in range(1, 12)]
    a = bl.stage0_split(codes)
    b = bl.stage0_split(list(reversed(codes)))
    check(a == b, f"stage0_split 兩次結果不同：{a} vs {b}")

    sets = {k: set(v) for k, v in a.items()}
    check(not (sets["train"] & sets["dev"]) and not (sets["train"] & sets["test"])
          and not (sets["dev"] & sets["test"]), "三組有交集")
    check(sets["train"] | sets["dev"] | sets["test"] == set(codes), "聯集不等於全部 codes")
    check(len(a["test"]) == 8 and len(a["dev"]) == 4,
          f"test/dev 數量錯誤：{len(a['test'])}/{len(a['dev'])}")
    check(any(bl.is_index_code(c) for c in a["test"])
          and any(not bl.is_index_code(c) for c in a["test"]), "test 未同時含指數與基金")
    check(sum(1 for c in a["dev"] if bl.is_index_code(c)) == 2
          and sum(1 for c in a["dev"] if not bl.is_index_code(c)) == 2,
          f"dev 應為 2 指數 + 2 基金：{a['dev']}")
    check(sum(1 for c in a["test"] if bl.is_index_code(c)) == 3
          and sum(1 for c in a["test"] if not bl.is_index_code(c)) == 5,
          f"test 應為 3 指數 + 5 基金：{a['test']}")


def test_stage0_split_real_data() -> None:
    from trendseg.dataio import list_label_entries

    entries = list_label_entries()
    codes = sorted({e.fund for e in entries})
    split = bl.stage0_split(codes)
    check(len(codes) > 0, "找不到任何標的")
    check(sorted(split["train"] + split["dev"] + split["test"]) == codes,
          "真實資料切分未完整覆蓋")
    n_index = sum(1 for c in codes if bl.is_index_code(c))
    check(n_index >= 3, f"指數檔數異常：{n_index}")
    check(any(bl.is_index_code(c) for c in split["test"]), "真實資料 test 缺少指數")
    check(any(not bl.is_index_code(c) for c in split["test"]), "真實資料 test 缺少基金")
    print(f"  [info] {len(codes)} 檔（{n_index} 指數）→ "
          f"train={len(split['train'])} dev={len(split['dev'])} test={len(split['test'])}")
    print(f"  [info] test={split['test']}")
    print(f"  [info] dev={split['dev']}")


# --------------------------------------------------------------------------- #
# 7. 真實窗口 smoke：段轉換與 eval 對齊
# --------------------------------------------------------------------------- #


def test_real_window_segments() -> None:
    from trendseg.dataio import list_label_entries, load_window_nav

    entries = list_label_entries()
    check(bool(entries), "data/labelled/ 沒有窗口")
    entry = entries[0]
    nav = load_window_nav(entry.fund, entry.start, entry.end)
    labels = bl.all_range_predict(nav.index)
    segs = bl.labels_to_segments(labels, nav.index)
    assert_full_coverage(segs, nav.index, "real all-range")

    gold = segments_from_labels(load_labels(entry.path), scale="main")
    check(bool(gold), f"{entry.path.name} 沒有 main 金標段")
    assert_full_coverage(gold, nav.index, f"{entry.path.stem} gold")


# --------------------------------------------------------------------------- #


def main() -> int:
    test_label_order()
    test_all_range()
    test_rule_slope_three_segments()
    test_rule_slope_flat_is_single()
    test_hmm_synthetic()
    test_labels_to_segments()
    test_stage0_split_synthetic()
    test_stage0_split_real_data()
    test_real_window_segments()
    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
