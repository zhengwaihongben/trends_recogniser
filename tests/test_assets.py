"""tests/test_assets.py — 資產類別與分池切分的純 assert 自檢（不使用 pytest）。

跑法::

    python -X utf8 -B tests\\test_assets.py

通過時最後印 ``PASS: n checks``。風格照 ``tests/test_baseline.py``。
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg.assets as assets  # noqa: E402
import trendseg.baseline as bl  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def checks_equal(got, want, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert got == want, f"{msg}：got={got!r} want={want!r}"


def _raises_value_error(fn, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(msg)


# --------------------------------------------------------------------------- #
# assets.asset_class
# --------------------------------------------------------------------------- #
SHAPE_CASES = [
    ("SH000001", "index"),
    ("SZ399006", "index"),
    ("BJ899050", "index"),
    ("600519", "stock"),   # 預設個股清單
    ("SH600519", "stock"),  # 市場前綴也要認得
    ("AAPL", "stock"),
    ("US.AAPL", "stock"),
    ("spy", "stock"),      # 大小寫不敏感
    ("000001", "fund"),    # 華夏成長：6 位數、不在 stocks → 基金
    ("161725", "fund"),
    ("159915", "fund"),    # 場內 ETF 留在基金池
]


def test_asset_class_by_shape() -> None:
    for code, expected in SHAPE_CASES:
        checks_equal(assets.asset_class(code), expected, f"asset_class({code})")


def test_asset_class_config_override() -> None:
    cfg = {"assets": {"stocks": ["123456"]}}
    checks_equal(assets.asset_class("123456", cfg), "stock", "config 指定個股")
    checks_equal(assets.asset_class("123456"), "fund", "沒設定就是基金")


def test_asset_class_rejects_empty() -> None:
    _raises_value_error(lambda: assets.asset_class("   "), "空代碼要 ValueError")


def test_group_codes() -> None:
    groups = assets.group_codes(["600519", "SH000001", "000001", "AAPL"])
    checks_equal(set(groups), set(assets.ASSET_CLASSES), "三個類別都要存在")
    checks_equal(groups["index"], ["SH000001"], "index 分組")
    checks_equal(groups["stock"], ["600519", "AAPL"], "stock 分組（排序）")
    checks_equal(groups["fund"], ["000001"], "fund 分組")
    checks_equal(assets.group_codes(["AAPL"])["index"], [], "空類別要是空 list")


def test_classify_normalises_keys() -> None:
    checks_equal(
        assets.classify(["aapl", " SH000001 "]),
        {"AAPL": "stock", "SH000001": "index"},
        "classify 的 key 要正規化",
    )


# --------------------------------------------------------------------------- #
# baseline.stage0_split_by_asset
# --------------------------------------------------------------------------- #
def _corpus() -> list[str]:
    indices = [f"SH00000{i}" for i in range(1, 9)]
    stocks = ["600028", "600276", "600519", "601088", "AAPL", "TSLA"]
    funds = [f"0000{i:02d}" for i in range(1, 13)]
    return indices + stocks + funds


def _check_invariants(split: dict, codes: list[str]) -> None:
    train, dev, test = (set(split[k]) for k in ("train", "dev", "test"))
    check(not (train & dev), "train∩dev 必須為空")
    check(not (train & test), "train∩test 必須為空")
    check(not (dev & test), "dev∩test 必須為空")
    checks_equal(train | dev | test, set(codes), "三組聯集要等於全部代碼")
    check(bool(test), "test 不可為空")


def test_split_by_asset_covers_every_class() -> None:
    codes = _corpus()
    split = bl.stage0_split_by_asset(codes)
    _check_invariants(split, codes)
    classes = set(assets.classify(split["test"]).values())
    checks_equal(classes, {"index", "stock", "fund"}, "test 要三類齊全（個股有 test 覆蓋）")
    # 語料 6 檔個股 → stock 配額 (4,2) 需留 1 檔給 train，實際 (4,1)。
    checks_equal((len(split["test"]), len(split["dev"])), (10, 4), "預設配額 3+4+3 / 2+1+1")


def test_split_by_asset_order_independent() -> None:
    codes = _corpus()
    shuffled = list(codes)
    random.Random(7).shuffle(shuffled)
    checks_equal(bl.stage0_split_by_asset(codes), bl.stage0_split_by_asset(shuffled), "與輸入順序無關")


def test_split_by_asset_small_class_keeps_train() -> None:
    codes = ["SH000001", "SH000300", "600519", "000001", "000002", "161725"]
    split = bl.stage0_split_by_asset(codes)
    _check_invariants(split, codes)
    check(bool(split["train"]), "小樣本時 train 不可為空")


def test_split_by_asset_rejects_empty() -> None:
    _raises_value_error(lambda: bl.stage0_split_by_asset([]), "空 codes 要 ValueError")


def test_split_by_asset_quotas_override() -> None:
    codes = _corpus()
    split = bl.stage0_split_by_asset(
        codes, quotas={"index": (1, 1), "stock": (1, 0), "fund": (1, 0)}
    )
    _check_invariants(split, codes)
    checks_equal((len(split["test"]), len(split["dev"])), (3, 1), "自訂配額")


def test_split_for_codes_dispatch() -> None:
    codes = _corpus()
    checks_equal(bl.split_for_codes(codes, mode="asset"), bl.stage0_split_by_asset(codes), "asset 分派")
    checks_equal(bl.split_for_codes(codes, mode="md5"), bl.stage0_split(codes), "md5 分派")


def test_split_for_codes_reads_config() -> None:
    codes = _corpus()
    cfg = {"split": {"mode": "asset"}}
    checks_equal(bl.split_for_codes(codes, cfg=cfg), bl.stage0_split_by_asset(codes, cfg), "讀 [split].mode")


def test_split_for_codes_rejects_unknown_mode() -> None:
    _raises_value_error(lambda: bl.split_for_codes(_corpus(), mode="nope"), "未知模式要 ValueError")


def main() -> None:
    test_asset_class_by_shape()
    test_asset_class_config_override()
    test_asset_class_rejects_empty()
    test_group_codes()
    test_classify_normalises_keys()
    test_split_by_asset_covers_every_class()
    test_split_by_asset_order_independent()
    test_split_by_asset_small_class_keeps_train()
    test_split_by_asset_rejects_empty()
    test_split_by_asset_quotas_override()
    test_split_for_codes_dispatch()
    test_split_for_codes_reads_config()
    test_split_for_codes_rejects_unknown_mode()
    print(f"PASS: {CHECKS} checks")


if __name__ == "__main__":
    main()
