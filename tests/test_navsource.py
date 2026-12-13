"""tests/test_navsource.py — 抓取分流（基金 vs 交易所）的純 assert 自檢（不使用 pytest）。

跑法::

    python -X utf8 -B tests\\test_navsource.py

通過時最後印 ``PASS: n checks``。風格照 ``tests/test_assets.py``。
全部用打樁（`unittest.mock.patch`），不連網。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

import trendseg.dataio as dataio  # noqa: E402
import trendseg.fetch as navfetch  # noqa: E402
import trendseg.navsource as navsource  # noqa: E402
import trendseg.stockfetch as stockfetch  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def checks_equal(got, want, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert got == want, f"{msg}：got={got!r} want={want!r}"


def _raises_fetch_error(fn, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    try:
        fn()
    except navfetch.FetchError:
        return
    raise AssertionError(msg)


def _frame(navs=(1.0, 1.1, 1.2)) -> pd.DataFrame:
    days = ["2024-01-02", "2024-01-03", "2024-01-04"][: len(navs)]
    return pd.DataFrame(
        {"Date": days, "NAV": list(navs), "DailyReturn": [""] * len(days)}
    )


def _history(frame: pd.DataFrame, *, from_cache: bool, source: str = "tencent"):
    return stockfetch.StockHistory(
        code="SH600519",
        adjust="hfq",
        frame=frame,
        source=source,
        first=date(2024, 1, 2),
        last=date(2024, 1, 4),
        rows=len(frame),
        from_cache=from_cache,
        fetched_at="2026-01-01T00:00:00+00:00",
    )


# --------------------------------------------------------------------------- #
# canonical_code / kind_of
# --------------------------------------------------------------------------- #
def section_canonical() -> None:
    print("[1] canonical_code")
    checks_equal(navsource.canonical_code("600519"), "600519", "6 位數字原樣")
    checks_equal(navsource.canonical_code("sh600519"), "600519", "個股去市場前綴（檔名形式）")
    checks_equal(navsource.canonical_code("SH000001"), "SH000001", "指數保留市場前綴")
    checks_equal(navsource.canonical_code("US.AAPL"), "AAPL", "US. 前綴剝除")
    checks_equal(navsource.canonical_code(" usa "), "USA", "去空白轉大寫")
    checks_equal(navsource.canonical_code(" 000001 "), "000001", "數字去空白（基金不動）")
    for bad in ("", "   ", "US-O", "US O", "TOOLONG7", "USO!", None):
        _raises_fetch_error(lambda b=bad: navsource.canonical_code(b), f"拒絕 {bad!r}")

    print("[2] kind_of / is_exchange")
    checks_equal(navsource.kind_of("600519"), "exchange", "A 股個股走交易所")
    checks_equal(navsource.kind_of("SH000001"), "exchange", "指數走交易所")
    checks_equal(navsource.kind_of("aapl"), "exchange", "美股走交易所")
    checks_equal(navsource.kind_of("US.SPY"), "exchange", "US.SPY 走交易所")
    checks_equal(navsource.kind_of("000001"), "fund", "華夏成長仍是基金")
    checks_equal(navsource.kind_of("024973"), "fund", "6 位數基金不在 stocks 清單")
    check(navsource.is_exchange("AAPL"), "is_exchange(AAPL)")
    check(not navsource.is_exchange("024973"), "is_exchange(024973) 為 False")
    check(not navsource.is_exchange("US-O"), "形狀不合時 is_exchange 不丟例外")


# --------------------------------------------------------------------------- #
# nav_pairs
# --------------------------------------------------------------------------- #
def section_nav_pairs() -> None:
    print("[3] nav_pairs")
    d1, d2 = date(2024, 1, 2), date(2024, 1, 3)
    pairs = navsource.nav_pairs([(d2, 1.0), (d1, 2.0), (d2, 3.0), (date(2024, 1, 4), 0.0)])
    checks_equal(pairs, [(d1, 2.0), (d2, 3.0)], "list 去重（同日留最後）、排序、濾非正")

    frame = _frame()
    checks_equal(
        navsource.nav_pairs(frame),
        [
            (date(2024, 1, 2), 1.0),
            (date(2024, 1, 3), 1.1),
            (date(2024, 1, 4), 1.2),
        ],
        "DataFrame（Date 欄）轉 pairs",
    )

    indexed = pd.DataFrame(
        {"NAV": [1.0, 2.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    checks_equal(
        navsource.nav_pairs(indexed),
        [(date(2024, 1, 2), 1.0), (date(2024, 1, 3), 2.0)],
        "DataFrame（DatetimeIndex）轉 pairs",
    )
    checks_equal(navsource.nav_pairs(None), [], "None → 空")
    checks_equal(navsource.nav_pairs(pd.DataFrame()), [], "空 DataFrame → 空")
    checks_equal(navsource.nav_pairs([("壞", "x"), (d1, 1.5)]), [(d1, 1.5)], "壞列跳過")


# --------------------------------------------------------------------------- #
# full_nav
# --------------------------------------------------------------------------- #
def section_full_nav() -> None:
    print("[4] full_nav（交易所）")
    with patch.object(
        stockfetch, "full_history", return_value=_history(_frame(), from_cache=True)
    ) as full:
        pairs, note = navsource.full_nav("600519", refresh=True)
    checks_equal(len(pairs), 3, "交易所全歷史 3 筆")
    checks_equal(note, "快取／tencent", "note 標示快取與來源")
    checks_equal(full.call_args.args[0], "600519", "代碼原樣交給 stockfetch（它自己補 SH）")
    check(full.call_args.kwargs.get("refresh") is True, "refresh 有往下傳")

    with patch.object(stockfetch, "full_history", return_value=_history(_frame((1.0,)), from_cache=False)):
        _raises_fetch_error(
            lambda: navsource.full_nav("600519"), "交易所不足 2 筆要丟 FetchError"
        )

    print("[5] full_nav（基金）")
    cached = SimpleNamespace(frame=_frame(), from_cache=True, source="eastmoney")
    with patch.object(navfetch, "cached_nav", return_value=cached):
        with patch.object(navfetch, "fetch_cumulative_nav", side_effect=AssertionError("不該直抓")):
            pairs, note = navsource.full_nav("024973")
    checks_equal(len(pairs), 3, "基金快取 3 筆")
    checks_equal(note, "快取／eastmoney", "基金 note 標示快取與來源")

    def _boom(*args, **kwargs):
        raise RuntimeError("快取壞了")

    direct = _frame()
    direct.attrs[navfetch.SOURCE_USED_KEY] = "js"
    with patch.object(navfetch, "cached_nav", side_effect=_boom):
        with patch.object(navfetch, "fetch_cumulative_nav", return_value=direct):
            pairs, note = navsource.full_nav("024973")
    checks_equal(len(pairs), 3, "快取失敗仍直抓")
    checks_equal(note, "js", "直抓 note 取 attrs 來源")


# --------------------------------------------------------------------------- #
# fetch_range_any
# --------------------------------------------------------------------------- #
def section_fetch_range() -> None:
    print("[6] fetch_range_any（交易所）")
    frame = _frame()
    with patch.object(stockfetch, "get_range", return_value=frame) as get_range:
        got = navsource.fetch_range_any("600519", date(2024, 1, 1), date(2024, 2, 1))
    check(got is frame, "回傳 stockfetch 的 frame")
    checks_equal(got.attrs.get(navfetch.SOURCE_USED_KEY), "tencent", "attrs 標上來原始")
    checks_equal(get_range.call_args.args[0], "600519", "代碼原樣交給 stockfetch（它自己補 SH）")

    with patch.object(stockfetch, "get_range", return_value=pd.DataFrame()):
        _raises_fetch_error(
            lambda: navsource.fetch_range_any("600519", None, None),
            "交易所空表要丟 FetchError",
        )

    print("[7] fetch_range_any（基金）")
    fund_frame = _frame()
    with patch.object(navfetch, "fetch_range", return_value=fund_frame) as fetch_range:
        got = navsource.fetch_range_any(
            "024973", date(2024, 1, 1), date(2024, 2, 1), source="ak"
        )
    check(got is fund_frame, "回傳 fetch 的 frame")
    checks_equal(fetch_range.call_args.args[0], "024973", "基金代碼原樣")
    checks_equal(fetch_range.call_args.kwargs.get("source"), "ak", "source 有往下傳")


# --------------------------------------------------------------------------- #
# 其他
# --------------------------------------------------------------------------- #
def section_misc() -> None:
    print("[8] 錯誤型別與快取路徑")
    check(issubclass(stockfetch.StockError, navfetch.FetchError), "StockError 是 FetchError 子類")

    path = dataio.cached_stock_nav_path("US.AAPL")
    check(path is None or path.name == "AAPL_hfq.csv", "US.AAPL 對應 AAPL_hfq.csv")
    check(dataio.cached_stock_nav_path("US-O") is None, "形狀不合回 None")


def main() -> int:
    section_canonical()
    section_nav_pairs()
    section_full_nav()
    section_fetch_range()
    section_misc()
    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
