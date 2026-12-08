"""指數日線抓取測試（**完全離線**）：`python -X utf8 tests/test_fetch_index.py`

monkeypatch `trendseg.fetch_index._http_bytes`，用假的騰訊端點模擬：

- 「回範圍內最後 N 筆」的截斷行為與往回翻頁（兩頁拼接、無重疊、升冪）；
- `count` 固定 640，且回不滿一頁就停止；
- 同日重複取最後一筆；
- `DailyReturn` 第一列空字串、其餘數值正確；
- 參數錯誤（`data:[]`、`msg:"param error"`）／查無資料 → `FetchError`；
- 四個 index key 與名稱都在。

純 assert（環境沒有 pytest），風格跟 tests/test_dataio_dirs.py 一致。
"""

from __future__ import annotations

import json
import sys
import urllib.parse
from datetime import date, timedelta
from pathlib import Path

# `python tests/test_fetch_index.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import fetch_index  # noqa: E402
from trendseg.fetch import FetchError  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    """記一條檢查；失敗就 assert 中止。"""
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def business_days(start: date, count: int) -> list[date]:
    """從 start 起算 count 個「只跳週末」的日期。"""
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def make_series(start: date, count: int, base: float = 1000.0) -> list[tuple[date, float]]:
    """`[(交易日, 收盤價)]`（每次 +0.5，方便對數值）。"""
    return [(day, base + i * 0.5) for i, day in enumerate(business_days(start, count))]


def parse_param(url: str) -> list[str]:
    """拆出請求的 `param` 六個欄位。"""
    query = urllib.parse.urlparse(url).query
    return urllib.parse.parse_qs(query)["param"][0].split(",")


class FakeTencent:
    """假的騰訊端點：模擬「回範圍內最後 count 筆」與各種錯誤回應。"""

    def __init__(self, series: list[tuple[date, float]]):
        self.series = series
        self.calls: list[str] = []
        self.payload_override: object | None = None

    def __call__(self, url: str, timeout: float = 20.0) -> bytes:
        del timeout
        self.calls.append(url)
        if self.payload_override is not None:
            return json.dumps(self.payload_override).encode("utf-8")

        symbol, _ktype, start_s, end_s, count_s, _adjust = parse_param(url)
        floor = date.fromisoformat(start_s) if start_s else None
        ceiling = date.fromisoformat(end_s) if end_s else date.today()
        items = [
            (day, value)
            for day, value in self.series
            if (floor is None or day >= floor) and day <= ceiling
        ]
        items = items[-int(count_s):]  # 端點回的是「範圍內最後 count 筆」
        rows = [
            [day.isoformat(), "0.0", f"{value:.4f}", "0.0", "0.0", "0"]
            for day, value in items
        ]
        payload = {"code": 0, "msg": "", "data": {symbol: {"day": rows}}}
        return json.dumps(payload).encode("utf-8")


def use(fake: FakeTencent) -> None:
    """把模組的網路接點換成假的（測試絕不真的連網）。"""
    fetch_index._http_bytes = fake


def expect_error(fn, needle: str, label: str) -> None:
    """執行 fn，必須丟 `FetchError` 且訊息含 needle。"""
    try:
        fn()
    except FetchError as exc:
        check(needle in str(exc), f"{label}：訊息應含「{needle}」，實際：{exc}")
    else:
        check(False, f"{label}：應該丟 FetchError，但沒有")


def main() -> int:
    # ---- 1. 登記表：四個核心 index 必在、symbol 是對應的小寫 -------------- #
    # 清單可持續擴充（標注用的指數會陸續加進來），所以這裡只要求核心四個是
    # 子集，並逐一驗每筆的 symbol / 中文名一致性，不釘死總數。
    core = {"SH000001", "SZ399001", "SH000300", "SZ399006"}
    check(
        core <= set(fetch_index.INDEXES),
        f"INDEXES 缺少核心 index：{sorted(core - set(fetch_index.INDEXES))}",
    )
    for key, (symbol, name) in fetch_index.INDEXES.items():
        check(symbol == key.lower(), f"{key} 的騰訊 symbol 應為 {key.lower()}：{symbol}")
        check(bool(name), f"{key} 缺少中文名")
        check(fetch_index.INDEX_NAMES[key] == name, f"INDEX_NAMES[{key}] 不一致")
    check(fetch_index.INDEX_NAMES["SH000001"] == "上證指數", "上證指數名稱不對")
    check(fetch_index.MAX_COUNT == 640, f"MAX_COUNT 應為 640：{fetch_index.MAX_COUNT}")
    print(f"[1] INDEXES: {', '.join(fetch_index.INDEX_NAMES)}")

    # ---- 2. 往回翻頁：800 筆 > 640 → 兩頁拼接、無重疊、升冪 -------------- #
    series = make_series(date(2010, 1, 4), 800)
    fake = FakeTencent(series)
    use(fake)
    frame = fetch_index.fetch_index_daily("SH000001", "2010-01-01", "2015-12-31")
    check(list(frame.columns) == list(fetch_index.COLUMNS),
          f"欄位/欄序不對：{list(frame.columns)}")
    check(len(frame) == 800, f"兩頁應拼回 800 筆，實際 {len(frame)}")
    check(len(fake.calls) == 2, f"800 筆應分 2 次請求，實際 {len(fake.calls)}")
    dates = list(frame["Date"])
    check(len(set(dates)) == len(dates), "拼接後不該有重複日期（頁與頁不可重疊）")
    check(dates == sorted(dates), "日期必須升冪")
    check(dates[0] == series[0][0].isoformat(), f"首日不對：{dates[0]}")
    check(dates[-1] == series[-1][0].isoformat(), f"末日不對：{dates[-1]}")
    check(
        list(frame["NAV"]) == [value for _day, value in series],
        "NAV 應等於來源收盤價（升冪對齊）",
    )

    # 第一次請求：count=640、日期範圍就是使用者給的；第二次從第一頁最早日往回推
    first_param = parse_param(fake.calls[0])
    check(first_param[0] == "sh000001" and first_param[1] == "day", f"param 前兩欄不對：{first_param}")
    check(first_param[2] == "2010-01-01", f"第一頁 floor 不對：{first_param[2]}")
    check(first_param[3] == "2015-12-31", f"第一頁 ceiling 不對：{first_param[3]}")
    check(first_param[4] == "640", f"count 必須是 640：{first_param[4]}")
    check(first_param[5] == "qfq", f"adjust 應為 qfq：{first_param[5]}")
    earliest_first_page = series[-640][0]
    second_param = parse_param(fake.calls[1])
    check(
        second_param[3] == (earliest_first_page - timedelta(days=1)).isoformat(),
        f"第二頁 ceiling 應為第一頁最早日 -1 天：{second_param[3]} "
        f"（第一頁最早 {earliest_first_page}）",
    )
    print(f"[2] paging: {len(fake.calls)} 頁 / {len(frame)} 筆 / {dates[0]}..{dates[-1]}")

    # ---- 3. 一頁抓得完就不會多打一次（回不滿 640 即停） ------------------- #
    fake_small = FakeTencent(series)
    use(fake_small)
    frame = fetch_index.fetch_index_daily("SZ399001", "2010-01-01", "2010-12-31")
    check(len(fake_small.calls) == 1, f"不足 640 筆應只打 1 次，實際 {len(fake_small.calls)}")
    check(0 < len(frame) < 640, f"2010 年應該不足 640 筆，實際 {len(frame)}")
    print(f"[3] single page: {len(frame)} 筆 / {len(fake_small.calls)} 次請求")

    # ---- 4. 同日重複取最後一筆 ------------------------------------------- #
    days = business_days(date(2010, 1, 4), 4)
    dup_series = [
        (days[0], 10.0),
        (days[0], 999.0),  # 同日第二筆（端點補值）→ 要留這個
        (days[1], 11.0),
        (days[2], 12.0),
        (days[3], 13.0),
    ]
    use(FakeTencent(dup_series))
    frame = fetch_index.fetch_index_daily("SH000300", "2010-01-01", "2010-12-31")
    check(len(frame) == 4, f"同日去重後應 4 筆，實際 {len(frame)}")
    check(float(frame["NAV"].iloc[0]) == 999.0, f"同日應取最後一筆，實際 {frame['NAV'].iloc[0]}")
    print(f"[4] dedupe: {len(frame)} 筆 / 首筆 NAV={frame['NAV'].iloc[0]}")

    # ---- 5. DailyReturn：首列空字串、其餘 pct_change*100 round 4 --------- #
    ret_days = business_days(date(2010, 1, 4), 5)
    ret_series = list(zip(ret_days, [10.0, 11.0, 12.0, 13.0, 14.0]))
    use(FakeTencent(ret_series))
    frame = fetch_index.fetch_index_daily("SZ399006", "2010-01-01", "2010-12-31")
    returns = list(frame["DailyReturn"])
    check(returns[0] == "", f"第一列 DailyReturn 必須是空字串，實際 {returns[0]!r}")
    expected = [10.0, 9.0909, 8.3333, 7.6923]
    actual = [float(value) for value in returns[1:]]
    check(len(actual) == len(expected), f"DailyReturn 筆數不對：{len(actual)}")
    for got, want in zip(actual, expected):
        check(abs(got - want) < 1e-9, f"DailyReturn 應為 {want}，實際 {got}")
    print(f"[5] returns: {returns[:3]} ...")

    # ---- 6. 參數錯誤 / 查無資料 → FetchError ----------------------------- #
    bad = FakeTencent(series)
    bad.payload_override = {"code": 0, "msg": "param error", "data": []}
    use(bad)
    expect_error(
        lambda: fetch_index.fetch_index_daily("SH000001", "2010-01-01", "2010-12-31"),
        "data 不是物件",
        "data:[] 參數錯誤",
    )

    empty = FakeTencent(series)
    empty.payload_override = {"code": 0, "msg": "", "data": {"sh000001": {"day": []}}}
    use(empty)
    expect_error(
        lambda: fetch_index.fetch_index_daily("SH000001", "2010-01-01", "2010-12-31"),
        "查無日線資料",
        "空日線",
    )

    nonzero = FakeTencent(series)
    nonzero.payload_override = {"code": -1, "msg": "boom", "data": []}
    use(nonzero)
    expect_error(
        lambda: fetch_index.fetch_index_daily("SH000001", "2010-01-01", "2010-12-31"),
        "boom",
        "code != 0",
    )
    print("[6] errors: 參數錯誤 / 空日線 / code!=0 皆丟 FetchError")

    # ---- 7. 代碼與參數驗證 ----------------------------------------------- #
    use(FakeTencent(make_series(date(2010, 1, 4), 5)))
    expect_error(lambda: fetch_index.normalize_key(""), "不可為空", "空代碼")
    expect_error(lambda: fetch_index.normalize_key("SH000002"), "不支援的指數", "未知代碼")
    expect_error(
        lambda: fetch_index.fetch_index_daily("SH000001", "2012-01-01", "2011-01-01"),
        "晚於結束日期",
        "start > end",
    )
    expect_error(
        lambda: fetch_index.fetch_index_daily("SH000001", "2010/01/01", "2010-12-31"),
        "格式錯誤",
        "日期格式錯",
    )
    # 小寫代碼也能直接抓（回傳前正規化成大寫 key）
    frame = fetch_index.fetch_index_daily("sh000001", "2010-01-01", "2010-12-31")
    check(len(frame) == 5, f"小寫代碼應可用，實際 {len(frame)} 筆")
    print(f"[7] validation: 小寫 sh000001 → {len(frame)} 筆")

    print(f"ALL PASS {CHECKS}/{CHECKS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
