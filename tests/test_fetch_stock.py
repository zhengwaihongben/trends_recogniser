"""個股日線抓取測試（**完全離線**）：`python -X utf8 tests/test_fetch_stock.py`

monkeypatch `trendseg.fetch_index._http_bytes`，用假的騰訊端點模擬個股回應。
覆蓋：

1. `normalize_stock_key()`：8 種合法寫法 + 2 種非法寫法；
2. hfq 解析：`hfqday` 優先於 `day`；
3. 負價防護：任何收盤 <= 0 → `FetchError`（訊息點出 hfq / 負價）；
4. 翻頁：第 1 頁回滿 640 筆 → 再打第 2 頁，最終升冪、無重複；
5. 港股前綴映射：`00700` → `hk00700`；
6. 資料不足 2 筆 → `FetchError`（訊息附實際區間）；
7. `DailyReturn` 第一列空字串、其餘是百分點；
8. `scripts/fetch_stock.py --dry-run` 不抓、不寫檔（tmp 目錄）。

純 assert（環境沒有 pytest），風格跟 tests/test_fetch_index.py 一致。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import urllib.parse
import uuid
from datetime import date, timedelta
from pathlib import Path

# `python tests/test_fetch_stock.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import fetch_index  # noqa: E402
from trendseg.fetch import FetchError  # noqa: E402

CHECKS = 0
# 假的復權方式 → 回應欄位名（與騰訊一致：hfq 給 hfqday、qfq 給 qfqday）
ADJUST_KEY = {"hfq": "hfqday", "qfq": "qfqday"}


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


def make_series(start: date, count: int, base: float = 748.972) -> list[tuple[date, float]]:
    """`[(交易日, 收盤價)]`：hfq 風格的正價（每次 +0.5）。"""
    return [(day, base + i * 0.5) for i, day in enumerate(business_days(start, count))]


def rows_of(series: list[tuple[date, float]]) -> list[list[str]]:
    """`[(日期, 收盤)]` → 騰訊的 `[date, open, close, high, low, volume]`。"""
    return [
        [day.isoformat(), "0.0", f"{value:.4f}", "0.0", "0.0", "0"]
        for day, value in series
    ]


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

        symbol, _ktype, start_s, end_s, count_s, adjust = parse_param(url)
        floor = date.fromisoformat(start_s) if start_s else None
        ceiling = date.fromisoformat(end_s) if end_s else date.today()
        items = [
            (day, value)
            for day, value in self.series
            if (floor is None or day >= floor) and day <= ceiling
        ]
        items = items[-int(count_s):]  # 端點回的是「範圍內最後 count 筆」
        payload = {
            "code": 0,
            "msg": "",
            "data": {symbol: {ADJUST_KEY.get(adjust, "day"): rows_of(items)}},
        }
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


def load_script():
    """載入 `scripts/fetch_stock.py`（scripts 不是 package，用 spec 載入）。"""
    path = REPO_ROOT / "scripts" / "fetch_stock.py"
    spec = importlib.util.spec_from_file_location("fetch_stock_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    # ---- 1. normalize_stock_key：8 種合法 + 2 種非法 --------------------- #
    cases = {
        "600519": "SH600519",
        "sh600519": "SH600519",
        "SH600519": "SH600519",
        "000001": "SZ000001",
        "sz000001": "SZ000001",
        "00700": "HK00700",
        "hk00700": "HK00700",
        "HK00700": "HK00700",
    }
    for raw, want in cases.items():
        got = fetch_index.normalize_stock_key(raw)
        check(got == want, f"normalize_stock_key({raw!r}) 應為 {want}，實際 {got}")
    expect_error(lambda: fetch_index.normalize_stock_key("sh60051"), "格式", "非法：位數不對")
    expect_error(lambda: fetch_index.normalize_stock_key("600519000"), "格式", "非法：7 位數字")
    check(
        fetch_index.stock_symbol("SH600519") == "sh600519",
        "stock_symbol(SH600519) 應為 sh600519",
    )
    check(
        fetch_index.stock_symbol("HK00700") == "hk00700",
        "stock_symbol(HK00700) 應為 hk00700",
    )
    print(f"[1] normalize_stock_key: {len(cases)} 種合法 + 2 種非法皆正確")

    # ---- 2. hfqday 優先於 day -------------------------------------------- #
    days = business_days(date(2010, 1, 4), 3)
    hfq_rows = rows_of([(days[0], 748.972), (days[1], 750.0), (days[2], 751.0)])
    raw_rows = rows_of([(days[0], 100.0), (days[1], 101.0), (days[2], 102.0)])
    fake = FakeTencent([])
    fake.payload_override = {
        "code": 0,
        "msg": "",
        "data": {"sh600519": {"hfqday": hfq_rows, "day": raw_rows}},
    }
    use(fake)
    frame = fetch_index.fetch_stock_daily("600519", start="2010-01-01", end="2010-12-31")
    check(list(frame.columns) == list(fetch_index.COLUMNS),
          f"欄位/欄序不對：{list(frame.columns)}")
    check(
        list(frame["NAV"]) == [748.972, 750.0, 751.0],
        f"hfq 應優先於 day，實際 NAV={list(frame['NAV'])}",
    )
    param = parse_param(fake.calls[0])
    check(param[0] == "sh600519", f"symbol 應為 sh600519：{param[0]}")
    check(param[5] == "hfq", f"預設 adjust 應為 hfq：{param[5]}")
    check(param[4] == "640", f"count 應為 640：{param[4]}")
    print(f"[2] hfqday 優先：{list(frame['NAV'])}，param={param[0]}/{param[5]}")

    # ---- 3. 負價防護：hfq 回負值 → FetchError（訊息點出 hfq / 負價） ------ #
    neg_days = business_days(date(2010, 1, 4), 3)
    neg_fake = FakeTencent([])
    neg_fake.payload_override = {
        "code": 0,
        "msg": "",
        "data": {
            "sh600519": {
                "hfqday": rows_of(
                    [(neg_days[0], -187.347), (neg_days[1], 750.0), (neg_days[2], 751.0)]
                )
            }
        },
    }
    use(neg_fake)
    try:
        fetch_index.fetch_stock_daily("600519", start="2010-01-01", end="2010-12-31")
    except FetchError as exc:
        message = str(exc)
        check("hfq" in message, f"負價訊息應建議 hfq，實際：{message}")
        check("負" in message, f"負價訊息應點出負價，實際：{message}")
    else:
        check(False, "負價：應該丟 FetchError，但沒有")
    print("[3] 負價防護：FetchError（訊息含 hfq / 負價）")

    # ---- 4. 翻頁：700 筆 → 2 頁，升冪、無重複 ---------------------------- #
    series = make_series(date(2010, 1, 4), 700)
    paged = FakeTencent(series)
    use(paged)
    frame = fetch_index.fetch_stock_daily("sh600519", start="2010-01-01", end="2015-12-31")
    check(len(frame) == 700, f"兩頁應拼回 700 筆，實際 {len(frame)}")
    check(len(paged.calls) == 2, f"700 筆應分 2 次請求，實際 {len(paged.calls)}")
    dates = list(frame["Date"])
    check(len(set(dates)) == len(dates), "拼接後不該有重複日期")
    check(dates == sorted(dates), "日期必須升冪")
    check(list(frame["NAV"]) == [value for _day, value in series],
          "NAV 應等於來源收盤價（升冪對齊）")
    earliest_first_page = series[-640][0]
    second_param = parse_param(paged.calls[1])
    check(
        second_param[3] == (earliest_first_page - timedelta(days=1)).isoformat(),
        f"第二頁 ceiling 應為第一頁最早日 -1 天：{second_param[3]}",
    )
    print(f"[4] paging: {len(paged.calls)} 頁 / {len(frame)} 筆 / {dates[0]}..{dates[-1]}")

    # ---- 5. 港股前綴映射：00700 → hk00700 -------------------------------- #
    hk_series = make_series(date(2020, 1, 2), 20, base=300.0)
    hk_fake = FakeTencent(hk_series)
    use(hk_fake)
    frame = fetch_index.fetch_stock_daily("00700", start="2020-01-01", end="2020-12-31")
    hk_param = parse_param(hk_fake.calls[0])
    check(hk_param[0] == "hk00700", f"港股 symbol 應為 hk00700：{hk_param[0]}")
    check(len(frame) == 20, f"港股應取回 20 筆，實際 {len(frame)}")
    print(f"[5] 港股：00700 → {hk_param[0]}（{len(frame)} 筆）")

    # ---- 6. 資料不足 2 筆 → FetchError（訊息附實際區間） ------------------ #
    single = make_series(date(2020, 1, 2), 1)
    use(FakeTencent(single))
    try:
        fetch_index.fetch_stock_daily("000001", start="2020-01-01", end="2020-12-31")
    except FetchError as exc:
        message = str(exc)
        check("不足 2 筆" in message, f"訊息應說不足 2 筆，實際：{message}")
        check("2020-01-02" in message, f"訊息應附實際區間，實際：{message}")
    else:
        check(False, "資料不足：應該丟 FetchError，但沒有")
    print("[6] 資料不足 2 筆：FetchError（附實際區間）")

    # ---- 7. DailyReturn：首列空字串、其餘百分點 --------------------------- #
    ret_days = business_days(date(2010, 1, 4), 5)
    ret_series = list(zip(ret_days, [10.0, 11.0, 12.0, 13.0, 14.0]))
    use(FakeTencent(ret_series))
    frame = fetch_index.fetch_stock_daily("SH600519", start="2010-01-01", end="2010-12-31")
    returns = list(frame["DailyReturn"])
    check(returns[0] == "", f"第一列 DailyReturn 必須是空字串，實際 {returns[0]!r}")
    expected = [10.0, 9.0909, 8.3333, 7.6923]
    actual = [float(value) for value in returns[1:]]
    check(len(actual) == len(expected), f"DailyReturn 筆數不對：{len(actual)}")
    for got, want in zip(actual, expected):
        check(abs(got - want) < 1e-9, f"DailyReturn 應為 {want}，實際 {got}")
    print(f"[7] returns: {returns[:3]} ...")

    # ---- 8. scripts/fetch_stock.py --dry-run：不抓、不寫檔 ---------------- #
    script = load_script()
    # 用專案自己的 data/.tmp（不是 data/non_labelled），避免在資料目錄留測試檔。
    tmp_dir = REPO_ROOT / "data" / ".tmp" / f"fetch_stock_test_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        script._raw_dir = lambda cfg: tmp_dir  # 只改輸出目錄，不動 data/non_labelled
        use(FakeTencent([]))
        original_http = fetch_index._http_bytes

        def forbidden(url: str, timeout: float = 20.0) -> bytes:  # pragma: no cover
            del url, timeout
            raise AssertionError("dry-run 不該發任何網路請求")

        fetch_index._http_bytes = forbidden
        try:
            code = script.main(
                ["600519", "00700", "--dry-run", "--start", "2010-01-01", "--end", "2010-12-31"]
            )
        finally:
            fetch_index._http_bytes = original_http
        check(code == 0, f"--dry-run 應 exit 0，實際 {code}")
        written = list(tmp_dir.glob("*.csv"))
        check(not written, f"--dry-run 不該寫檔，實際寫了 {written}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("[8] --dry-run：exit 0、0 個檔案、0 次請求")

    print(f"ALL PASS {CHECKS}/{CHECKS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
