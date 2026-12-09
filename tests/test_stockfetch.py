"""個股抓取模組測試（**完全離線**）：`python -X utf8 tests/test_stockfetch.py`

monkeypatch `trendseg.fetch_index._http_bytes`，用假的騰訊端點（fqkline + qt 行情）
模擬所有回應；測試只寫自己建的 `data/.tmp/<uuid>` 目錄，結束一律刪掉。

覆蓋：
1. stock_name 解析（GBK 中文名）與三種失敗 → 空字串；
2. full_history 首次寫 csv+meta、第二次 from_cache=True 且不連網；
3. refresh=True 重抓；
4. meta.last 過期 → 重抓並更新 meta；
5. get_range 交集正確、少於 2 筆丟錯（訊息含可用區間）；
6. plan_windows 不重疊、每窗 20–30 個月、首尾對齊全歷史；
7. append_records 追加 + 同鍵覆寫（不重複列）+ 回傳筆數；
8. read_records 欄位 / 順序 / 含逗號名稱的 CSV 引號；
9. fetch_and_record：已存在 + force=False 不重抓、force=True 覆寫並更新記錄；
10. 美股分流：`AAPL` → `US.AAPL`（fake `fetch_us`），快取 `US.AAPL_hfq.csv`、
    檔名 `AAPL_*.csv`、記錄 `source=yahoo`，get_range / plan_windows 一致；
11. CLI --list-record（空 / 有記錄）與 --dry-run 不寫檔、不連網（三市場）。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import sys
import urllib.parse
import uuid
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
import pandas as pd  # noqa: E402
from trendseg import fetch_index, fetch_us, stockfetch  # noqa: E402
from trendseg.fetch import FetchError  # noqa: E402

CHECKS = 0
ADJUST_KEY = {"hfq": "hfqday", "qfq": "qfqday"}


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def recent_business_days(count: int) -> list[date]:
    """從今天往回取 count 個「只跳週末」的日期（升冪）。"""
    days: list[date] = []
    day = date.today()
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= timedelta(days=1)
    return list(reversed(days))


def make_series(days: list[date], base: float = 748.972):
    return [(day, base + i * 0.5) for i, day in enumerate(days)]


def rows_of(series):
    return [
        [day.isoformat(), "0.0", f"{value:.4f}", "0.0", "0.0", "0"]
        for day, value in series
    ]


def parse_param(url: str) -> list[str]:
    query = urllib.parse.urlparse(url).query
    return urllib.parse.parse_qs(query)["param"][0].split(",")


class FakeTencent:
    """假的騰訊：fqkline（回範圍內最後 count 筆）+ qt 行情（中文名）。"""

    def __init__(self, series):
        self.series = series
        self.calls: list[str] = []
        self.quote = None
        self.quote_response = None

    def __call__(self, url: str, timeout: float = 20.0) -> bytes:
        del timeout
        self.calls.append(url)
        if "qt.gtimg.cn" in url:
            if self.quote_response is not None:
                return self.quote_response
            if self.quote is not None:
                return self.quote
            return b'v_sh600519="1~x~600519~1";'
        symbol, _ktype, start_s, end_s, count_s, adjust = parse_param(url)
        floor = date.fromisoformat(start_s) if start_s else None
        ceiling = date.fromisoformat(end_s) if end_s else date.today()
        items = [
            (day, value)
            for day, value in self.series
            if (floor is None or day >= floor) and day <= ceiling
        ]
        items = items[-int(count_s):]
        payload = {
            "code": 0,
            "msg": "",
            "data": {symbol: {ADJUST_KEY.get(adjust, "day"): rows_of(items)}},
        }
        return json.dumps(payload).encode("utf-8")


def use(fake: FakeTencent) -> None:
    fetch_index._http_bytes = fake


class FakeYahoo:
    """假的 Yahoo chart 端點：只有 `AAPL` 有資料，其餘代碼回空 `chart.result`。

    `timestamp` 是 UTC 秒、`quote[0].close` 與 `adjclose[0].adjclose` 各一條序列
    —— 形狀與真實回應一致，`fetch_us.fetch_us_daily()` 就會照真格式解析。
    """

    def __init__(self, series, name: str = "Apple Inc."):
        self.series = series
        self.name = name
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float = 20.0) -> bytes:
        del timeout
        self.calls.append(url)
        symbol = url.split("?", 1)[0].rsplit("/", 1)[-1]
        rows = self.series if symbol == "AAPL" else []
        result = []
        if rows:
            result.append({
                "meta": {"currency": "USD", "symbol": symbol, "longName": self.name},
                "timestamp": [ts_of(day) for day, _value in rows],
                "indicators": {
                    "quote": [{"close": [value for _day, value in rows]}],
                    "adjclose": [{"adjclose": [value for _day, value in rows]}],
                },
            })
        payload = {"chart": {"result": result, "error": None}}
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def ts_of(day: date) -> int:
    """日期 → Yahoo 的 UTC 秒（當天 13:30 UTC，換算回 UTC 日期仍是同一天）。"""
    return int(datetime(day.year, day.month, day.day, 13, 30, tzinfo=timezone.utc).timestamp())


def load_script():
    path = REPO_ROOT / "scripts" / "fetch_stock.py"
    spec = importlib.util.spec_from_file_location("fetch_stock_script_sf", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def month_span(start: date, end: date) -> int:
    return (end.year * 12 + end.month) - (start.year * 12 + start.month) + 1


def main() -> int:
    root_tmp = REPO_ROOT / "data" / ".tmp" / f"stockfetch_test_{uuid.uuid4().hex[:8]}"
    root_tmp.mkdir(parents=True, exist_ok=True)
    cache = root_tmp / "cache"

    original_http = fetch_index._http_bytes
    original_cache_dir = stockfetch.STOCK_CACHE_DIR
    original_record_path = stockfetch.RECORD_PATH
    original_stock_name = stockfetch.stock_name
    try:
        series = make_series(recent_business_days(40))
        days = [day for day, _value in series]

        # ---- 1. stock_name：GBK 中文名 + 三種失敗回空字串 ------------------ #
        fake = FakeTencent([])
        fake.quote = 'v_sh600519="1~贵州茅台~600519~748.97~1.2~";'.encode("gbk")
        use(fake)
        check(stockfetch.stock_name("600519") == "贵州茅台",
              f"應取第 2 欄：{stockfetch.stock_name('600519')!r}")
        check(stockfetch.stock_name("sh600519") == "贵州茅台", "小寫代碼也要能查")

        def boom(url: str, timeout: float = 20.0) -> bytes:
            del url, timeout
            raise OSError("no network")

        fetch_index._http_bytes = boom
        check(stockfetch.stock_name("600519") == "", "連線失敗應回空字串")
        fetch_index._http_bytes = lambda url, timeout=20.0: b"garbage"
        check(stockfetch.stock_name("600519") == "", "格式不符應回空字串")
        # `not-a-code` 是字母開頭 → 會被判成美股代碼（`US.NOT-A-CODE`），走
        # `fetch_us`；所以這裡必須把美股那條接點也換掉，否則會真的連網。
        us_was = fetch_us._http_bytes
        fetch_us._http_bytes = boom
        try:
            check(stockfetch.stock_name("not-a-code") == "", "代碼不合法應回空字串")
            check(stockfetch.stock_name("us.NOT-A-CODE") == "",
                  "美股查無資料應回空字串")
        finally:
            fetch_us._http_bytes = us_was
        print("[1] stock_name：解析 + 3 種失敗回空字串")

        # ---- 2. full_history：首次寫 csv+meta，第二次讀快取不連網 ---------- #
        fake = FakeTencent(series)
        use(fake)
        result = stockfetch.full_history("600519", cache_dir=cache)
        csv_path = cache / "SH600519_hfq.csv"
        meta_path = cache / "SH600519_hfq_meta.json"
        check(result.from_cache is False, "首次應 from_cache=False")
        check(csv_path.exists() and meta_path.exists(), "首次應寫出 csv + meta")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check(meta["code"] == "SH600519" and meta["adjust"] == "hfq",
              f"meta 代碼/復權不對：{meta}")
        check(int(meta["rows"]) == len(series) and meta["last"] == days[-1].isoformat(),
              f"meta rows/last 不對：{meta}")
        calls = len(fake.calls)
        again = stockfetch.full_history("600519", cache_dir=cache)
        check(again.from_cache is True, "第二次應 from_cache=True")
        check(len(fake.calls) == calls, "第二次不該再呼叫 _http_bytes")
        check(len(again.frame) == len(series) and again.adjust == "hfq",
              "快取回傳的 frame/復權不對")
        print(f"[2] full_history：{len(series)} 筆；第二次 from_cache=True（0 次請求）")

        # ---- 3. refresh=True 重抓 ----------------------------------------- #
        calls = len(fake.calls)
        refreshed = stockfetch.full_history("600519", refresh=True, cache_dir=cache)
        check(refreshed.from_cache is False and len(fake.calls) > calls,
              "refresh=True 應重抓")
        print("[3] refresh=True：重抓")

        # ---- 4. 快取過期（meta.last 太舊）→ 重抓 --------------------------- #
        stale_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stale_meta["last"] = (date.today() - timedelta(days=30)).isoformat()
        meta_path.write_text(json.dumps(stale_meta), encoding="utf-8")
        calls = len(fake.calls)
        stale = stockfetch.full_history("600519", cache_dir=cache)
        check(stale.from_cache is False and len(fake.calls) > calls,
              "meta.last 太舊應重抓")
        new_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check(new_meta["last"] == days[-1].isoformat(), "重抓後 meta.last 應更新")
        print("[4] 快取過期：重抓並更新 meta")

        # ---- 5. get_range：交集 + 不足 2 筆 -------------------------------- #
        stockfetch.STOCK_CACHE_DIR = cache
        whole = stockfetch.full_history("600519")
        check(whole.from_cache is True, "get_range 前置：應讀快取")
        date_text = list(whole.frame["Date"])
        lo, hi = date_text[10], date_text[24]
        calls = len(fake.calls)
        window = stockfetch.get_range("600519", lo, hi)
        check(list(window["Date"]) == date_text[10:25],
              f"交集筆數/內容不對：{len(window)}")
        check(window.attrs["available_window"] == (whole.first, whole.last),
              "attrs 應帶實際可用區間")
        check(len(fake.calls) == calls, "get_range 命中快取時不該連網")
        try:
            stockfetch.get_range("600519", "1990-01-01", "1990-12-31")
        except FetchError as exc:
            message = str(exc)
            check("不足 2 筆" in message, f"訊息應說不足 2 筆：{message}")
            check("可用區間" in message, f"訊息應附可用區間：{message}")
        else:
            check(False, "不足 2 筆應丟 FetchError")
        print(f"[5] get_range：{lo}..{hi} 共 {len(window)} 筆；空交集丟錯")

        # ---- 6. plan_windows：不重疊、20–30 個月 --------------------------- #
        long_series = make_series(recent_business_days(2500))
        long_days = [day for day, _value in long_series]
        use(FakeTencent(long_series))
        windows = stockfetch.plan_windows("000001", adjust="hfq")
        check(len(windows) >= 2, f"2500 個交易日應切出多窗，實際 {windows}")
        check(windows[0][0] == long_days[0], "首窗應起於全歷史首日")
        check(windows[-1][1] == long_days[-1], "末窗應止於全歷史末日")
        for index, (win_start, win_end) in enumerate(windows):
            months = month_span(win_start, win_end)
            check(win_start <= win_end, f"窗口 {index} 起迄顛倒")
            check(20 <= months <= 30, f"窗口 {index} 月數 {months} 不在 20–30")
            if index:
                check(windows[index - 1][1] < win_start,
                      f"窗口 {index} 與前一窗重疊")
        short = stockfetch.plan_windows("600519")
        check(short == [(whole.first, whole.last)],
              f"短歷史應回單一窗口：{short}")
        print(f"[6] plan_windows：{len(windows)} 窗，皆 20–30 個月且不重疊")

        # ---- 7. append_records：追加 + 同鍵覆寫 ---------------------------- #
        rec_path = root_tmp / "records.csv"
        base = stockfetch.StockRecord(
            code="SH600519", name="貴州茅台", adjust="hfq",
            start=date(2020, 1, 2), end=date(2020, 12, 31), rows=240,
            first_date=date(2020, 1, 2), last_date=date(2020, 12, 31),
            source="tencent", file="a.csv", fetched_at="2020-12-31T00:00:00+00:00",
        )
        check(stockfetch.append_records([base], path=rec_path) == 1,
              "首次 append 應回 1")
        updated = replace(base, rows=241, fetched_at="2021-01-01T00:00:00+00:00")
        other = stockfetch.StockRecord(
            code="HK00700", name="騰訊控股", adjust="hfq",
            start=date(2021, 1, 4), end=date(2021, 12, 31), rows=200,
            first_date=date(2021, 1, 4), last_date=date(2021, 12, 31),
        )
        check(stockfetch.append_records([updated, other], path=rec_path) == 2,
              "第二次 append 應回 2")
        stored = stockfetch.read_records(path=rec_path)
        check(len(stored) == 2, f"同鍵覆寫後應 2 列，實際 {len(stored)}")
        check(stored[0].code == "SH600519" and stored[0].rows == 241,
              "同鍵應覆寫該列且保留原位置")
        check(stored[1].code == "HK00700", "新鍵應接在後面")
        with open(rec_path, encoding="utf-8-sig") as handle:
            header = handle.readline().strip()
        check(header == ",".join(stockfetch.RECORD_COLUMNS),
              f"欄序不對：{header}")
        print("[7] append_records：追加 2 列、同鍵覆寫不重複")

        # ---- 8. read_records：欄位 / 順序 / 引號 --------------------------- #
        check(stockfetch.read_records(path=root_tmp / "nope.csv") == [],
              "缺檔應回空 list")
        tricky_path = root_tmp / "tricky.csv"
        tricky = replace(base, name="貴州,茅台", file="C:/x/y.csv")
        stockfetch.append_records([tricky], path=tricky_path)
        got = stockfetch.read_records(path=tricky_path)
        check(len(got) == 1, "應讀回 1 列")
        check(got[0].name == "貴州,茅台", f"名稱引號解析錯：{got[0].name!r}")
        check(got[0].start == date(2020, 1, 2) and got[0].file == "C:/x/y.csv",
              "日期 / 路徑欄位讀回不對")
        print("[8] read_records：欄位、順序、CSV 引號皆正確")

        # ---- 9. fetch_and_record：跳過 / 覆寫 ------------------------------ #
        stockfetch.STOCK_CACHE_DIR = root_tmp / "cache2"
        stockfetch.RECORD_PATH = root_tmp / "rec2.csv"
        stockfetch.stock_name = lambda code: "測試股"
        out = root_tmp / "out"
        fake = FakeTencent(series)
        use(fake)
        first = stockfetch.fetch_and_record(["600519"], adjust="hfq", out_dir=out)
        check(len(first) == 1 and Path(first[0].file).exists(), "應寫出 1 個檔")
        target = Path(first[0].file)
        check(target.parent == out and target.name.startswith("600519_"),
              f"檔名/目錄不對：{target}")
        check(first[0].rows == len(series), f"rows 應為 {len(series)}")
        recs = stockfetch.read_records()
        check(len(recs) == 1 and recs[0].code == "SH600519"
              and recs[0].name == "測試股", f"記錄內容不對：{recs}")

        calls = len(fake.calls)
        skipped = stockfetch.fetch_and_record(["600519"], out_dir=out)
        check(Path(skipped[0].file) == target, "已存在應回同一個檔")
        check(len(fake.calls) == calls, "已存在 + force=False 不該重抓")
        check(skipped[0].rows == len(series), "rows 應用實際檔案列數")

        header_line = target.read_text(encoding="utf-8-sig").splitlines()[0]
        target.write_text(header_line + "\n", encoding="utf-8")
        calls = len(fake.calls)
        forced = stockfetch.fetch_and_record(["600519"], out_dir=out, force=True)
        check(Path(forced[0].file) == target, "force 應覆寫同一個檔")
        check(len(fake.calls) == calls, "force 但快取新鮮時不該重抓日線")
        check(forced[0].rows == len(series) and len(pd.read_csv(target)) == len(series),
              "force 應還原完整內容並更新 rows")
        recs = stockfetch.read_records()
        check(len(recs) == 1 and recs[0].rows == len(series),
              "force 後記錄應同鍵覆寫、不重複列")
        print(f"[9] fetch_and_record：跳過 0 次請求；force 覆寫 {len(series)} 筆")

        # ---- 10. 美股分流：AAPL → US.AAPL、快取 / 檔名 / 記錄 ------------- #
        stockfetch.STOCK_CACHE_DIR = root_tmp / "us_cache"
        stockfetch.RECORD_PATH = root_tmp / "us_records.csv"
        original_us_http = fetch_us._http_bytes
        us_fake = FakeYahoo(series)
        fetch_us._http_bytes = us_fake
        try:
            check(stockfetch.normalize_code("AAPL") == "US.AAPL",
                  f"美股應正規化成 US.AAPL：{stockfetch.normalize_code('AAPL')}")
            check(stockfetch.normalize_code("usAAPL") == "US.AAPL", "usAAPL 也要吃")
            check(stockfetch.normalize_code("us.msft") == "US.MSFT", "us.msft 也要吃")
            check(stockfetch.normalize_code("600519") == "SH600519", "A 股不受影響")
            check(stockfetch.file_code("US.AAPL") == "AAPL", "檔名代碼應去掉 US. 前綴")
            check(stockfetch.file_code("SH600519") == "600519", "A 股檔名代碼不變")
            check(stockfetch.source_for("US.AAPL") == "yahoo", "美股來源應為 yahoo")
            check(stockfetch.source_for("SH600519") == "tencent", "A 股來源應為 tencent")
            check(stockfetch.market_of("us.aapl") == "us", "market_of 美股")
            check(stockfetch.market_of("HK00700") == "cn", "market_of 港股")

            out_us = root_tmp / "us_out"
            rec = stockfetch.fetch_and_record(["AAPL"], out_dir=out_us)
            check(len(rec) == 1 and rec[0].code == "US.AAPL",
                  f"記錄代碼應為 US.AAPL：{rec}")
            check(rec[0].source == "yahoo", f"source 應為 yahoo：{rec[0].source}")
            check(rec[0].adjust == "hfq", f"預設應為 hfq：{rec[0].adjust}")
            check(rec[0].name == "測試股", f"名稱應走 stock_name：{rec[0].name!r}")
            target_us = Path(rec[0].file)
            expected_name = f"AAPL_{days[0]:%Y%m%d}_{days[-1]:%Y%m%d}.csv"
            check(target_us.parent == out_us and target_us.name == expected_name,
                  f"美股檔名應為 {expected_name}：{target_us}")
            check(all("/v8/finance/chart/AAPL" in url for url in us_fake.calls),
                  f"應只打 chart/AAPL：{us_fake.calls}")

            frame_us = pd.read_csv(target_us, encoding="utf-8-sig")
            check(list(frame_us.columns) == ["Date", "NAV", "DailyReturn"],
                  f"美股檔欄位不對：{list(frame_us.columns)}")
            check(len(frame_us) == len(series), f"美股檔列數應為 {len(series)}")
            check(bool((frame_us["NAV"] > 0).all()), "美股 NAV 應恆正")
            check(frame_us["Date"].is_monotonic_increasing, "美股日期應升冪")

            cache_us = stockfetch.STOCK_CACHE_DIR / "US.AAPL_hfq.csv"
            check(cache_us.exists(), f"美股快取應為 US.AAPL_hfq.csv：{cache_us}")
            meta_us = stockfetch.STOCK_CACHE_DIR / "US.AAPL_hfq_meta.json"
            check(meta_us.exists(), "美股也要寫 meta")
            us_meta = json.loads(meta_us.read_text(encoding="utf-8"))
            check(us_meta["code"] == "US.AAPL" and us_meta["source"] == "yahoo",
                  f"美股 meta 不對：{us_meta}")

            stored_us = stockfetch.read_records()
            check(len(stored_us) == 1 and stored_us[0].code == "US.AAPL",
                  f"美股記錄應 1 列：{stored_us}")
            check(stored_us[0].source == "yahoo", "美股記錄 source 應為 yahoo")

            window_us = stockfetch.get_range("US.AAPL", days[0], days[-1])
            check(len(window_us) == len(series), f"get_range 美股應 {len(series)} 筆")
            windows_us = stockfetch.plan_windows("us.AAPL")
            check(len(windows_us) == 1 and windows_us[0][0] == days[0],
                  f"美股 plan_windows 應單窗從首日起：{windows_us}")
            check(len(us_fake.calls) == 1,
                  f"全歷史只該抓 1 次（快取生效）：{len(us_fake.calls)}")
        finally:
            fetch_us._http_bytes = original_us_http
        print(f"[10] 美股分流：US.AAPL 快取/檔名/記錄皆一致（{len(series)} 筆）")

        # ---- 11. CLI：--list-record / --dry-run 不寫檔 --------------------- #
        script = load_script()
        out_cli = root_tmp / "cli_out"
        script._raw_dir = lambda cfg: out_cli
        stockfetch.RECORD_PATH = root_tmp / "cli_records.csv"

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = script.main(["--list-record"])
        check(code == 0 and "尚無" in buf.getvalue(),
              f"空記錄應印中文提示：{buf.getvalue()!r}")

        stockfetch.append_records(
            [stockfetch.StockRecord(
                code="SH600519", name="貴州茅台", adjust="hfq",
                start=date(2020, 1, 2), end=date(2020, 12, 31), rows=240,
                first_date=date(2020, 1, 2), last_date=date(2020, 12, 31),
                source="tencent", file="x.csv",
            )],
            path=stockfetch.RECORD_PATH,
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = script.main(["--list-record"])
        text = buf.getvalue()
        check(code == 0 and "代碼" in text and "SH600519" in text
              and "貴州茅台" in text, f"--list-record 內容不對：{text!r}")

        stockfetch.RECORD_PATH = root_tmp / "cli_records2.csv"
        original_forbidden = fetch_index._http_bytes

        def forbidden(url: str, timeout: float = 20.0) -> bytes:
            raise AssertionError(f"dry-run 不該發網路請求：{url}")

        fetch_index._http_bytes = forbidden
        us_forbidden_before = fetch_us._http_bytes
        fetch_us._http_bytes = forbidden
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = script.main(
                    ["600519", "00700", "AAPL", "us.MSFT", "--dry-run",
                     "--start", "2010-01-01", "--end", "2010-12-31"]
                )
        finally:
            fetch_index._http_bytes = original_forbidden
            fetch_us._http_bytes = us_forbidden_before
        dry_text = buf.getvalue()
        check(code == 0, f"--dry-run 應 exit 0，實際 {code}")
        check(not list(out_cli.glob("*.csv")), "dry-run 不該寫 CSV")
        check(not (root_tmp / "cli_records2.csv").exists(), "dry-run 不該寫記錄")
        check("AAPL_20100101_20101231.csv" in dry_text,
              f"美股 dry-run 檔名應為 AAPL_…：{dry_text!r}")
        check("US.MSFT" in dry_text, f"美股代碼應正規化成 US.MSFT：{dry_text!r}")
        check(
            script._resolve_codes(["aapl", "us.msft", "600519", "00700", "aapl"])
            == ["US.AAPL", "US.MSFT", "SH600519", "HK00700"],
            f"_resolve_codes 混用三市場/去重不對：{script._resolve_codes(['aapl'])}",
        )
        print("[11] CLI：--list-record 兩種輸出；--dry-run 三市場皆 0 檔 0 記錄 0 請求")

        print(f"ALL PASS {CHECKS}/{CHECKS}")
        return 0
    finally:
        fetch_index._http_bytes = original_http
        stockfetch.STOCK_CACHE_DIR = original_cache_dir
        stockfetch.RECORD_PATH = original_record_path
        stockfetch.stock_name = original_stock_name
        shutil.rmtree(root_tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())


