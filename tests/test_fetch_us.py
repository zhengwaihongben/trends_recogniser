"""美股日線抓取測試（**完全離線**）：`python -X utf8 tests/test_fetch_us.py`

monkeypatch `trendseg.fetch_us._http_bytes`，用假的 Yahoo chart 端點模擬回應
（`_http_bytes` 是 `fetch_us` 唯一的網路接點，換掉它就完全離線）。覆蓋：

1. 代碼正規化：`AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` / `US AAPL`；
   純數字、空字串、壞格式一律 `FetchError`；
2. `is_us_symbol()` 的分流判斷（純數字與 sh/sz/bj/hk 前綴 → False）；
3. 請求 URL：`/v8/finance/chart/<SYMBOL>`、`period1=0`、`interval=1d`、
   `events` 含 div 與 split，而且**一支股票只打一次**；
4. 復權三種語意：`hfq`＝`adjclose`、`qfq`＝`close`（Yahoo 已把分割調平）、
   `none`＝`close` 乘回後續分割比例（造一個 2:1 分割，驗 qfq 無跳空、none 還原
   原始價）；不合法值 → `FetchError`；
5. 解析：`timestamp`（UTC 秒）轉日期、缺值（`null`）整列跳過、同日取最後、
   日期升冪、欄位長度不一致不會錯位；
6. 3 欄契約 + `DailyReturn` 第一列空字串、其餘是百分點；順便寫檔／讀回；
7. `chart.error` 非空 / `result` 空 → `FetchError`；
8. `NAV <= 0` → `FetchError`；不足 2 筆 → `FetchError`（訊息附實際可用區間）；
9. `start`/`end` 裁切（字串與 `date` 都吃）、區間外 → 訊息附實際可用區間、
   開始晚於結束、壞日期；
10. `us_name()`：`longName` → `shortName` → 空字串（失敗不拋錯）；
11. `_http_bytes` 只被呼叫預期次數。

純 assert（環境沒有 pytest），風格跟 tests/test_fetch_index.py、
tests/test_fetch_stock.py 一致。測試只寫自建的 `data/.tmp/<uuid>`，結束必刪。
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.error
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

# `python tests/test_fetch_us.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import dataio, fetch, fetch_us  # noqa: E402
from trendseg.fetch import FetchError  # noqa: E402

CHECKS = 0
TMP = REPO_ROOT / "data" / ".tmp" / f"fetch_us_test_{uuid.uuid4().hex[:8]}"


def check(cond: bool, msg: str) -> None:
    """記一條檢查；失敗就 assert 中止。"""
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def expect_error(fn, needle: str, label: str) -> None:
    """執行 fn，必須丟 `FetchError` 且訊息含 needle。"""
    try:
        fn()
    except FetchError as exc:
        check(needle in str(exc), f"{label}：訊息應含「{needle}」，實際：{exc}")
    else:
        check(False, f"{label}：應該丟 FetchError，但沒有")


def business_days(start: date, count: int) -> list[date]:
    """從 start 起算 count 個「只跳週末」的日期。"""
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def ts_of(day: date) -> int:
    """日期 → Yahoo 的 UTC 秒（當天 13:30 UTC，換算回 UTC 日期仍是同一天）。"""
    moment = datetime(day.year, day.month, day.day, 13, 30, tzinfo=timezone.utc)
    return int(moment.timestamp())


Row = tuple[date, object, object]  # (日期, close, adjclose)


def rows_of(series: list[tuple[date, float]], *, dividend: float = 1.0) -> list[Row]:
    """`[(日期, close)]` → Yahoo 的 `[(日期, close, adjclose)]`。

    `close` 是 Yahoo 的「分割調整後」價；`adjclose` 再加股息係數（測試用常數比，
    真實資料是逐日調整，這裡只要兩條序列不同就夠驗分流）。
    """
    return [(day, value, value * dividend) for day, value in series]


def yahoo_payload(
    rows: list[Row],
    *,
    name: str | None = "測試股",
    short_name: str | None = None,
    splits: list[tuple[date, float]] | None = None,
    error=None,
    result=None,
    entry_override=None,
) -> dict:
    """組一份 Yahoo chart 回應（形狀跟真實回應一致，只放用到的欄位）。"""
    stamps = [ts_of(day) for day, _close, _adj in rows]
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "currency": "USD",
                        "symbol": "TEST",
                        "regularMarketPrice": rows[-1][1] if rows else None,
                        **({"longName": name} if name is not None else {}),
                        **({"shortName": short_name} if short_name is not None else {}),
                    },
                    "timestamp": stamps,
                    "indicators": {
                        "quote": [{"close": [close for _day, close, _adj in rows]}],
                        "adjclose": [{"adjclose": [adj for _day, _close, adj in rows]}],
                    },
                    "events": {"splits": _splits_map(splits or [])},
                }
            ] if result is None else result,
            "error": error,
        }
    }
    if entry_override is not None:
        payload["chart"]["result"] = [entry_override]
    return payload


def _splits_map(splits: list[tuple[date, float]]) -> dict:
    """`[(生效日, 比例)]` → Yahoo 的 `events.splits`（用 numerator/denominator）。"""
    out: dict[str, dict] = {}
    for day, ratio in splits:
        stamp = ts_of(day)
        out[str(stamp)] = {
            "date": stamp,
            "numerator": float(ratio),
            "denominator": 1.0,
            "splitRatio": f"{ratio:g}:1",
        }
    return out


def symbol_of(url: str) -> str:
    """從 `/v8/finance/chart/<SYMBOL>?...` 拆出代碼。"""
    path = url.split("?", 1)[0]
    return path.rsplit("/", 1)[-1]


class FakeYahoo:
    """假的 Yahoo chart 端點。

    `table`：`symbol -> payload`；值為 `Exception` 實例則直接拋出（模擬網路錯誤）；
    沒列在 `table` 的代碼回「查無結果」（`chart.result = []`）。
    """

    def __init__(self, table: dict[str, object] | None = None):
        self.table = dict(table or {})
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float = 20.0) -> bytes:
        del timeout
        self.calls.append(url)
        entry = self.table.get(symbol_of(url), None)
        if isinstance(entry, Exception):
            raise entry
        if isinstance(entry, bytes):  # 直接回原始 bytes（給「不是合法 JSON」用）
            return entry
        payload = entry if entry is not None else {"chart": {"result": [], "error": None}}
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    @property
    def count(self) -> int:
        return len(self.calls)

    def symbols(self) -> list[str]:
        return [symbol_of(url) for url in self.calls]


def use(fake: FakeYahoo) -> None:
    """把模組的網路接點換成假的（測試絕不真的連網）。"""
    fetch_us._http_bytes = fake


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    original_http = fetch_us._http_bytes
    try:
        _run()
    finally:
        fetch_us._http_bytes = original_http
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"ALL PASS {CHECKS}/{CHECKS}")
    return 0


def _run() -> None:
    series = [(day, 10.0 + index * 0.5) for index, day in enumerate(business_days(date(2024, 1, 2), 6))]
    basic = {"AAPL": yahoo_payload(rows_of(series))}

    # ---- 1. 常數與復權清單 --------------------------------------------- #
    print("[1] 常數：ADJUSTS / DEFAULT_ADJUST / SOURCE_YAHOO / COLUMNS / QUERY")
    check(fetch_us.ADJUSTS == ("none", "qfq", "hfq"), f"ADJUSTS 不對：{fetch_us.ADJUSTS}")
    check(fetch_us.DEFAULT_ADJUST == "hfq", f"預設復權應為 hfq：{fetch_us.DEFAULT_ADJUST}")
    check(fetch_us.SOURCE_YAHOO == "yahoo", f"來源應為 yahoo：{fetch_us.SOURCE_YAHOO}")
    check(list(fetch_us.COLUMNS) == ["Date", "NAV", "DailyReturn"], f"COLUMNS 不對：{fetch_us.COLUMNS}")
    check("interval=1d" in fetch_us.QUERY, f"QUERY 應含 interval=1d：{fetch_us.QUERY}")
    check("period1=0" in fetch_us.QUERY, f"QUERY 應含 period1=0：{fetch_us.QUERY}")
    check("split" in fetch_us.QUERY and "div" in fetch_us.QUERY,
          f"QUERY 應要分割與股息事件：{fetch_us.QUERY}")

    # ---- 2. 代碼正規化 -------------------------------------------------- #
    print("[2] normalize_us_symbol：可接受 8 種寫法、拒絕純數字與壞格式")
    for raw in ("AAPL", "aapl", "  Aapl  ", "usAAPL", "us.AAPL", "US.AAPL", "US AAPL", "us aapl"):
        check(fetch_us.normalize_us_symbol(raw) == "AAPL", f"{raw!r} 應正規化成 AAPL")
    for raw in ("MSFT", "us.msft", "SPY", "BRK.B", "BRK-B"):
        got = fetch_us.normalize_us_symbol(raw)
        check(got == raw.lstrip(" ").upper().replace("US.", "").replace("US ", ""),
              f"{raw!r} 正規化結果不對：{got}")
    expect_error(lambda: fetch_us.normalize_us_symbol(""), "不可為空", "空字串")
    expect_error(lambda: fetch_us.normalize_us_symbol("   "), "不可為空", "全空白")
    expect_error(lambda: fetch_us.normalize_us_symbol("600519"), "純數字", "純數字")
    expect_error(lambda: fetch_us.normalize_us_symbol("000001"), "純數字", "六位數字")
    expect_error(lambda: fetch_us.normalize_us_symbol("AAPL!"), "格式錯誤", "非法字元")
    expect_error(lambda: fetch_us.normalize_us_symbol("A" * 11), "格式錯誤", "太長")
    expect_error(lambda: fetch_us.normalize_us_symbol("1AAPL"), "格式錯誤", "數字開頭")
    expect_error(lambda: fetch_us.normalize_us_symbol("US."), "格式錯誤", "只剩 US 前綴")

    # ---- 3. is_us_symbol 分流 ------------------------------------------- #
    print("[3] is_us_symbol：字母開頭 → True；純數字與 sh/sz/bj/hk → False")
    for raw in ("AAPL", "aapl", "us.AAPL", "US.MSFT", "BRK-B", "SPY"):
        check(fetch_us.is_us_symbol(raw) is True, f"{raw!r} 應判為美股")
    for raw in ("600519", "000001", "sh600519", "SZ000001", "bj430047", "hk00700", "00700", ""):
        check(fetch_us.is_us_symbol(raw) is False, f"{raw!r} 不應判為美股")

    # ---- 4. 請求 URL 與請求次數 ----------------------------------------- #
    print("[4] 請求 URL 形狀：chart/<SYMBOL>、一次全歷史、一支股票一次請求")
    fake = FakeYahoo(basic)
    use(fake)
    fetch_us.fetch_us_daily("aapl", start="2024-01-01", end="2024-01-31")
    check(fake.count == 1, f"一次抓取應只打一次網路：{fake.count}")
    check(fake.symbols() == ["AAPL"], f"URL 應帶正規化後的代碼：{fake.symbols()}")
    check("/v8/finance/chart/" in fake.calls[0], f"URL 路徑不對：{fake.calls[0]}")
    check("period2=9999999999" in fake.calls[0], f"應要全歷史到很遠的未來：{fake.calls[0]}")
    check("interval=1d" in fake.calls[0], f"應要日線：{fake.calls[0]}")
    check("events=" in fake.calls[0], f"應要事件（分割／股息）：{fake.calls[0]}")

    # ---- 5. 復權語意 ---------------------------------------------------- #
    print("[5] 復權：hfq=adjclose、qfq=close、none=close×分割比例（造 2:1 分割）")
    split_day = date(2024, 1, 4)
    # 真實 Yahoo 的 close 是「分割調整後」：分割前原始價 5.0 / 6.0 要寫成 2.5 / 3.0。
    split_series = [
        (date(2024, 1, 2), 2.5),
        (date(2024, 1, 3), 3.0),
        (split_day, 3.0),  # 2:1 分割當天（close 已調平，原始價 3.0）
        (date(2024, 1, 5), 3.3),
        (date(2024, 1, 8), 3.2),
    ]
    split_payload = yahoo_payload(
        rows_of(split_series, dividend=0.9),
        splits=[(split_day, 2.0)],
    )
    fake = FakeYahoo({"AAPL": split_payload})
    use(fake)
    hfq = fetch_us.fetch_us_daily("AAPL", adjust="hfq")
    qfq = fetch_us.fetch_us_daily("AAPL", adjust="qfq")
    none = fetch_us.fetch_us_daily("AAPL", adjust="none")
    check(list(hfq["NAV"]) == [round(2.5 * 0.9, 4), round(3.0 * 0.9, 4), round(3.0 * 0.9, 4),
                               round(3.3 * 0.9, 4), round(3.2 * 0.9, 4)],
          f"hfq 應用 adjclose：{list(hfq['NAV'])}")
    check(list(qfq["NAV"]) == [2.5, 3.0, 3.0, 3.3, 3.2], f"qfq 應用 close：{list(qfq['NAV'])}")
    check(list(none["NAV"]) == [5.0, 6.0, 3.0, 3.3, 3.2],
          f"none 應把分割前的 close 乘回 2：{list(none['NAV'])}")
    qfq_returns = [float(value) for value in qfq["DailyReturn"][1:]]
    check(max(abs(value) for value in qfq_returns) < 25.0,
          f"qfq 跨分割不應跳空：{qfq_returns}")
    none_returns = [float(value) for value in none["DailyReturn"][1:]]
    check(min(none_returns) < -40.0, f"none 跨分割應該出現假暴跌：{none_returns}")
    fake = FakeYahoo(basic)
    use(fake)
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL", adjust="split"), "不支援的復權方式",
                 "不合法 adjust")
    check(fake.count == 0, f"復權方式不合法時不該連網：{fake.count}")

    # ---- 6. 解析：UTC 時間、null 跳過、同日取最後、升冪 ------------------ #
    print("[6] 解析：timestamp→日期、null 整列跳過、同日取最後、升冪")
    day_a, day_b, day_c = date(2024, 3, 1), date(2024, 3, 4), date(2024, 3, 5)
    rows = [
        (day_b, 20.0, 19.0),
        (day_a, 10.0, 9.5),
        (day_c, None, None),        # 兩欄都缺 → 整列跳過
        (day_b, 21.0, 20.0),        # 同一天後面那筆勝出
        (date(2024, 3, 6), 22.0, 20.5),
        (date(2024, 3, 7), None, 21.0),  # close 缺、hfq 用 adjclose 仍可留
    ]
    fake = FakeYahoo({"AAPL": yahoo_payload(rows)})
    use(fake)
    frame = fetch_us.fetch_us_daily("AAPL")
    check(list(frame["Date"]) == ["2024-03-01", "2024-03-04", "2024-03-06", "2024-03-07"],
          f"日期應升冪、null 列跳過、同日取最後：{list(frame['Date'])}")
    check(list(frame["NAV"]) == [9.5, 20.0, 20.5, 21.0], f"NAV 不對：{list(frame['NAV'])}")
    raw_none = fetch_us.fetch_us_daily("AAPL", adjust="none")
    check(list(raw_none["Date"]) == ["2024-03-01", "2024-03-04", "2024-03-06"],
          f"none 模式 close 缺的那列應跳過：{list(raw_none['Date'])}")

    # 時間戳錯位：close 陣列比 timestamp 短，多的日期不該取到別人的價
    d1, d2, d3 = date(2024, 4, 1), date(2024, 4, 2), date(2024, 4, 3)
    entry = {
        "meta": {},
        "timestamp": [ts_of(d1), ts_of(d2), ts_of(d3)],
        "indicators": {
            "quote": [{"close": [10.0, 11.0]}],
            "adjclose": [{"adjclose": [9.0, 10.0]}],
        },
    }
    fake = FakeYahoo({"AAPL": {"chart": {"result": [entry], "error": None}}})
    use(fake)
    frame = fetch_us.fetch_us_daily("AAPL", adjust="qfq")
    check(list(frame["Date"]) == ["2024-04-01", "2024-04-02"],
          f"欄位長度不足時只留對得上的列：{list(frame['Date'])}")
    check(list(frame["NAV"]) == [10.0, 11.0], f"錯位不該取到別人的價：{list(frame['NAV'])}")

    # ---- 7. 3 欄契約與寫檔 ---------------------------------------------- #
    print("[7] 3 欄契約：NAV>0、DailyReturn 首列空字串、百分比、寫檔讀回")
    fake = FakeYahoo(basic)
    use(fake)
    frame = fetch_us.fetch_us_daily("AAPL", start="2024-01-01", end="2024-01-31")
    check(list(frame.columns) == list(fetch_us.COLUMNS), f"欄位不對：{list(frame.columns)}")
    check(len(frame) == len(series), f"筆數不對：{len(frame)}")
    check((frame["NAV"] > 0).all(), "NAV 應恆正")
    check(str(frame["Date"].iloc[0]) == "2024-01-02", f"首日不對：{frame['Date'].iloc[0]}")
    check(list(frame["Date"]) == sorted(frame["Date"]), "日期應升冪")
    check(frame["Date"].is_unique, "日期不該重複")
    check(frame["DailyReturn"].iloc[0] == "", f"首列 DailyReturn 應為空字串：{frame['DailyReturn'].iloc[0]}")
    check(abs(float(frame["DailyReturn"].iloc[1]) - 5.0) < 0.01,
          f"第二列應是 5%：{frame['DailyReturn'].iloc[1]}")
    target = TMP / "AAPL_20240102_20240131.csv"
    written = fetch.write_nav_csv(frame, target)
    check(Path(written).exists(), f"應寫出 {written}")
    back = pd.read_csv(target, dtype={"Date": str})
    check(list(back.columns) == list(fetch_us.COLUMNS), f"讀回欄位不對：{list(back.columns)}")
    check(len(back) == len(frame), "讀回筆數不一致")

    # ---- 8. Yahoo 錯誤與空結果 ------------------------------------------ #
    print("[8] chart.error / 空 result / 形狀不對 → FetchError")
    fake = FakeYahoo({"NOPE": {"chart": {"result": None, "error": {
        "code": "Not Found", "description": "No data found, symbol may be delisted"}}}})
    use(fake)
    expect_error(lambda: fetch_us.fetch_us_daily("NOPE"), "No data found", "chart.error")
    check(fake.count == 1, f"錯誤時只該打一次：{fake.count}")
    use(FakeYahoo())  # table 空 → result: []
    expect_error(lambda: fetch_us.fetch_us_daily("GHOST"), "沒有 chart.result", "空 result")
    use(FakeYahoo({"AAPL": {"chart": {"result": [{"timestamp": [], "indicators": {}}],
                                      "error": None}}}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "查無日線資料", "timestamp 空")
    use(FakeYahoo({"AAPL": {"oops": 1}}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "缺少 chart", "沒有 chart")
    use(FakeYahoo({"AAPL": "not-a-dict"}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "不是物件", "非物件")
    use(FakeYahoo({"AAPL": b"not json{"}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "不是合法 JSON", "JSON 壞掉")
    fake = FakeYahoo({"AAPL": urllib.error.HTTPError("u", 502, "Bad Gateway", None, None)})
    use(fake)
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "HTTP 502", "HTTP 錯誤")
    fake = FakeYahoo({"AAPL": urllib.error.URLError("Remote end closed connection")})
    use(fake)
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "連線失敗", "連線失敗")

    # ---- 9. NAV<=0 與不足 2 筆 ------------------------------------------ #
    print("[9] NAV<=0 → FetchError；不足 2 筆 → FetchError（附可用區間）")
    negative = [(date(2024, 1, 2), 10.0, -1.0), (date(2024, 1, 3), 11.0, 0.0)]
    use(FakeYahoo({"AAPL": yahoo_payload(negative)}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "NAV <= 0", "hfq 負價")
    use(FakeYahoo({"AAPL": yahoo_payload([(date(2024, 1, 2), -5.0, 5.0),
                                          (date(2024, 1, 3), 5.0, 5.0)])}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL", adjust="qfq"), "NAV <= 0",
                 "qfq 負價")
    use(FakeYahoo({"AAPL": yahoo_payload(rows_of(series[:1]))}))
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL"), "不足 2 筆", "只有 1 筆")
    use(FakeYahoo({"AAPL": yahoo_payload(rows_of(series))}))
    try:
        fetch_us.fetch_us_daily("AAPL")
    except FetchError as exc:  # pragma: no cover - 上面那條才會丟
        check(False, f"六筆資料不該報錯：{exc}")

    # ---- 10. start / end 裁切 ------------------------------------------- #
    print("[10] start/end 裁切（字串與 date）、區間外、反向、壞日期")
    fake = FakeYahoo(basic)
    use(fake)
    clipped = fetch_us.fetch_us_daily("AAPL", start="2024-01-03", end=date(2024, 1, 4))
    check(list(clipped["Date"]) == ["2024-01-03", "2024-01-04"],
          f"裁切結果不對：{list(clipped['Date'])}")
    wider = fetch_us.fetch_us_daily("AAPL", start="2024-01-01", end="2024-12-31")
    check(len(wider) == len(series), f"放寬區間應拿到全部：{len(wider)}")
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL", start="2025-01-01"),
                 "實際可用區間", "區間在資料之後")
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL", start="2024-02-01", end="2024-01-01"),
                 "晚於結束日期", "開始晚於結束")
    expect_error(lambda: fetch_us.fetch_us_daily("AAPL", start="2024-13-01"),
                 "開始日期格式錯誤", "壞日期")

    # ---- 11. us_name ---------------------------------------------------- #
    print("[11] us_name：longName → shortName → 空字串（失敗不拋錯）")
    use(FakeYahoo({"AAPL": yahoo_payload(rows_of(series), name="Apple Inc.")}))
    check(fetch_us.us_name("AAPL") == "Apple Inc.", "應回 longName")
    use(FakeYahoo({"AAPL": yahoo_payload(rows_of(series), name=None, short_name="Apple")}))
    check(fetch_us.us_name("us.AAPL") == "Apple", "沒有 longName 時應用 shortName")
    use(FakeYahoo({"AAPL": yahoo_payload(rows_of(series), name=None)}))
    check(fetch_us.us_name("AAPL") == "", "都沒有名稱時應回空字串")
    use(FakeYahoo())
    check(fetch_us.us_name("GHOST") == "", "查不到時應回空字串")
    use(FakeYahoo({"AAPL": urllib.error.URLError("boom")}))
    check(fetch_us.us_name("AAPL") == "", "網路失敗應回空字串")
    check(fetch_us.us_name("600519") == "", "非法代碼應回空字串")
    use(FakeYahoo({"AAPL": yahoo_payload(rows_of(series))}))
    fake = FakeYahoo({"AAPL": yahoo_payload(rows_of(series))})
    use(fake)
    fetch_us.us_name("AAPL")
    check(fake.count == 1, f"us_name 應只打一次網路：{fake.count}")

    # ---- 12. 帶點代碼的提示 --------------------------------------------- #
    print("[12] 帶點代碼（BRK.B）→ FetchError 且提示 Yahoo 用連字號")
    fake = FakeYahoo({"BRK.B": {"chart": {"result": None, "error": {
        "code": "Not Found", "description": "No data found"}}}})
    use(fake)
    expect_error(lambda: fetch_us.fetch_us_daily("BRK.B"), "連字號", "BRK.B 提示")
    check(fake.symbols() == ["BRK.B"], f"仍應照原樣打一次：{fake.symbols()}")

    # ---- 13. 請求次數總表 ----------------------------------------------- #
    print("[13] 請求次數：正常 1 次、錯誤 1 次、裁切不額外請求")
    fake = FakeYahoo(basic)
    use(fake)
    fetch_us.fetch_us_daily("AAPL", start="2024-01-01", end="2024-01-31")
    fetch_us.fetch_us_daily("AAPL", start="2024-01-04", end="2024-01-31")
    check(fake.count == 2, f"兩次抓取應各打一次（全歷史快取在上層）：{fake.count}")


if __name__ == "__main__":
    raise SystemExit(main())

