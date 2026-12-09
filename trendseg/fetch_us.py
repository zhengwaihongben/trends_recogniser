"""美股個股／ETF 日線抓取：Yahoo Finance chart API（只用標準庫 urllib）。

為什麼不是東方財富／騰訊
------------------------
兩個都實測過，都不行，留個紀錄免得以後又踩：

* **東方財富 push2his 日線**（`/api/qt/stock/kline/get`）：在這台機器／網路上
  完全被切斷——同一個 host 的 `/api/qt/stock/get`（報價）回得出 JSON，但 kline
  路徑不論參數怎麼換都 `Remote end closed connection`／`server closed abruptly`。
* **騰訊美股**（`web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=usAAPL,...`）：
  A 股／港股走的端點，美股卻壞的——`count=640` 只回 2 列（2011-06-02 與
  2026-12-08）、`count=3000` 回空、帶日期範圍只回 1 列，SPY 甚至 0 列，
  拿不到歷史區間。

所以美股改走 Yahoo chart API（同一支股票一次請求拿全歷史，區間在 Python 裁）。

端點
----
    https://query1.finance.yahoo.com/v8/finance/chart/<SYMBOL>
        ?period1=0&period2=9999999999&interval=1d&events=div%2Csplit

回應形狀（只取用到的部分）：

    {"chart": {"result": [{
        "meta": {"symbol": "AAPL", "longName": "Apple Inc.", ...},
        "timestamp": [345479400, ...],                       # UTC 秒
        "indicators": {
            "quote":    [{"close": [1.0, null, ...], ...}],   # 原始收盤
            "adjclose": [{"adjclose": [0.5, null, ...]}]      # 後復權收盤
        },
        "events": {"splits": {"1591660800": {"numerator": 7.0,
                                             "denominator": 1.0,
                                             "splitRatio": "7:1"}}}
    }, ...], "error": null}}

`timestamp` 是 UTC 秒，用 `datetime.fromtimestamp(ts, timezone.utc).date()` 轉日期
（美股盤中時間換算到 UTC 仍是同一天，不會位移）。任何一欄是 `null` 的整列跳過。

復權（重要：這裡和 A 股不同）
-----------------------------
先講一個實測到、很容易搞錯的事實：**Yahoo 的 `close` 本身已經是「分割調整後」
的價格**（把歷史上所有分割都往前調平，但沒有動股息）。實測 AAPL 2014-06-05 的
`close = 23.12`，而當天實際成交收盤是 647.35（= 23.12 × 28，28 = 7:1 × 4:1 兩次
分割）；`adjclose` 則是連股息一起調整。所以三種模式這樣對映：

* `hfq`（預設）→ 直接用 `adjclose`：分割＋股息都調整，最後一日的值等於原始收盤，
  往前放大，**恆正**。這是「後復權」的語意。
* `qfq` → 直接用 `close`：Yahoo 已經把分割調平（最後一日等於原始收盤、前面是
  分割前的價位除以分割比例），所以不用再除一次分割；差別只在**不含股息**。
* `none` → 把 `close` **乘回**「該日之後所有分割比例的乘積」，還原成當天真正
  成交的價位（未復權）。跨分割日會出現假的巨幅單日跌幅（AAPL 2014-06-09 的
  7:1 分割會像 −85%），所以驗分割一定要用 `hfq`／`qfq`。

不論哪一種，回傳前都保證 `NAV > 0`、日期升冪、無重複；有任何 `NAV <= 0` 直接丟
`FetchError`（負價不能取對數，整個趨勢分段都不用談）。

代碼格式
--------
`normalize_us_symbol()` 接受 `AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` /
`US AAPL`，去前綴後必須符合 `^[A-Z][A-Z0-9.\\-]{0,9}$`；純數字一律拒絕（那是
A 股／港股）。Yahoo 自己的美股代碼用連字號（`BRK-B`），帶點寫法（`BRK.B`）會
查不到，錯誤訊息會提示改成連字號。

回傳契約
--------
與 `trendseg/fetch_index.py` 完全相同：`Date`（`YYYY-MM-DD` 字串）、`NAV`
（4 位小數）、`DailyReturn`（`pct_change()*100` 四捨五入 4 位、第一列空字串），
所以 `fetch.write_nav_csv()` 可以直接寫。

模組層 `_http_bytes(url, timeout)` 是唯一真正連網的接點，測試 monkeypatch 這一層
即可完全離線（與 `fetch_index._http_bytes` 分開，互不干擾）。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone

import pandas as pd

from . import dataio, fetch_index
from .fetch import CHROME_UA, FetchError

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
# 一次要全歷史（period1=0 → period2=很遠的未來），區間裁切在 Python 做。
QUERY = "?period1=0&period2=9999999999&interval=1d&events=div%2Csplit"
HEADERS = {
    "User-Agent": CHROME_UA,
    "Accept": "*/*",
}

# 復權方式；美股三種都支援（語意見模組說明）。
ADJUSTS = ("none", "qfq", "hfq")
DEFAULT_ADJUST = "hfq"
# 資料源名稱（`data/stock_record.csv` 的 `source` 欄）。
SOURCE_YAHOO = "yahoo"

COLUMNS = fetch_index.COLUMNS

# 去前綴後的美股代碼：字母開頭，之後只准 A-Z／0-9／`.`／`-`，總長 1–10。
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
# 專案代碼裡的美股前綴（`stockfetch` 用它把 `US.AAPL` 拆成 `AAPL`）。
US_PREFIX = "US."
# 明確的市場前綴（這些不會是美股代碼）。
_CN_PREFIXES = ("SH", "SZ", "BJ", "HK")

__all__ = [
    "CHART_URL",
    "QUERY",
    "HEADERS",
    "ADJUSTS",
    "DEFAULT_ADJUST",
    "SOURCE_YAHOO",
    "COLUMNS",
    "US_PREFIX",
    "normalize_us_symbol",
    "is_us_symbol",
    "fetch_us_daily",
    "us_name",
]


def _strip_us_prefix(text: str) -> str:
    """去掉 `US` 市場前綴（`US.AAPL` / `US AAPL` / `usAAPL` → `AAPL`）。

    裸代碼（`AAPL`）原樣回傳。`US` 後面直接接字母時，要求剩下的部分至少 2 個
    字元（`USA` 這種真代碼不會被誤切成 `A`）。
    """
    for sep in ("US.", "US ", "US-", "US_"):
        if text.startswith(sep):
            return text[len(sep):].strip()
    if text.startswith("US") and len(text) > 3 and text[2].isalpha():
        return text[2:]
    return text


def normalize_us_symbol(text: str) -> str:
    """把使用者輸入正規化成美股代碼：`"us.AAPL"` → `"AAPL"`。

    可接受：`AAPL` / `aapl` / `usAAPL` / `us.AAPL` / `US.AAPL` / `US AAPL`
    （大小寫不拘、允許前後空白）。去前綴後必須符合
    `^[A-Z][A-Z0-9.\\-]{0,9}$`；純數字（A 股／港股代碼）一律拒絕。

    Raises
    ------
    FetchError
        空白、純數字、或去前綴後不符合上述規則。
    """
    raw = str(text).strip().upper()
    if not raw:
        raise FetchError("美股代碼不可為空")
    body = _strip_us_prefix(raw)
    if not body:
        raise FetchError(f"美股代碼格式錯誤：{text!r}（去掉 US 前綴後是空的）")
    if body.isdigit():
        raise FetchError(
            f"股票代碼格式錯誤：{text!r}（純數字是 A 股／港股代碼，"
            "美股要字母開頭，例如 AAPL / MSFT / SPY）"
        )
    if not _SYMBOL_RE.match(body):
        raise FetchError(
            f"股票代碼格式錯誤：{text!r}（美股需字母開頭，之後只准 A-Z／0-9／"
            "點／連字號，總長 1–10，例如 AAPL / MSFT / BRK-B）"
        )
    return body


def is_us_symbol(text) -> bool:
    """這個代碼看起來是不是美股（給 `stockfetch` 分流用，**不拋錯**）。

    `sh` / `sz` / `bj` / `hk` 加 5–6 位數字、以及純數字 → `False`；
    字母開頭（含 `us.AAPL`）→ `True`。空白或認不得 → `False`。
    """
    raw = str(text or "").strip().upper()
    if not raw:
        return False
    if raw.isdigit():
        return False
    if raw[:2] in _CN_PREFIXES:
        body = raw[2:]
        if body.isdigit() and len(body) in (5, 6):
            return False
    return raw[0].isalpha()


def _check_adjust(adjust: str) -> str:
    """正規化復權方式；不合法丟 `FetchError`。"""
    mode = str(adjust).strip().lower()
    if mode not in ADJUSTS:
        raise FetchError(
            f"不支援的復權方式 {adjust!r}（美股可用 {' / '.join(ADJUSTS)}）"
        )
    return mode


def _as_date(value, name: str) -> date | None:
    """把 start / end 正規化成 `date`；None / 空白回 None。"""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return dataio.as_day(value)
    except (TypeError, ValueError):
        raise FetchError(
            f"{name}格式錯誤：{value!r}（要 YYYY-MM-DD，例如 2024-01-01）"
        ) from None


def _fmt_span(floor: date | None, ceiling: date | None) -> str:
    lo = floor.isoformat() if floor is not None else "不限"
    hi = ceiling.isoformat() if ceiling is not None else "不限"
    return f"{lo}..{hi}"


def _build_url(symbol: str) -> str:
    """組出一次請求的 URL（一次要全歷史，區間在 Python 裁）。"""
    quoted = urllib.parse.quote(symbol, safe="")
    return f"{CHART_URL.format(symbol=quoted)}{QUERY}"


def _http_bytes(url: str, timeout: float = 20.0) -> bytes:
    """真正打網路的唯一接點（測試 monkeypatch 這一層，不要真的連網）。"""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _get_json(url: str, timeout: float, label: str) -> object:
    """GET → JSON；HTTP / 連線 / 解碼失敗都翻成 `FetchError`（附上 label）。"""
    try:
        raw = _http_bytes(url, timeout)
    except urllib.error.HTTPError as exc:
        raise FetchError(f"{label}：回應 HTTP {exc.code}（{url}）") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise FetchError(f"{label}：連線失敗（{reason}）") from None
    try:
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        return json.loads(text)
    except (ValueError, TypeError) as exc:
        raise FetchError(f"{label}：回應不是合法 JSON（{exc}）") from None


def _error_text(error) -> str:
    """Yahoo 的 `chart.error` → 可讀字串（可能是 dict、字串或 None）。"""
    if not error:
        return ""
    if isinstance(error, dict):
        desc = error.get("description") or error.get("code") or ""
        return str(desc) or json.dumps(error, ensure_ascii=False)
    return str(error)


def _chart_entry(payload, label: str) -> dict:
    """回應 → `chart.result[0]`；`chart.error` 非空或沒有結果丟 `FetchError`。"""
    if not isinstance(payload, dict):
        raise FetchError(f"{label}：Yahoo 回應不是物件（實際 {type(payload).__name__}）")
    chart = payload.get("chart")
    if not isinstance(chart, dict):
        raise FetchError(f"{label}：Yahoo 回應缺少 chart 欄位")
    error = _error_text(chart.get("error"))
    if error:
        hint = "（Yahoo 的美股代碼用連字號，例如 BRK-B）" if "." in label else ""
        raise FetchError(f"{label}：Yahoo 回報錯誤（{error}）{hint}")
    result = chart.get("result")
    if not isinstance(result, list) or not result:
        raise FetchError(f"{label}：Yahoo 回應沒有 chart.result（代碼可能不存在）")
    entry = result[0]
    if not isinstance(entry, dict):
        raise FetchError(f"{label}：chart.result[0] 不是物件")
    return entry


def _num(series, index: int) -> float | None:
    """取 `series[index]` 的浮點值；`None`／`null`／NaN／非數字 → None。"""
    if not isinstance(series, list) or index >= len(series):
        return None
    value = series[index]
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _day_of(timestamp) -> date | None:
    """Yahoo 的 UTC 秒 → `date`；認不得回 None。"""
    try:
        seconds = float(timestamp)
    except (TypeError, ValueError):
        return None
    if seconds != seconds:  # NaN
        return None
    try:
        return datetime.fromtimestamp(seconds, timezone.utc).date()
    except (OverflowError, OSError, ValueError):
        return None


def _first_series(container, key: str):
    """`indicators.quote` / `indicators.adjclose` → 裡面的陣列；形狀不對回 None。"""
    if not isinstance(container, list) or not container:
        return None
    first = container[0]
    if not isinstance(first, dict):
        return None
    series = first.get(key)
    return series if isinstance(series, list) else None


def _parse_splits(entry: dict) -> list[tuple[date, float]]:
    """`events.splits` → `[(分割生效日, 比例)]`（7:1 分割 → 7.0）。

    只留比例 > 0 的；缺 numerator／denominator 時退回解析 `splitRatio` 字串。
    """
    events = entry.get("events")
    splits = events.get("splits") if isinstance(events, dict) else None
    if not isinstance(splits, dict):
        return []
    rows: list[tuple[date, float]] = []
    for item in splits.values():
        if not isinstance(item, dict):
            continue
        day = _day_of(item.get("date"))
        if day is None:
            continue
        ratio = 0.0
        try:
            numerator = float(item.get("numerator"))
            denominator = float(item.get("denominator"))
        except (TypeError, ValueError):
            numerator = denominator = 0.0
        if numerator > 0 and denominator > 0:
            ratio = numerator / denominator
        else:
            text = str(item.get("splitRatio") or "")
            if ":" in text:
                left, _, right = text.partition(":")
                try:
                    numerator = float(left)
                    denominator = float(right)
                except ValueError:
                    continue
                if numerator > 0 and denominator > 0:
                    ratio = numerator / denominator
        if ratio > 0:
            rows.append((day, ratio))
    rows.sort(key=lambda pair: pair[0])
    return rows


def _parse_chart(entry: dict) -> tuple[list[date], list[float | None], list[float | None]]:
    """`chart.result[0]` → `(日期[], 原始收盤[], 後復權收盤[])`，三份等長。

    `timestamp` 缺或空的列直接跳過（三份陣列同步位移，不會錯位）。
    """
    stamps = entry.get("timestamp")
    if not isinstance(stamps, list):
        stamps = []
    indicators = entry.get("indicators")
    if not isinstance(indicators, dict):
        indicators = {}
    closes = _first_series(indicators.get("quote"), "close")
    adjusted = _first_series(indicators.get("adjclose"), "adjclose")

    days: list[date] = []
    raw_close: list[float | None] = []
    adj_close: list[float | None] = []
    for index, stamp in enumerate(stamps):
        day = _day_of(stamp)
        if day is None:
            continue
        days.append(day)
        raw_close.append(_num(closes, index))
        adj_close.append(_num(adjusted, index))
    return days, raw_close, adj_close


def _split_factor(day: date, splits: list[tuple[date, float]]) -> float:
    """`day` 之後所有分割比例的乘積（`close` 已是分割調整後，乘回它還原原始價）。"""
    factor = 1.0
    for split_day, ratio in splits:
        if split_day > day:
            factor *= ratio
    return factor


def _probe(symbol: str, timeout: float) -> tuple[str, dict]:
    """請求一次 Yahoo chart，回 `(name, chart.result[0])`。

    帶點的代碼（`BRK.B`）先給比較有用的提示再去打網路（Yahoo 用 `BRK-B`）。
    """
    label = f"美股 {symbol}"
    if "." in symbol:
        label = f"{label}（Yahoo 寫法請用連字號，例如 {symbol.replace('.', '-')}）"
    payload = _get_json(_build_url(symbol), timeout, label)
    entry = _chart_entry(payload, label)
    name = _name_of(entry) or symbol
    return name, entry


def _name_of(entry: dict) -> str:
    """從 `meta` 取名稱（`longName` 優先、其次 `shortName`）；沒有回空字串。"""
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        return ""
    for key in ("longName", "shortName"):
        value = meta.get(key)
        if value:
            return str(value).strip()
    return ""


def fetch_us_daily(
    symbol,
    *,
    start: date | str | None = None,
    end: date | str | None = None,
    adjust: str = DEFAULT_ADJUST,
    timeout: float = 20.0,
) -> pd.DataFrame:
    """抓美股個股／ETF `[start, end]`（兩端含）的日線（3 欄表）。

    Parameters
    ----------
    symbol
        任意可接受的寫法：`"AAPL"` / `"aapl"` / `"us.AAPL"` / `"US.AAPL"`。
    start, end
        `YYYY-MM-DD` / `YYYYMMDD` / `date`；`None` 表示該端不限（`end=None`
        到今天）。
    adjust
        `"hfq"`（預設，後復權＝Yahoo `adjclose`，分割＋股息調整）/
        `"qfq"`（前復權＝Yahoo `close`，Yahoo 已把分割調平、不含股息）/
        `"none"`（未復權＝`close` 乘回該日之後的分割比例，還原當天成交價，
        跨分割會出現假的巨幅跌幅）；其他值丟 `FetchError`。
    timeout
        單次 HTTP 逾時秒數。

    Returns
    -------
    pd.DataFrame
        columns: `Date`（`YYYY-MM-DD` 字串）、`NAV`（4 位小數）、
        `DailyReturn`（`pct_change()*100` 四捨五入 4 位，第一列空字串）。
        日期升冪、同一天去重（keep last）、`NAV > 0`。

    Raises
    ------
    FetchError
        代碼／復權方式／日期不合法、Yahoo 回報 `chart.error`、查無資料、
        區間內沒有任何日線、任何 `NAV <= 0`、不足 2 筆（訊息附實際可用區間）。
    """
    sym = normalize_us_symbol(symbol)
    mode = _check_adjust(adjust)
    floor = _as_date(start, "開始日期")
    ceiling = _as_date(end, "結束日期") or date.today()
    if floor is not None and floor > ceiling:
        raise FetchError(f"美股 {sym}：開始日期 {floor} 晚於結束日期 {ceiling}")

    label = f"美股 {sym}（{mode}）{_fmt_span(floor, ceiling)}"
    _name, entry = _probe(sym, timeout)
    days, raw_close, adj_close = _parse_chart(entry)
    splits = _parse_splits(entry)
    if not days:
        raise FetchError(f"{label}：查無日線資料（Yahoo 回應沒有 timestamp）")

    available = f"{min(days).isoformat()}..{max(days).isoformat()}"
    collected: dict[date, float] = {}
    for index, day in enumerate(days):
        if floor is not None and day < floor:
            continue
        if day > ceiling:
            continue
        if mode == "hfq":
            nav = adj_close[index]
        elif mode == "qfq":
            nav = raw_close[index]
        else:  # none：close 已是分割調整後，乘回該日之後的分割比例還原成交價
            close = raw_close[index]
            nav = None if close is None else close * _split_factor(day, splits)
        if nav is None:  # 缺值整列跳過
            continue
        collected[day] = nav  # 同日取最後一筆
    if not collected:
        raise FetchError(f"{label}：查無日線資料（實際可用區間 {available}）")

    ordered = sorted(collected)
    bad = [(day, collected[day]) for day in ordered if not collected[day] > 0]
    if bad:
        preview = "、".join(f"{day}={value:.4f}" for day, value in bad[:3])
        raise FetchError(
            f"{label}：有 {len(bad)} 筆 NAV <= 0（{preview}…）。"
            "負價不能取對數；請改用 --adjust hfq（後復權）"
        )
    if len(ordered) < 2:
        raise FetchError(
            f"{label}：只取得 {len(ordered)} 筆（{ordered[0]}），不足 2 筆無法計算"
            f"日報酬；實際可用區間 {available}"
        )

    # 沿用 fetch_index._nav_frame()：NAV 4 位小數、DailyReturn=pct_change*100、
    # 第一列空字串——就是寫檔契約的唯一定義，不在這裡另寫一份。
    return fetch_index._nav_frame(collected)


def us_name(symbol, *, timeout: float = 20.0) -> str:
    """回名稱（Yahoo `meta.longName`，例如 `"Apple Inc."`）；失敗回空字串，**不拋錯**。"""
    try:
        sym = normalize_us_symbol(symbol)
        name, _entry = _probe(sym, timeout)
    except Exception:  # noqa: BLE001 - 名稱只是裝飾，任何失敗都吞掉
        return ""
    return "" if name == sym else name
