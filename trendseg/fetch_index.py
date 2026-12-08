"""指數日線抓取：騰訊 `fqkline` 端點（東財 push2 目前被限流，不用）。

為什麼是騰訊
------------
東財 `index_zh_hist_em`（舊名 `index_zh_a_hist`）目前回 `Push2RateLimitError`，
因此改打騰訊：

    https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=<sym>,day,<start>,<end>,<count>,qfq

回應形狀（`data` 在參數錯誤時會是 **list** `[]`、`msg` 為 `"param error"`，
所以每一層都要防禦）：

    {"code":0,"msg":"","data":{"<sym>":{"day":[[date, open, close, high, low, volume], ...]}}}

收盤價是 `row[2]`。指數沒有分紅，直接當累計淨值使用即可（不需要累計還原）。

`count` 上限
------------
實測 `count=640` 可用、`3000` 回 param error；而且端點回的是「**範圍內最後**
count 筆」，不是最前面。所以抓全歷史要用「往回翻頁」：

1. 先抓 `(floor, end, 640)`；
2. 取回傳裡**最早**的日期往前推一天，當新的 `end`；
3. 直到 `end` 早於 `floor`、回空、或回傳筆數 < `count`（代表已到資料起點）。

介面
----
`INDEXES`         專案代碼 → `(騰訊 symbol, 中文名)`
`INDEX_NAMES`     專案代碼 → 中文名（UI / 列印用）
`fetch_index_daily()`  回傳可直接寫檔的 3 欄表
`normalize_key()`       `"sh000001"` / `"SH000001"` → `"SH000001"`

與 `trendseg/fetch.py` 的相容性
------------------------------
回傳欄位與 `fetch_range()` 完全相同：`Date`（`YYYY-MM-DD` 字串）、`NAV`（4 位
小數）、`DailyReturn`（`NAV.pct_change()*100` 四捨五入 4 位，第一列空字串），
所以 `fetch.write_nav_csv()` 可以直接寫。

模組層的 `_http_bytes(url, timeout)` 是唯一真正連網的接點，測試 monkeypatch
這一層即可完全離線。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta

import pandas as pd

from . import dataio
from .fetch import CHROME_UA, FetchError

TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
TENCENT_REFERER = "https://gu.qq.com/"
HEADERS = {
    "User-Agent": CHROME_UA,
    "Referer": TENCENT_REFERER,
    "Accept": "*/*",
}

# 端點單次上限（實測 640 可用、2000 只有不帶日期範圍時可用、3000 回 param error）
MAX_COUNT = 640
KLINE_TYPE = "day"
ADJUST = "qfq"
# 翻頁之間的禮貌間隔（秒）
PAGE_SLEEP_SECONDS = 0.3

COLUMNS = ("Date", "NAV", "DailyReturn")

# 專案代碼 → (騰訊 symbol, 中文名)
INDEXES: dict[str, tuple[str, str]] = {
    "SH000001": ("sh000001", "上證指數"),
    "SZ399001": ("sz399001", "深證成指"),
    "SH000300": ("sh000300", "滬深300"),
    "SZ399006": ("sz399006", "創業板指"),
    # 2010-2014 補齊用（board / size / style）
    "SH000905": ("sh000905", "中證500"),
    "SH000016": ("sh000016", "上證50"),
    "SH000922": ("sh000922", "中證紅利"),
    "SZ399005": ("sz399005", "中小板指"),
    "SZ399330": ("sz399330", "深證100"),
    # 中證行業系列（騰訊端點資料自 2012-05-17 起）
    "SH000928": ("sh000928", "中證能源"),
    "SH000929": ("sh000929", "中證材料"),
    "SH000930": ("sh000930", "中證工業"),
    "SH000931": ("sh000931", "中證可選消費"),
    "SH000932": ("sh000932", "中證主要消費"),
    "SH000933": ("sh000933", "中證醫藥衛生"),
    "SH000934": ("sh000934", "中證金融地產"),
    "SH000935": ("sh000935", "中證信息技術"),
}
# UI / 列印用的代碼 → 名稱
INDEX_NAMES: dict[str, str] = {key: name for key, (_sym, name) in INDEXES.items()}

__all__ = [
    "TENCENT_KLINE_URL",
    "TENCENT_REFERER",
    "HEADERS",
    "MAX_COUNT",
    "KLINE_TYPE",
    "ADJUST",
    "PAGE_SLEEP_SECONDS",
    "COLUMNS",
    "INDEXES",
    "INDEX_NAMES",
    "normalize_key",
    "fetch_index_daily",
]


def normalize_key(key: str) -> str:
    """把使用者輸入正規化成 `INDEXES` 的 key（去空白、轉大寫）。

    不支援的代碼丟 `FetchError` 並列出可用選項。
    """
    text = str(key).strip().upper()
    if not text:
        raise FetchError("指數代碼不可為空")
    if text not in INDEXES:
        raise FetchError(
            f"不支援的指數 {key!r}（可用：{' / '.join(INDEXES)}）"
        )
    return text


def _http_bytes(url: str, timeout: float = 20.0) -> bytes:
    """真正打網路的唯一接點（測試 monkeypatch 這一層，不要真的連網）。"""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _as_date(value, name: str) -> date | None:
    """把 start / end 正規化成 `date`；None / 空白回 None。

    接受 `YYYY-MM-DD` 與 `YYYYMMDD`（與 `dataio.as_day()` 一致）。
    """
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
    """`(floor, ceiling)` → `2010-01-01..2012-12-31`（None 印「不限」）。"""
    lo = floor.isoformat() if floor is not None else "不限"
    hi = ceiling.isoformat() if ceiling is not None else "不限"
    return f"{lo}..{hi}"


def _build_url(symbol: str, floor: date | None, ceiling: date | None) -> str:
    """組出一次請求的 URL（日期為空字串表示該端不限）。"""
    start_text = floor.isoformat() if floor is not None else ""
    end_text = ceiling.isoformat() if ceiling is not None else ""
    param = f"{symbol},{KLINE_TYPE},{start_text},{end_text},{MAX_COUNT},{ADJUST}"
    return f"{TENCENT_KLINE_URL}?{urllib.parse.urlencode({'param': param})}"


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


def _parse_day(text) -> date | None:
    """騰訊的日期字串 → `date`；認不得回 None。"""
    value = str(text).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _extract_rows(payload: object, symbol: str, label: str) -> list[tuple[date, float]]:
    """從一次回應抽出 `[(日期, 收盤價)]`（已按回傳順序）。

    參數錯誤（`data:[]`、`msg:"param error"`）與查無資料都丟 `FetchError`；
    合法但「這一頁沒有資料」回空 list，由呼叫端決定是否停止翻頁。
    """
    if not isinstance(payload, dict):
        raise FetchError(
            f"{label}：騰訊回應不是物件（實際 {type(payload).__name__}）"
        )
    msg = str(payload.get("msg") or "")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise FetchError(
            f"{label}：騰訊回應 data 不是物件（msg={msg or '無'}；"
            f"常見原因是參數錯誤或查無資料）"
        )
    entry = data.get(symbol)
    if not isinstance(entry, dict):
        raise FetchError(
            f"{label}：回應裡沒有 {symbol} 的日線（msg={msg or '無'}）"
        )
    raw_rows = entry.get("qfqday") or entry.get("day")
    if raw_rows is None:
        raise FetchError(f"{label}：{symbol} 的回應缺少 day/qfqday 欄位")
    if not isinstance(raw_rows, list):
        raise FetchError(
            f"{label}：{symbol} 的日線不是陣列（實際 {type(raw_rows).__name__}）"
        )

    out: list[tuple[date, float]] = []
    for row in raw_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        day = _parse_day(row[0])
        if day is None:
            continue
        try:
            close = float(row[2])
        except (TypeError, ValueError):
            continue
        if close != close:  # NaN
            continue
        out.append((day, close))
    return out


def _collect_pages(
    key: str, floor: date | None, ceiling: date, timeout: float
) -> dict[date, float]:
    """往回翻頁抓 `[floor, ceiling]` 的全部收盤價（同日取最後一筆）。"""
    symbol, name = INDEXES[key]
    label = f"指數 {key}（{name}）{_fmt_span(floor, ceiling)}"
    collected: dict[date, float] = {}
    cursor_end = ceiling
    pages = 0

    while True:
        url = _build_url(symbol, floor, cursor_end)
        payload = _get_json(url, timeout, label)
        rows = _extract_rows(payload, symbol, label)
        if not rows:
            if pages == 0:
                raise FetchError(f"{label}：查無日線資料")
            break

        page: dict[date, float] = {}
        earliest: date | None = None
        for day, close in rows:
            if day > cursor_end:
                continue
            if floor is not None and day < floor:
                continue
            page[day] = close  # 同一頁內同日取最後一筆
            if earliest is None or day < earliest:
                earliest = day
        collected.update(page)  # 跨頁萬一重疊，較晚（較舊）那頁覆蓋
        pages += 1

        if earliest is None:
            break  # 這一頁全被區間過濾掉，沒有可前進的日期
        if floor is not None and earliest <= floor:
            break  # 已摸到請求起日
        if len(rows) < MAX_COUNT:
            break  # 回不滿一頁 → 已到該指數的資料起點
        next_end = earliest - timedelta(days=1)
        if next_end >= cursor_end:
            break  # 沒有進展，避免無限迴圈
        cursor_end = next_end
        time.sleep(PAGE_SLEEP_SECONDS)

    if not collected:
        raise FetchError(f"{label}：查無日線資料")
    return collected


def fetch_index_daily(
    key: str, start=None, end=None, *, timeout: float = 20.0
) -> pd.DataFrame:
    """抓指數 `[start, end]`（兩端含）的日線，回傳可直接寫檔的 3 欄表。

    Parameters
    ----------
    key
        `INDEXES` 的 key，大小寫不拘（`"SH000001"` / `"sh000001"`）。
    start, end
        `YYYY-MM-DD` 或 `YYYYMMDD`；`None` 表示該端不限（`end=None` 到今天）。
    timeout
        單次 HTTP 逾時秒數。

    Returns
    -------
    pd.DataFrame
        columns: `Date`（`YYYY-MM-DD` 字串，與 `fetch_range()` 相同慣例）、
        `NAV`（收盤價，4 位小數）、`DailyReturn`（`pct_change()*100` 四捨五入
        4 位，第一列空字串）。日期升冪、同日去重（keep last）。

    Raises
    ------
    FetchError
        代碼不支援、日期格式錯 / start > end、參數錯誤（`data:[]`）、
        查無資料、網路或 JSON 解析失敗。
    """
    code = normalize_key(key)
    floor = _as_date(start, "開始日期")
    ceiling = _as_date(end, "結束日期") or date.today()
    if floor is not None and floor > ceiling:
        raise FetchError(f"指數 {code}：開始日期 {floor} 晚於結束日期 {ceiling}")

    collected = _collect_pages(code, floor, ceiling, timeout)
    days = sorted(collected)
    na_v = pd.Series([float(collected[day]) for day in days], dtype="float")
    returns = (na_v.pct_change() * 100.0).round(4)
    ret_values = returns.astype(object).where(returns.notna(), "")
    if len(ret_values) > 0:
        ret_values.iloc[0] = ""

    return pd.DataFrame(
        {
            "Date": [day.isoformat() for day in days],
            "NAV": na_v.round(4).to_numpy(),
            "DailyReturn": ret_values.to_numpy(),
        }
    )[list(COLUMNS)]
