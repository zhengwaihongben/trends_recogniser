"""累計淨值抓取：東財 pingzhongdata JS（主來源）與 akshare（備援）。

移植自 fund_analyzer `fa/data/nav.py` 的網址與 headers，改抓**累計淨值**
（`Data_ACWorthTrend`），不是單位淨值（`Data_netWorthTrend`）。

為什麼要抓累計淨值
------------------
單位淨值會被分紅打斷（除息日淨值憑空掉一截），趨勢分段會把「分紅除息」誤判成
一段下跌；累計淨值把歷次分紅加回去，同一檔基金的長期序列才是連續的。本專案的
`data/non_labelled/<code>.csv` 一律當成累計淨值使用，欄位契約不變：
`Date,NAV,DailyReturn`（DailyReturn 為百分比數值）。

介面
----
`fetch_cumulative_nav()`  整段歷史（index=Date、欄位 NAV），不做範圍裁切
`cached_nav()`            整段歷史 + `data/.cache` 快取，回傳 `FetchResult`
`clip_range()`            `[start, end]` 與 frame 日期的交集（不足 2 筆 → 空表）
`available_range()`       frame 的頭尾日期（CLI 印「該檔實際區間」用）
`fetch_range()`           走 `cached_nav()` + `clip_range()`，回傳 3 欄 DataFrame
`write_nav_csv()`         utf-8-sig、欄序 `Date,NAV,DailyReturn`
`existing_raw_window()`   讀現有 raw 檔的頭尾日期（CLI 的 --match-existing-window 用）

為什麼要「先抓全歷史，再跟請求區間取交集」
----------------------------------------
基金成立日可能晚於使用者請求的起日（例如 018147 是 2023-03 才成立，使用者卻要
2020-01..2022-02 這段）。舊版 `fetch_range()` 只抓請求區間，區間內 0 筆就丟
`FetchError`，呼叫端只知道「失敗」，不知道「這檔真有的資料在哪裡」。
現在一律先拿全歷史（同一檔只抓一次，之後讀快取），再與請求區間取交集：
交集不足 2 筆就回**空 DataFrame**（不是例外），並在 `attrs` 帶上「該檔實際區間」，
讓 CLI 印出來並建議可用的區間。

快取
----
`data/.cache/<code>_cumulative.csv`（三欄契約與寫檔相同）＋
`data/.cache/<code>_meta.json`（`source` / `fetched_at` / `first` / `last`）。
讀快取**不發任何網路請求**；快取檔缺漏或讀不出來就重抓。
注意：快取只保留 4 位小數（與寫檔契約一致；累計淨值本身通常就是 4 位）。

來源（`source=`）
----------------
`"js"`   只用東財；任何失敗都丟 `FetchError`
`"ak"`   只用 akshare；欄名不符（不是累計淨值）一律報錯，**絕不**默默退回單位淨值
`"auto"` 先 js、失敗才 ak；成功時 `DataFrame.attrs["source_used"]` 標成
         `"eastmoney"` 或 `"akshare"`，呼叫端可據此提示使用者

實作限制：不新增第三方依賴——HTTP 走 `urllib.request`，解析用 `re` + `json`
（pandas 是專案既有依賴）。akshare 只在真的用到時才 import（它載入很慢）。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import dataio

# 東財基金檔案（JS）：同一支檔案同時含單位淨值與累計淨值兩條序列。
EASTMONEY_JS_URL = "https://fund.eastmoney.com/pingzhongdata/{code}.js"
EASTMONEY_REFERER = "https://fund.eastmoney.com/"

# 東財會擋沒有 Referer / 非瀏覽器 UA 的請求，這兩個 header 不能省。
CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": CHROME_UA,
    "Referer": EASTMONEY_REFERER,
    "Accept": "*/*",
}

# 東財的 timestamp 是毫秒 UTC；淨值日期一律以台北時間（UTC+8）切日。
CST = timezone(timedelta(hours=8))

# 累計淨值序列（不是 Data_netWorthTrend！）；非貪婪到第一個 `];` 為止。
_ACWORTH_RE = re.compile(r"Data_ACWorthTrend\s*=\s*(\[.*?\])\s*;", re.DOTALL)
# 基金名稱只用在訊息輸出，抓不到不影響資料。
_NAME_RE = re.compile(r'var\s+fS_name\s*=\s*"([^"]*)"')

# 寫檔欄序（與 dataio 讀檔契約一致）
COLUMNS = ("Date", "NAV", "DailyReturn")

# attrs 的 key：成功抓取時標記實際來源
SOURCE_USED_KEY = "source_used"
SOURCE_JS = "eastmoney"
SOURCE_AK = "akshare"
SOURCE_CHOICES = ("auto", "js", "ak")

# 全歷史快取目錄（`<code>_cumulative.csv` + `<code>_meta.json`）。
# 測試會把這個模組常數指到自己的暫存目錄，所以一律透過 `_cache_paths()` 取用。
CACHE_DIR = dataio.PROJECT_ROOT / "data" / ".cache"
CACHE_CSV_SUFFIX = "_cumulative.csv"
CACHE_META_SUFFIX = "_meta.json"

# meta.json 的鍵（只記呼叫端回報時需要的東西）
META_SOURCE = "source"
META_FETCHED_AT = "fetched_at"
META_FIRST = "first"
META_LAST = "last"

# `fetch_range()` 回傳值的 attrs：CLI 靠這幾個 key 印「請求 / 實際 / 寫入」三行。
# 值一律是 `(date | None, date | None)`，空交集時 written 為 None。
ATTR_REQUESTED = "requested_window"
ATTR_AVAILABLE = "available_window"
ATTR_WRITTEN = "written_window"
ATTR_FROM_CACHE = "from_cache"
ATTR_CLIP_COUNT = "clip_count"

__all__ = [
    "FetchError",
    "FetchResult",
    "EASTMONEY_JS_URL",
    "EASTMONEY_REFERER",
    "CHROME_UA",
    "HEADERS",
    "CST",
    "COLUMNS",
    "SOURCE_USED_KEY",
    "SOURCE_JS",
    "SOURCE_AK",
    "SOURCE_CHOICES",
    "CACHE_DIR",
    "CACHE_CSV_SUFFIX",
    "CACHE_META_SUFFIX",
    "ATTR_REQUESTED",
    "ATTR_AVAILABLE",
    "ATTR_WRITTEN",
    "ATTR_FROM_CACHE",
    "ATTR_CLIP_COUNT",
    "cached_nav",
    "clip_range",
    "available_range",
    "fetch_cumulative_nav",
    "fetch_range",
    "write_nav_csv",
    "existing_raw_window",
    "parse_cumulative_js",
]


class FetchError(Exception):
    """抓取 / 解析 / 裁切失敗。訊息一律繁中、一律含基金代碼與原因。"""


@dataclass(frozen=True)
class FetchResult:
    """一次「全歷史」抓取的結果（`cached_nav()` 的回傳值）。

    Attributes
    ----------
    fund : str
        基金代碼。
    frame : pd.DataFrame
        index=Date（DatetimeIndex，升序、唯一）、欄位 `NAV` 的**全歷史**累計淨值。
        呼叫端請當成唯讀資料使用（dataclass 冷凍不會鎖 DataFrame 本身）。
    source : str | None
        實際來源：`"eastmoney"` / `"akshare"`；讀快取時取自 `_meta.json`。
    first, last : date | None
        該檔實際資料區間的頭尾（空表時為 None）。
    from_cache : bool
        這次是不是直接讀 `data/.cache`（`True` 代表沒有發任何網路請求）。
    """

    fund: str
    frame: pd.DataFrame
    source: str | None
    first: date | None
    last: date | None
    from_cache: bool


def _http_fetch_bytes(url: str, timeout: float = 20.0) -> bytes:
    """真正打網路的唯一接點（測試 monkeypatch 這一層）。

    只讀 bytes、不做錯誤翻譯——狀態碼與連線錯誤由 `_http_get()` 統一翻成
    `FetchError`。
    """
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _http_get(url: str, timeout: float = 20.0) -> str:
    """GET 一個 URL 並回傳解碼後文字。

    HTTP 404 / 連線失敗都翻成 `FetchError`（不含基金代碼，由呼叫端補上）。
    """
    try:
        raw = _http_fetch_bytes(url, timeout)
    except urllib.error.HTTPError as exc:
        raise FetchError(f"{url} 回應 HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise FetchError(f"{url} 連線失敗：{reason}") from None
    return raw.decode("utf-8", "replace")


def _epoch_ms_to_date(value) -> date | None:
    """毫秒 timestamp → 台北時區的日期；解析不出來回 None。"""
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    try:
        return datetime.fromtimestamp(ts / 1000.0, tz=CST).date()
    except (OverflowError, OSError, ValueError):
        return None


def parse_cumulative_js(text: str, fund: str) -> tuple[str | None, list[tuple[date, float]]]:
    """從東財 JS 文字抽出 `(基金名稱, [(日期, 累計淨值), ...])`。

    只認 `Data_ACWorthTrend`（累計淨值）。格式是**陣列陣列** `[[ts, val], ...]`，
    不是物件陣列；`Data_netWorthTrend`（單位淨值）在同一個檔案裡，這裡刻意不看它。

    解析不到 / 不是合法 JSON / 陣列為空 / 一筆有效值都沒有 → `FetchError`。
    """
    matched = _ACWORTH_RE.search(text or "")
    if matched is None:
        raise FetchError(
            f"基金 {fund}：JS 內容解析不到 Data_ACWorthTrend（累計淨值序列）"
        )
    try:
        raw = json.loads(matched.group(1))
    except (ValueError, TypeError) as exc:
        raise FetchError(
            f"基金 {fund}：Data_ACWorthTrend 不是合法 JSON（{exc}）"
        ) from None
    if not isinstance(raw, list):
        raise FetchError(f"基金 {fund}：Data_ACWorthTrend 不是陣列（實際 {type(raw).__name__}）")
    if not raw:
        raise FetchError(f"基金 {fund}：Data_ACWorthTrend 是空陣列（沒有累計淨值）")

    pairs: list[tuple[date, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        day = _epoch_ms_to_date(item[0])
        if day is None:
            continue
        try:
            value = float(item[1])
        except (TypeError, ValueError):
            continue
        pairs.append((day, value))
    if not pairs:
        raise FetchError(
            f"基金 {fund}：Data_ACWorthTrend 有 {len(raw)} 筆但沒有一筆可用（需 [timestamp, 數值]）"
        )

    name_match = _NAME_RE.search(text)
    name = name_match.group(1).strip() if name_match else None
    return name or None, pairs


def _frame_from_pairs(pairs: list[tuple[date, float]]) -> pd.DataFrame:
    """`[(日期, 值)]` → index=Date、欄位 NAV 的 DataFrame（同日取最後、升序）。"""
    index = pd.DatetimeIndex(pd.to_datetime([day for day, _ in pairs]), name="Date")
    frame = pd.DataFrame({"NAV": [value for _, value in pairs]}, index=index)
    frame["NAV"] = pd.to_numeric(frame["NAV"], errors="coerce")
    frame = frame.dropna(subset=["NAV"])
    # 同日重複（東財偶有補值列）取最後一筆，再按日期升序
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame[["NAV"]]


def _fetch_js_frame(fund: str, timeout: float) -> tuple[str | None, pd.DataFrame]:
    """東財 JS → 累計淨值 DataFrame（網路 / 解析錯誤都翻成含代碼的 FetchError）。"""
    url = EASTMONEY_JS_URL.format(code=fund)
    try:
        text = _http_get(url, timeout)
    except FetchError as exc:
        raise FetchError(f"基金 {fund} 抓取累計淨值失敗（東財）：{exc}") from None
    name, pairs = parse_cumulative_js(text, fund)
    return name, _frame_from_pairs(pairs)


def _short_error(exc: BaseException, limit: int = 160) -> str:
    """把例外縮成一行：akshare 的 JS 解析錯誤會夾帶整頁 HTML，不截短會洗版。"""
    text = " ".join(str(exc).split())
    if len(text) > limit:
        text = text[:limit] + "…"
    return f"{type(exc).__name__}: {text}"


def _akshare_raw_frame(fund: str) -> pd.DataFrame:
    """akshare 的累計淨值原始表（唯一的 akshare 接點，方便離線測試替換）。"""
    try:
        import akshare as ak  # noqa: PLC0415 - 載入很慢，只在真的要用時才 import
    except Exception as exc:  # noqa: BLE001 - 任何載入錯誤都算「這條路不可用」
        raise FetchError(
            f"基金 {fund}：無法匯入 akshare（{_short_error(exc)}）"
        ) from None
    try:
        return ak.fund_open_fund_info_em(symbol=str(fund), indicator="累计净值走势")
    except Exception as exc:  # noqa: BLE001 - 對方 API 變化很多，一律翻成繁中
        raise FetchError(
            f"基金 {fund}：akshare 抓取累計淨值失敗（{_short_error(exc)}）"
        ) from None


def _frame_from_akshare(raw, fund: str) -> tuple[str | None, pd.DataFrame]:
    """akshare 表 → 累計淨值 DataFrame；欄名不符就報錯（不退單位淨值）。"""
    if raw is None or len(raw) == 0 or not hasattr(raw, "columns"):
        raise FetchError(f"基金 {fund}：akshare 回傳空表（累计净值走势）")
    columns = {str(col).strip(): col for col in raw.columns}
    date_col = columns.get("净值日期")
    value_col = columns.get("累计净值")
    if value_col is None or date_col is None:
        raise FetchError(
            f"基金 {fund}：akshare 回傳欄位 {list(raw.columns)} 不是累計淨值"
            "（找不到「净值日期」與「累计净值」）；不允許用單位淨值代替"
        )
    dates = pd.to_datetime(raw[date_col], errors="coerce")
    values = pd.to_numeric(raw[value_col], errors="coerce")
    keep = dates.notna() & values.notna()
    if not bool(keep.any()):
        raise FetchError(f"基金 {fund}：akshare 的累计净值欄位沒有任何有效數值")
    pairs = [
        (pd.Timestamp(day).date(), float(value))
        for day, value in zip(dates[keep], values[keep])
    ]
    return None, _frame_from_pairs(pairs)


def _fetch_ak_frame(fund: str, timeout: float) -> tuple[str | None, pd.DataFrame]:
    """akshare → 累計淨值 DataFrame（`timeout` 保留給介面一致，akshare 不吃）。"""
    del timeout  # akshare 沒有逾時參數；保留參數只為與 js 分支簽名一致
    return _frame_from_akshare(_akshare_raw_frame(fund), fund)


def _check_source(code: str, source: str | None) -> str:
    """正規化來源字串；不合法就丟 `FetchError`（含代碼與可用選項）。"""
    mode = (source or "auto").strip().lower()
    if mode not in SOURCE_CHOICES:
        raise FetchError(
            f"基金 {code}：未知的來源 {source!r}（可用 {' / '.join(SOURCE_CHOICES)}）"
        )
    return mode


def fetch_cumulative_nav(
    fund: str, *, source: str = "auto", timeout: float = 20.0
) -> pd.DataFrame:
    """抓整段累計淨值歷史，**不做**任何範圍裁切。

    Parameters
    ----------
    fund
        基金代碼（純數字，例如 `"000369"`）。
    source
        `"js"` 只用東財、`"ak"` 只用 akshare、`"auto"` 先 js 失敗才 ak。
    timeout
        js 的 HTTP 逾時秒數。

    Returns
    -------
    pd.DataFrame
        index: `Date`（DatetimeIndex，升序、唯一）
        columns: `NAV`（float，累計淨值）
        attrs: `source_used`（`"eastmoney"` / `"akshare"`）、`fund_name`

    Raises
    ------
    FetchError
        HTTP 404 / 連線失敗 / 解析不到 `Data_ACWorthTrend` / 陣列為空 / 來源不合法。
    """
    code = str(fund).strip()
    if not code:
        raise FetchError("基金代碼不可為空")
    mode = _check_source(code, source)

    js_error: FetchError | None = None
    if mode in {"js", "auto"}:
        try:
            name, frame = _fetch_js_frame(code, timeout)
        except FetchError as exc:
            if mode == "js":
                raise
            js_error = exc
        else:
            frame.attrs[SOURCE_USED_KEY] = SOURCE_JS
            frame.attrs["fund_name"] = name
            return frame

    try:
        name, frame = _fetch_ak_frame(code, timeout)
    except FetchError as exc:
        if mode == "ak" or js_error is None:
            raise
        raise FetchError(
            f"{js_error}；akshare：{exc}"
        ) from None
    frame.attrs[SOURCE_USED_KEY] = SOURCE_AK
    frame.attrs["fund_name"] = name
    return frame


def _as_timestamp(value, name: str) -> pd.Timestamp | None:
    """把 start / end 正規化成 naive Timestamp；None / 空白回 None。"""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        raise FetchError(f"{name}格式錯誤：{value!r}（要 YYYY-MM-DD，例如 2024-01-01）") from None
    if pd.isna(stamp):
        raise FetchError(f"{name}不是有效日期：{value!r}")
    return stamp.normalize()


# ------------------------------------------------- 全歷史表 / 區間交集的小工具
def _empty_nav_frame() -> pd.DataFrame:
    """空的全歷史表（index=Date、欄位 NAV）；dtype 先定好，後續運算不會炸。"""
    return pd.DataFrame(
        {"NAV": pd.Series(dtype="float")},
        index=pd.DatetimeIndex([], name="Date"),
    )


def _dates_as_series(frame: pd.DataFrame) -> pd.Series:
    """frame 的日期（與 frame 同 index、正規化到日），解析不出來的留 NaT。

    支援兩種形狀：index 是 DatetimeIndex（`cached_nav()` 的 frame），
    或是有 `Date` 欄的表（`fetch_range()` 的回傳值）。兩者都不是就丟
    `FetchError`——避免拿 RangeIndex 的整數被當成 1970 年的 timestamp 亂比。
    """
    if "Date" in frame.columns:
        raw = frame["Date"]
    elif isinstance(frame.index, pd.DatetimeIndex):
        raw = pd.Series(pd.DatetimeIndex(frame.index), index=frame.index, name="Date")
    else:
        raise FetchError(
            "需要 Date 索引或 Date 欄的 DataFrame"
            f"（實際 index={type(frame.index).__name__}、欄位={list(frame.columns)}）"
        )
    return pd.to_datetime(raw, errors="coerce").dt.normalize()


def _intersect_window(frame: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """`[lo, hi]`（兩端含、可為 None）與 frame 日期的**真實交集**，可能是 0 / 1 筆。"""
    if frame is None or len(frame) == 0:
        return _empty_nav_frame()
    dates = _dates_as_series(frame)
    keep = dates.notna()
    if lo is not None:
        keep &= dates >= lo
    if hi is not None:
        keep &= dates <= hi
    return frame[keep.to_numpy()]


def clip_range(frame: pd.DataFrame, start, end) -> pd.DataFrame:
    """取 `[start, end]`（兩端含當日）與 frame 日期的交集，欄位與 frame 相同。

    `start` / `end` 可以給 None（表示該端不限）。交集不足 2 筆（含 0 筆）時
    回**空 DataFrame**，不丟例外——「這段時間沒有資料」必須跟「抓取失敗」分開。
    真實交集筆數（可能 1）放在 `attrs[ATTR_CLIP_COUNT]`，呼叫端可據此回報。

    參數本身不合法（日期格式錯、start > end）仍丟 `FetchError`。
    """
    lo = _as_timestamp(start, "開始日期")
    hi = _as_timestamp(end, "結束日期")
    if lo is not None and hi is not None and lo > hi:
        raise FetchError(f"開始日期 {lo.date()} 晚於結束日期 {hi.date()}")
    hit = _intersect_window(frame, lo, hi)
    out = hit.copy() if len(hit) >= 2 else frame.iloc[0:0].copy()
    out.attrs[ATTR_CLIP_COUNT] = int(len(hit))
    return out


def available_range(frame: pd.DataFrame) -> tuple[date, date] | None:
    """frame 的頭尾日期 `(first, last)`；空表 / 沒有可用日期回 None。"""
    if frame is None or len(frame) == 0:
        return None
    dates = _dates_as_series(frame).dropna()
    if len(dates) == 0:
        return None
    return dates.min().date(), dates.max().date()


# --------------------------------------------------- 3 欄寫檔表 ↔ 全歷史表互轉
def _empty_rows_frame() -> pd.DataFrame:
    """空的 3 欄表（欄位與欄序都跟寫檔契約一致）。"""
    return pd.DataFrame(
        {
            "Date": pd.Series(dtype="object"),
            "NAV": pd.Series(dtype="float"),
            "DailyReturn": pd.Series(dtype="object"),
        }
    )[list(COLUMNS)]


def _rows_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """全歷史表（index=Date）→ 可直接寫檔的 3 欄表。

    NAV 與 DailyReturn 都四捨五入到 4 位；第一列沒有前一日可算，留空字串
    （與既有 raw 檔一致的「無報酬」表示）。空表回空表，不丟例外。
    """
    if frame is None or len(frame) == 0:
        return _empty_rows_frame()
    na_v = frame["NAV"].astype(float)
    returns = (na_v.pct_change() * 100.0).round(4)
    # 用 object 欄位放字串，避免 pandas 對 float 欄位塞字串的 dtype 警告。
    ret_values = returns.astype(object).where(returns.notna(), "")
    ret_values.iloc[0] = ""
    return pd.DataFrame(
        {
            "Date": pd.DatetimeIndex(frame.index).strftime("%Y-%m-%d"),
            "NAV": na_v.round(4).to_numpy(),
            "DailyReturn": ret_values.to_numpy(),
        }
    )[list(COLUMNS)]


def _frame_from_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """3 欄淨值表 → index=Date、欄位 NAV 的表；一筆都讀不出來就回空表。"""
    if rows is None or len(rows) == 0:
        return _empty_nav_frame()
    names = {str(col).strip() for col in rows.columns}
    if not {"Date", "NAV"} <= names:
        return _empty_nav_frame()
    dates = pd.to_datetime(rows["Date"], errors="coerce")
    values = pd.to_numeric(rows["NAV"], errors="coerce")
    keep = dates.notna() & values.notna()
    pairs = [
        (pd.Timestamp(day).date(), float(value))
        for day, value in zip(dates[keep], values[keep])
    ]
    if not pairs:
        return _empty_nav_frame()
    return _frame_from_pairs(pairs)


# ------------------------------------------------------------------ 全歷史快取
def _cache_paths(fund: str, cache_dir: Path | str | None = None) -> tuple[Path, Path]:
    """回傳 `(csv 路徑, meta 路徑)`；`cache_dir` 不給時用模組常數 `CACHE_DIR`。"""
    base = Path(cache_dir) if cache_dir is not None else Path(CACHE_DIR)
    return base / f"{fund}{CACHE_CSV_SUFFIX}", base / f"{fund}{CACHE_META_SUFFIX}"


def _read_cache(fund: str, cache_dir: Path | str | None = None) -> FetchResult | None:
    """讀快取（**完全不發網路請求**）。

    檔案缺漏、CSV 讀不出來、meta 不是合法 JSON、表是空的 → 一律回 None，
    讓呼叫端改成重抓；不會為了「修好快取」偷偷打任何請求。
    """
    csv_path, meta_path = _cache_paths(fund, cache_dir)
    try:
        rows = pd.read_csv(csv_path, encoding="utf-8-sig")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # ValueError 已涵蓋 UnicodeDecodeError / EmptyDataError / JSON 解析錯誤
        return None
    if not isinstance(meta, dict):
        return None
    frame = _frame_from_rows(rows)
    if len(frame) == 0:
        return None
    source = meta.get(META_SOURCE)
    return FetchResult(
        fund=fund,
        frame=frame,
        source=str(source) if source else None,
        first=frame.index[0].date(),
        last=frame.index[-1].date(),
        from_cache=True,
    )


def _write_cache(result: FetchResult, cache_dir: Path | str | None = None) -> None:
    """把全歷史寫進快取（3 欄 CSV + meta.json）。

    快取只是加速：寫不進去（權限、磁碟滿）不算抓取失敗，安靜跳過。
    """
    csv_path, meta_path = _cache_paths(result.fund, cache_dir)
    try:
        write_nav_csv(_rows_from_frame(result.frame), csv_path)
        meta = {
            META_SOURCE: result.source,
            META_FETCHED_AT: datetime.now(timezone.utc).isoformat(timespec="seconds"),
            META_FIRST: result.first.isoformat() if result.first else None,
            META_LAST: result.last.isoformat() if result.last else None,
        }
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except (OSError, FetchError):
        return


def _cache_age_days(fund: str, cache_dir: Path | str | None = None) -> float | None:
    """快取檔多久沒更新（天）；檔案不存在或讀不到 → ``None``。"""
    csv_path, _meta_path = _cache_paths(fund, cache_dir)
    try:
        stamp = csv_path.stat().st_mtime
    except OSError:
        return None
    now = datetime.now(timezone.utc).timestamp()
    return max(0.0, (now - float(stamp)) / 86400.0)


def _cache_stale(
    fund: str,
    cached: FetchResult,
    cache_dir: Path | str | None = None,
    *,
    want_last=None,
    cfg: dict | None = None,
) -> bool:
    """快取是否該重抓（review #10b：舊版快取**永不過期**）。

    兩個條件任一成立就重抓：
    - 這次要的末日比快取裡的最後一天還新（有新的交易日可抓）；
    - 快取檔（CSV mtime）超過 ``[fetch].cache_max_age_days`` 天（預設 7）。
      ``<= 0`` 表示關掉年齡檢查（只靠「要更新的日期」判斷）。
    """
    try:
        max_days = float(
            dataio.cfg_get(cfg, "fetch", "cache_max_age_days", default=7)
        )
    except (TypeError, ValueError):
        max_days = 7.0
    if max_days > 0:
        age = _cache_age_days(fund, cache_dir)
        if age is None or age > max_days:
            return True
    if want_last is not None:
        want = _as_timestamp(want_last, "結束日期")
        if want is not None and cached.last is not None and want.date() > cached.last:
            return True
    return False


def cached_nav(
    fund: str,
    *,
    source: str = "auto",
    timeout: float = 20.0,
    refresh: bool = False,
    cache_dir: Path | str | None = None,
    want_last=None,
    cfg: dict | None = None,
) -> FetchResult:
    """抓（或讀快取）該檔**全歷史**累計淨值，回傳 `FetchResult`。

    Parameters
    ----------
    fund
        基金代碼（純數字，例如 `"018147"`）。
    source
        `"js"` / `"ak"` / `"auto"`，語意同 `fetch_cumulative_nav()`。
    timeout
        js 的 HTTP 逾時秒數。
    refresh
        `True` 時**無視**現有快取、一定重抓（抓完覆寫快取）。重抓失敗就直接
        丟 `FetchError`，不會退回舊快取。
    cache_dir
        快取目錄；預設 `data/.cache`。測試用參數，正常呼叫不必給。
    want_last
        這次真正需要的末日（`date` / 字串）。快取最後一天比它舊就重抓，
        避免「快取到昨天為止，今天要的窗口永遠少最後一天」（review #10b）。
    cfg
        設定 dict（讀 ``[fetch].cache_max_age_days``；``None`` ＝現讀 config.toml）。

    備註：快取**不分來源**——命中時 `source` 欄回的是「當初抓下這份資料的來源」，
    不會因為這次指定別的 `source` 就重抓；真的要換來源請加 `refresh=True`。
    快取也不是永久的：超過 ``[fetch].cache_max_age_days``（預設 7）天、
    或本次要的日期比快取新，就會重抓。

    Returns
    -------
    FetchResult
        `frame` 是全歷史（index=Date、欄位 NAV）；`from_cache=True` 代表這次
        沒有發任何網路請求。`source` / `first` / `last` 供呼叫端回報使用。

    Raises
    ------
    FetchError
        代碼為空、來源不合法、網路 / 解析失敗、抓到的表是空的。
        **快取讀不出來不算失敗**——會改成重抓。
    """
    code = str(fund).strip()
    if not code:
        raise FetchError("基金代碼不可為空")
    # 先把來源驗好：命中快取時就不會再經過 fetch_cumulative_nav() 的檢查
    mode = _check_source(code, source)

    if not refresh:
        cached = _read_cache(code, cache_dir)
        if cached is not None and not _cache_stale(
            code, cached, cache_dir, want_last=want_last, cfg=cfg
        ):
            return cached

    frame = fetch_cumulative_nav(code, source=mode, timeout=timeout)
    if len(frame) == 0:
        raise FetchError(f"基金 {code}：抓到的累計淨值表是空的")
    result = FetchResult(
        fund=code,
        frame=frame,
        source=frame.attrs.get(SOURCE_USED_KEY),
        first=frame.index[0].date(),
        last=frame.index[-1].date(),
        from_cache=False,
    )
    _write_cache(result, cache_dir)
    return result


def fetch_range(
    fund: str,
    start,
    end,
    *,
    source: str = "auto",
    timeout: float = 20.0,
    refresh: bool = False,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """抓 `[start, end]`（兩端含當日）的累計淨值，回傳可直接寫檔的 3 欄表。

    內部一律先 `cached_nav()` 拿**全歷史**、再 `clip_range()` 與請求區間取交集
    （見模組說明）。`start` / `end` 給 None 表示該端不限，兩個都 None 就是
    全歷史（`scripts/fetch_nav.py --full` 用）。

    Returns
    -------
    pd.DataFrame
        columns: `Date`（`YYYY-MM-DD` 字串）、`NAV`（累計淨值，4 位小數）、
        `DailyReturn`（`NAV.pct_change()*100` 四捨五入 4 位，第一列為空字串）。
        區間內不足 2 筆時回**空 DataFrame**（`len(frame) == 0`）。
        attrs: `source_used`、`fund_name`、`requested_window`、`available_window`、
        `written_window`、`from_cache`、`clip_count`（CLI 印訊息用）。

    Raises
    ------
    FetchError
        只有參數錯（日期格式 / start > end / 來源不合法）與網路 / 解析錯誤才丟；
        「這段時間沒有該檔的資料」不是錯誤，回空表。
    """
    code = str(fund).strip()
    if not code:
        raise FetchError("基金代碼不可為空")
    lo = _as_timestamp(start, "開始日期")
    hi = _as_timestamp(end, "結束日期")
    if lo is not None and hi is not None and lo > hi:
        raise FetchError(f"基金 {code}：開始日期 {lo.date()} 晚於結束日期 {hi.date()}")

    result = cached_nav(
        code,
        source=source,
        timeout=timeout,
        refresh=refresh,
        cache_dir=cache_dir,
        want_last=None if hi is None else hi.date(),
    )
    full = result.frame
    window = clip_range(full, lo, hi)

    out = _rows_from_frame(window)
    out.attrs[SOURCE_USED_KEY] = result.source
    out.attrs["fund_name"] = full.attrs.get("fund_name")
    out.attrs[ATTR_REQUESTED] = (
        lo.date() if lo is not None else None,
        hi.date() if hi is not None else None,
    )
    out.attrs[ATTR_AVAILABLE] = (result.first, result.last) if len(full) else None
    out.attrs[ATTR_WRITTEN] = available_range(window)
    out.attrs[ATTR_CLIP_COUNT] = int(window.attrs.get(ATTR_CLIP_COUNT, len(window)))
    out.attrs[ATTR_FROM_CACHE] = bool(result.from_cache)
    return out


def write_nav_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """把 3 欄淨值表寫成 CSV（`utf-8-sig`，欄序 `Date,NAV,DailyReturn`）。

    父目錄不存在時會建出來；欄位缺漏 / Date 解析不出來 / NAV 有缺值都丟
    `FetchError`（不寫半個檔）。
    """
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    missing = [name for name in COLUMNS if name not in df.columns]
    if missing:
        raise FetchError(
            f"寫入 {target} 失敗：缺少欄位 {missing}（實際欄位 {list(df.columns)}）"
        )

    dates = pd.to_datetime(df["Date"], errors="coerce")
    # 空表不寫：寫出去只剩表頭，會把呼叫端既有資料無聲清空（也讓上游誤判成功）。
    if len(df) == 0:
        raise FetchError(f"拒絕寫入 {target}：沒有任何資料列（0 筆）")
    if bool(dates.isna().any()):
        raise FetchError(
            f"寫入 {target} 失敗：Date 欄有 {int(dates.isna().sum())} 筆無法解析的日期"
        )
    nav = pd.to_numeric(df["NAV"], errors="coerce")
    if bool(nav.isna().any()):
        raise FetchError(
            f"寫入 {target} 失敗：NAV 欄有 {int(nav.isna().sum())} 筆缺值"
        )

    returns = df["DailyReturn"].astype(object)
    returns = returns.where(pd.notna(returns), "")
    out = pd.DataFrame(
        {
            "Date": dates.dt.strftime("%Y-%m-%d"),
            "NAV": nav,
            "DailyReturn": returns,
        }
    )
    out.to_csv(target, index=False, encoding="utf-8-sig")
    return target


def existing_raw_window(
    fund: str,
    raw_dir: Path | str | None = None,
    cfg: dict | None = None,
) -> tuple[date, date] | None:
    """讀 `data/non_labelled` 現有檔的頭尾日期；沒有檔 / 讀不到回 None。

    給 `scripts/fetch_nav.py --match-existing-window` 用：把現有資料重抓成累計
    淨值時，窗口要跟原本一致，否則 gold 標注與 prelabel 的視窗會對不上。
    """
    path = dataio.raw_csv_path(fund, raw_dir, cfg)
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    date_col = next(
        (col for col in frame.columns if str(col).strip().lower() == "date"), None
    )
    if date_col is None or len(frame) == 0:
        return None
    dates = pd.to_datetime(frame[date_col], errors="coerce").dropna()
    if len(dates) == 0:
        return None
    return dates.min().date(), dates.max().date()
