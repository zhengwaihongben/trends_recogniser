"""個股全歷史抓取、窗口規劃與抓取記錄（重用 fetch_index / fetch_us，不重寫抓取）。

模組說明
--------
`fetch_index.fetch_stock_daily()`（A 股／港股，騰訊 fqkline）與
`fetch_us.fetch_us_daily()`（美股，Yahoo chart API）都已提供單次抓取（hfq
預設、負價防護、區間裁切），但每次呼叫都即時連網、也無法知道「哪支股票抓過哪
一段、存到哪個檔」。這一層只加三件事：

1. 全歷史快取：`data/.cache/stock/<code>_<adjust>.csv` + `_meta.json`；
   快取新鮮（`last` 不早於今天 − 5 個日曆日）就不連網。
2. 窗口規劃：全歷史切成不重疊的 20–30 個月窗口。
3. 抓取記錄：`data/stock_record.csv`，欄序固定，同一
   `(code, adjust, start, end)` 覆寫該列、其餘列不動。

三個市場
--------
專案代碼：A 股 `SH600519`、港股 `HK00700`、**美股 `US.AAPL`**（`US.` + 代碼）。
分流靠 `fetch_us.is_us_symbol()`：美股走 `fetch_us`（`source="yahoo"`），
其餘照舊走 `fetch_index`（`source="tencent"`）。快取命名、記錄格式、窗口規劃、
裁切行為對三個市場完全一致（美股快取是 `data/.cache/stock/US.AAPL_hfq.csv`），
只有 `source` 欄與實際端點不同。`normalize_code()` 是三個市場共用的入口，
`file_code()` 給檔名用（去掉市場前綴）。

DataFrame 一律是寫檔契約：`Date`（YYYY-MM-DD 字串）、`NAV`、`DailyReturn`
（百分比、第一列空字串），所以 `fetch.write_nav_csv()` 可以直接寫。
`DailyReturn` 由該切片自己的序列重算（窗口第一列是空字串，不沿用窗口外的前一日）。

`fetch_index._http_bytes(url, timeout)` 與 `fetch_us._http_bytes(url, timeout)` 是
唯二連網接點，測試 monkeypatch 這兩層即可完全離線。
"""

from __future__ import annotations

import calendar
import csv
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import dataio, fetch, fetch_index, fetch_us

TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q={symbol}"
NAME_FIELD_INDEX = 1
NAME_TIMEOUT = 10.0
SOURCE_TENCENT = "tencent"
SOURCE_YAHOO = fetch_us.SOURCE_YAHOO
FRESH_DAYS = 5

# 專案代碼裡的美股前綴（`US.AAPL`）；其餘前綴照 `fetch_index` 的規矩。
US_PREFIX = fetch_us.US_PREFIX
# 復權方式的聯集：美股多了 `none`（不復權），A 股／港股只有 qfq / hfq。
ADJUSTS = tuple(dict.fromkeys(fetch_index.ADJUSTS + fetch_us.ADJUSTS))

STOCK_CACHE_DIR = dataio.PROJECT_ROOT / "data" / ".cache" / "stock"
RECORD_PATH = dataio.PROJECT_ROOT / "data" / "stock_record.csv"
RECORD_COLUMNS = (
    "code",
    "name",
    "adjust",
    "start",
    "end",
    "rows",
    "first_date",
    "last_date",
    "source",
    "file",
    "fetched_at",
)

META_CODE = "code"
META_ADJUST = "adjust"
META_FIRST = "first"
META_LAST = "last"
META_ROWS = "rows"
META_FETCHED_AT = "fetched_at"
META_SOURCE = "source"
META_NAME = "name"

__all__ = [
    "TENCENT_QUOTE_URL",
    "SOURCE_TENCENT",
    "SOURCE_YAHOO",
    "US_PREFIX",
    "ADJUSTS",
    "FRESH_DAYS",
    "STOCK_CACHE_DIR",
    "RECORD_PATH",
    "RECORD_COLUMNS",
    "StockError",
    "StockRecord",
    "StockHistory",
    "FetchResult",
    "normalize_code",
    "market_of",
    "file_code",
    "source_for",
    "fetch_daily",
    "stock_name",
    "full_history",
    "get_range",
    "plan_windows",
    "record_path",
    "append_records",
    "read_records",
    "fetch_and_record",
]


class StockError(fetch.FetchError):
    """本模組錯誤型別（`FetchError` 子類，既有 except 照樣接得住）。"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class StockRecord:
    """`data/stock_record.csv` 的一列。"""

    code: str
    name: str = ""
    adjust: str = "hfq"
    start: date | None = None
    end: date | None = None
    rows: int = 0
    first_date: date | None = None
    last_date: date | None = None
    source: str = SOURCE_TENCENT
    file: str = ""
    fetched_at: str = field(default_factory=_now_iso)


@dataclass
class StockHistory:
    """`full_history()` 的回傳值。"""

    code: str
    adjust: str
    frame: pd.DataFrame
    source: str
    first: date | None
    last: date | None
    rows: int
    from_cache: bool
    fetched_at: str
    name: str = ""


FetchResult = StockHistory


def _check_adjust(adjust: str, market: str = "cn") -> str:
    """正規化復權方式；不合法丟 `StockError`（美股多一個 `none`）。"""
    allowed = fetch_us.ADJUSTS if market == "us" else fetch_index.ADJUSTS
    mode = str(adjust).strip().lower()
    if mode not in allowed:
        raise StockError(
            f"不支援的復權方式 {adjust!r}（可用 {' / '.join(allowed)}）"
        )
    return mode


def market_of(code) -> str:
    """專案代碼 → 市場代號：美股 `"us"`，其餘（A 股／港股）`"cn"`。"""
    return "us" if str(code).strip().upper().startswith(US_PREFIX) else "cn"


def normalize_code(code) -> str:
    """三個市場共用的代碼正規化：`"600519"` → `"SH600519"`、`"aapl"` → `"US.AAPL"`。

    美股（`fetch_us.is_us_symbol()` 為真）走 `fetch_us.normalize_us_symbol()` 再
    加 `US.` 前綴；其餘交給 `fetch_index.normalize_stock_key()`。格式不合法丟
    `FetchError`（`StockError` 的父類，呼叫端既有 except 都接得住）。
    """
    raw = str(code).strip()
    if fetch_us.is_us_symbol(raw):
        return f"{US_PREFIX}{fetch_us.normalize_us_symbol(raw)}"
    return fetch_index.normalize_stock_key(raw)


def _symbol_of(key: str) -> str:
    """專案代碼 → 該市場的裸代碼：`"US.AAPL"` → `"AAPL"`、`"SH600519"` → `"SH600519"`。"""
    return key[len(US_PREFIX):] if market_of(key) == "us" else key


def file_code(key: str) -> str:
    """專案代碼 → 檔名用的代碼：`"US.AAPL"` → `"AAPL"`、`"SH600519"` → `"600519"`。"""
    normalized = normalize_code(key)
    if market_of(normalized) == "us":
        return normalized[len(US_PREFIX):]
    return normalized[2:]


def source_for(code) -> str:
    """專案代碼 → `data/stock_record.csv` 的 `source` 欄（美股 `yahoo`）。"""
    return SOURCE_YAHOO if market_of(normalize_code(code)) == "us" else SOURCE_TENCENT


def fetch_daily(code, *, start=None, end=None, adjust: str = "hfq") -> pd.DataFrame:
    """按市場分流抓 `[start, end]`：美股 → `fetch_us`，其餘 → `fetch_index`。

    回傳一律經過 `_clean_frame()`（日期升冪、同日取最後、NAV>0、DailyReturn
    重算），所以呼叫端拿到的一定是寫檔契約的 3 欄表。
    """
    key = normalize_code(code)
    market = market_of(key)
    mode = _check_adjust(adjust, market)
    if market == "us":
        frame = fetch_us.fetch_us_daily(
            _symbol_of(key), start=start, end=end, adjust=mode
        )
    else:
        frame = fetch_index.fetch_stock_daily(
            key, start=start, end=end, adjust=mode
        )
    return _clean_frame(frame)


def _as_date(value, name: str) -> date | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return dataio.as_day(value)
    except (TypeError, ValueError):
        raise StockError(
            f"{name}格式錯誤：{value!r}（要 YYYY-MM-DD，例如 2024-01-01）"
        ) from None


def _parse_day(value) -> date | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return dataio.as_day(value)
    except (TypeError, ValueError):
        return None


def _iso(value: date | None) -> str:
    return value.isoformat() if value is not None else ""


def _stale_cutoff() -> date:
    return date.today() - timedelta(days=FRESH_DAYS)


def _span(first, last) -> str:
    lo = first.isoformat() if first is not None else "不限"
    hi = last.isoformat() if last is not None else "不限"
    return f"{lo}..{hi}"


def _decode_quote(raw: bytes) -> str:
    for encoding in ("gbk", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _parse_quote_name(text: str) -> str:
    for chunk in str(text or "").splitlines():
        chunk = chunk.strip()
        if not chunk.startswith("v_"):
            continue
        _head, sep, tail = chunk.partition("=")
        if not sep:
            continue
        payload = tail.strip().strip(";").strip()
        if len(payload) >= 2 and payload[0] == payload[-1] == '"':
            payload = payload[1:-1]
        fields = payload.split("~")
        if len(fields) > NAME_FIELD_INDEX:
            return fields[NAME_FIELD_INDEX].strip()
    return ""


def _tencent_stock_name(code: str, timeout: float) -> str:
    """A 股／港股中文名（`v_sh600519="1~贵州茅台~..."` 取第 2 欄）。"""
    try:
        symbol = fetch_index.stock_symbol(code)
    except fetch.FetchError:
        return ""
    try:
        raw = fetch_index._http_bytes(
            TENCENT_QUOTE_URL.format(symbol=symbol), timeout
        )
    except Exception:  # noqa: BLE001 - 名稱只是裝飾，任何失敗都吞掉
        return ""
    text = _decode_quote(raw) if isinstance(raw, bytes) else str(raw or "")
    return _parse_quote_name(text)


def stock_name(code: str, *, timeout: float = NAME_TIMEOUT) -> str:
    """抓中文名：A 股／港股走騰訊行情、美股走東方財富；失敗回 ""，不拋錯。"""
    try:
        key = normalize_code(code)
    except fetch.FetchError:
        return ""
    if market_of(key) == "us":
        return fetch_us.us_name(_symbol_of(key), timeout=timeout)
    return _tencent_stock_name(key, timeout)


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.Series(dtype="object"),
            "NAV": pd.Series(dtype="float"),
            "DailyReturn": pd.Series(dtype="object"),
        }
    )[list(fetch.COLUMNS)]


def _clean_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    """任何 3 欄表 → 日期升冪、同日取最後、NAV>0、DailyReturn 重算。"""
    if frame is None or len(frame) == 0:
        return _empty_frame()
    if "Date" not in frame.columns or "NAV" not in frame.columns:
        return _empty_frame()
    dates = pd.to_datetime(frame["Date"], errors="coerce")
    values = pd.to_numeric(frame["NAV"], errors="coerce")
    collected: dict[date, float] = {}
    for day, value in zip(dates, values):
        if pd.isna(day) or pd.isna(value):
            continue
        price = float(value)
        if price <= 0:
            continue
        collected[pd.Timestamp(day).date()] = price
    if not collected:
        return _empty_frame()
    # 沿用 fetch_index._nav_frame()：NAV 4 位小數、DailyReturn=pct_change*100、
    # 第一列空字串——就是寫檔契約的唯一定義，不在這裡另寫一份。
    return fetch_index._nav_frame(collected)


def _clip(frame: pd.DataFrame, lo: date | None, hi: date | None) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return _empty_frame()
    dates = pd.to_datetime(frame["Date"], errors="coerce")
    keep = dates.notna()
    if lo is not None:
        keep &= dates >= pd.Timestamp(lo)
    if hi is not None:
        keep &= dates <= pd.Timestamp(hi)
    return _clean_frame(frame[keep.to_numpy()])


def _cache_paths(code: str, adjust: str, cache_dir=None) -> tuple[Path, Path]:
    base = Path(cache_dir) if cache_dir is not None else Path(STOCK_CACHE_DIR)
    stem = f"{code}_{adjust}"
    return base / f"{stem}.csv", base / f"{stem}_meta.json"


def _read_stock_cache(code: str, adjust: str, cache_dir=None) -> StockHistory | None:
    """讀快取（不發任何網路請求）；缺檔 / 壞檔 / 過期回 None。"""
    csv_path, meta_path = _cache_paths(code, adjust, cache_dir)
    if not csv_path.exists() or not meta_path.exists():
        return None
    try:
        rows = pd.read_csv(csv_path, encoding="utf-8-sig")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    frame = _clean_frame(rows)
    if len(frame) == 0:
        return None
    last = _parse_day(meta.get(META_LAST)) or dataio.as_day(
        str(frame["Date"].iloc[-1])
    )
    if last < _stale_cutoff():
        return None
    first = _parse_day(meta.get(META_FIRST)) or dataio.as_day(
        str(frame["Date"].iloc[0])
    )
    source = meta.get(META_SOURCE)
    return StockHistory(
        code=code,
        adjust=adjust,
        frame=frame,
        source=str(source) if source else source_for(code),
        first=first,
        last=last,
        rows=len(frame),
        from_cache=True,
        fetched_at=str(meta.get(META_FETCHED_AT) or ""),
        name=str(meta.get(META_NAME) or ""),
    )


def _write_stock_cache(result: StockHistory, cache_dir=None) -> None:
    """寫快取（3 欄 CSV + meta.json）；寫不進去不算抓取失敗。"""
    csv_path, meta_path = _cache_paths(result.code, result.adjust, cache_dir)
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fetch.write_nav_csv(result.frame, csv_path)
        meta = {
            META_CODE: result.code,
            META_ADJUST: result.adjust,
            META_FIRST: _iso(result.first),
            META_LAST: _iso(result.last),
            META_ROWS: int(result.rows),
            META_FETCHED_AT: result.fetched_at,
            META_SOURCE: result.source,
            META_NAME: result.name,
        }
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except (OSError, fetch.FetchError):
        return


def full_history(
    code: str,
    *,
    adjust: str = "hfq",
    refresh: bool = False,
    cache_dir: Path | str | None = None,
) -> StockHistory:
    """抓（或讀快取）該股全歷史日線，回傳 `StockHistory`（三個市場共用）。"""
    key = normalize_code(code)
    mode = _check_adjust(adjust, market_of(key))

    if not refresh:
        cached = _read_stock_cache(key, mode, cache_dir)
        if cached is not None:
            return cached

    frame = fetch_daily(key, adjust=mode)
    if len(frame) < 2:
        raise StockError(f"股票 {key}（{mode}）：抓到的全歷史不足 2 筆")
    result = StockHistory(
        code=key,
        adjust=mode,
        frame=frame,
        source=source_for(key),
        first=dataio.as_day(str(frame["Date"].iloc[0])),
        last=dataio.as_day(str(frame["Date"].iloc[-1])),
        rows=len(frame),
        from_cache=False,
        fetched_at=_now_iso(),
    )
    _write_stock_cache(result, cache_dir)
    return result


def get_range(code, start=None, end=None, *, adjust="hfq", refresh=False):
    """從全歷史取 `[start, end]` 交集（3 欄表）；少於 2 筆丟 FetchError。"""
    key = normalize_code(code)
    mode = _check_adjust(adjust, market_of(key))
    lo = _as_date(start, "開始日期")
    hi = _as_date(end, "結束日期")
    if lo is not None and hi is not None and lo > hi:
        raise StockError(f"股票 {key}：開始日期 {lo} 晚於結束日期 {hi}")

    history = full_history(key, adjust=mode, refresh=refresh)
    window = _clip(history.frame, lo, hi)
    if len(window) < 2:
        raise StockError(
            f"股票 {key}（{mode}）在 {_span(lo, hi)} 只取到 {len(window)} 筆，"
            f"不足 2 筆無法計算日報酬；實際可用區間 {_span(history.first, history.last)}"
        )
    window.attrs["requested_window"] = (lo, hi)
    window.attrs["available_window"] = (history.first, history.last)
    window.attrs["from_cache"] = bool(history.from_cache)
    return window


def _month_index(day: date) -> int:
    return day.year * 12 + (day.month - 1)


def _month_start(index: int) -> date:
    return date(index // 12, index % 12 + 1, 1)


def _month_end(index: int) -> date:
    year, month = index // 12, index % 12 + 1
    return date(year, month, calendar.monthrange(year, month)[1])


def _split_windows(first: date, last: date, months_min: int, months_max: int):
    """不重疊、每窗 months_min..months_max 個月、最後一窗止於 last。"""
    total = _month_index(last) - _month_index(first) + 1
    if total <= 0:
        return []
    count = max(1, -(-total // months_max))
    while count > 1 and total / count < months_min:
        count -= 1
    if count == 1:
        return [(first, last)]

    base = _month_index(first)
    bounds = [base + round(i * total / count) for i in range(count + 1)]
    bounds[0] = base
    bounds[-1] = base + total
    for i in range(1, len(bounds)):
        if bounds[i] <= bounds[i - 1]:
            bounds[i] = bounds[i - 1] + 1

    windows = []
    for i in range(count):
        start = first if i == 0 else _month_start(bounds[i])
        end = last if i == count - 1 else _month_end(bounds[i + 1] - 1)
        if end >= start:
            windows.append((start, end))
    return windows


def plan_windows(
    code,
    *,
    months_min: int = 20,
    months_max: int = 30,
    adjust: str = "hfq",
    refresh: bool = False,
):
    """把全歷史切成不重疊的 20–30 個月窗口；不足 months_min 回單一窗口。"""
    if months_min < 1:
        raise StockError(f"months_min 必須 >= 1（實際 {months_min}）")
    if months_max < months_min:
        raise StockError(
            f"months_max（{months_max}）不可小於 months_min（{months_min}）"
        )
    history = full_history(code, adjust=adjust, refresh=refresh)
    if history.first is None or history.last is None:
        return []
    return _split_windows(history.first, history.last, months_min, months_max)


def record_path(cfg: dict | None = None) -> Path:
    """固定 `data/stock_record.csv`（cfg 只為介面一致，不改位置）。"""
    del cfg
    return Path(RECORD_PATH)


def _record_key(record: StockRecord) -> tuple[str, str, str, str]:
    return (record.code, record.adjust, _iso(record.start), _iso(record.end))


def _record_row(record: StockRecord) -> list[str]:
    return [
        record.code,
        record.name or "",
        record.adjust,
        _iso(record.start),
        _iso(record.end),
        str(int(record.rows)),
        _iso(record.first_date),
        _iso(record.last_date),
        record.source or "",
        record.file or "",
        record.fetched_at or "",
    ]


def _row_record(row: dict) -> StockRecord | None:
    code = str(row.get("code") or "").strip()
    if not code:
        return None
    try:
        rows = int(float(str(row.get("rows") or 0)))
    except (TypeError, ValueError):
        rows = 0
    return StockRecord(
        code=code,
        name=str(row.get("name") or ""),
        adjust=str(row.get("adjust") or ""),
        start=_parse_day(row.get("start")),
        end=_parse_day(row.get("end")),
        rows=rows,
        first_date=_parse_day(row.get("first_date")),
        last_date=_parse_day(row.get("last_date")),
        source=str(row.get("source") or ""),
        file=str(row.get("file") or ""),
        fetched_at=str(row.get("fetched_at") or ""),
    )


def append_records(records, *, path=None) -> int:
    """追加寫入；同 (code, adjust, start, end) 覆寫該列、其餘列不動。回傳寫入筆數。"""
    items = [record for record in records if record is not None]
    if not items:
        return 0
    target = Path(path) if path is not None else record_path()

    table: dict[tuple[str, str, str, str], StockRecord] = {}
    order: list[tuple[str, str, str, str]] = []
    for record in read_records(path=target):
        key = _record_key(record)
        if key not in table:
            order.append(key)
        table[key] = record
    for record in items:
        key = _record_key(record)
        if key not in table:
            order.append(key)
        table[key] = record

    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(RECORD_COLUMNS))
        for key in order:
            writer.writerow(_record_row(table[key]))
    return len(items)


def read_records(*, path=None) -> list[StockRecord]:
    """讀回記錄（保持檔案順序）；缺檔 / 讀不出來回空 list。"""
    target = Path(path) if path is not None else record_path()
    try:
        handle = open(target, "r", encoding="utf-8-sig", newline="")
    except OSError:
        return []
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        missing = [name for name in RECORD_COLUMNS if name not in reader.fieldnames]
        if missing:
            return []
        records: list[StockRecord] = []
        try:
            for row in reader:
                record = _row_record(row)
                if record is not None:
                    records.append(record)
        except csv.Error:
            return []
    return records


def _csv_rows(path: Path) -> int:
    try:
        return int(len(pd.read_csv(path, encoding="utf-8-sig")))
    except (OSError, ValueError):
        return 0


def fetch_and_record(
    codes,
    *,
    start=None,
    end=None,
    adjust: str = "hfq",
    out_dir=None,
    force: bool = False,
    refresh: bool = False,
) -> list[StockRecord]:
    """抓取 → 寫 non_labelled/<代碼>_<起>_<迄>.csv → 寫 stock_record.csv（三市場共用）。"""
    code_list = [codes] if isinstance(codes, (str, Path)) else list(codes)
    if str(adjust).strip().lower() not in ADJUSTS:
        raise StockError(
            f"不支援的復權方式 {adjust!r}（可用 {' / '.join(ADJUSTS)}）"
        )
    lo = _as_date(start, "開始日期")
    hi = _as_date(end, "結束日期")
    today = date.today()
    if hi is not None and hi > today:
        hi = today
    if lo is not None and hi is not None and lo > hi:
        raise StockError(f"開始日期 {lo} 晚於結束日期 {hi}")

    target_dir = Path(out_dir) if out_dir is not None else dataio.get_raw_dir()
    known = {_record_key(record): record for record in read_records()}

    out: list[StockRecord] = []
    for raw in code_list:
        key = normalize_code(raw)
        mode = _check_adjust(adjust, market_of(key))
        history = full_history(key, adjust=mode, refresh=refresh)
        window_lo = lo if lo is not None else history.first
        window_hi = hi if hi is not None else history.last
        window = _clip(history.frame, window_lo, window_hi)
        if len(window) < 2:
            raise StockError(
                f"股票 {key}（{mode}）在 {_span(window_lo, window_hi)} 只取到 "
                f"{len(window)} 筆，不足 2 筆；實際可用區間 "
                f"{_span(history.first, history.last)}"
            )
        first = dataio.as_day(str(window["Date"].iloc[0]))
        last = dataio.as_day(str(window["Date"].iloc[-1]))
        target = target_dir / dataio.raw_filename(file_code(key), first, last)
        existing = known.get((key, mode, _iso(first), _iso(last)))

        if target.exists() and not force:
            out.append(
                StockRecord(
                    code=key,
                    name=existing.name if existing is not None else "",
                    adjust=mode,
                    start=first,
                    end=last,
                    rows=_csv_rows(target),
                    first_date=first,
                    last_date=last,
                    source=source_for(key),
                    file=str(target),
                )
            )
            continue

        path = fetch.write_nav_csv(window, target)
        name = stock_name(key) or (existing.name if existing is not None else "")
        out.append(
            StockRecord(
                code=key,
                name=name,
                adjust=mode,
                start=first,
                end=last,
                rows=len(window),
                first_date=first,
                last_date=last,
                source=source_for(key),
                file=str(path),
            )
        )

    if out:
        append_records(out)
    return out
