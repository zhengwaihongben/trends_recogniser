"""資料讀取：基金淨值序列、多窗口檔案命名、標注檔路徑與設定檔。

資料目錄約定（相對路徑，見 config.toml 的 `[data]`）：

    data/non_labelled/  原始淨值：`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`
    data/labelled/      人手標注完成的 7 欄標注檔：`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`
    data/candidates/    機器預標候選（可隨時重建，不是真實來源）：
                        `<code>_<YYYYMMDD>_<YYYYMMDD>.csv`

一個基金可以**同時有多個窗口**：同一檔的每個窗口各一個檔案，檔名裡的兩個日期
就是那個窗口（`20250801_20261204` → 2025-08-01..2026-12-04）。窗口對應關係靠
檔名，所以標注檔、候選檔一定跟原始檔同名、同步存在。

舊命名（`<code>.csv` / `<code>_daily_nav.csv`）仍然讀得到：`list_raw_entries()`
會退回「由內容取首尾日」把它們也當成一個窗口列出，`find_raw()` 找得到、
`load_raw()` 讀得動，等跑過 `scripts/migrate_filenames.py` 才統一改名。

淨值 CSV 由 fund_analyzer 產生，格式為 `Date,NAV,DailyReturn`
（DailyReturn 為百分比數值，例如 -1.23 代表 -1.23%），編碼可能帶 BOM
（`utf-8-sig`）。
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import sys
import tomllib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.toml"
DEFAULT_OUTPUT_DIR = Path(
    r"C:\Users\user\Desktop\Finance\codes\alipay_funds\fund_analyzer\output"
)

# 資料目錄的預設值（可能為相對路徑；一律以 PROJECT_ROOT 解析成絕對路徑）
DEFAULT_RAW_DIR = Path("data") / "non_labelled"
DEFAULT_LABEL_DIR = Path("data") / "labelled"
DEFAULT_CANDIDATE_DIR = Path("data") / "candidates"
# 進行中（尚未完成）的標注：Ctrl+S 只寫這裡，Ctrl+E 完成時才搬進 labelled。
# 它刻意獨立於 labelled 之外：反覆覆蓋不會污染「已標注」的清單與 --list 統計。
DEFAULT_IN_PROGRESS_DIR = Path("data") / "in_progress"
# 已標注完成的原始淨值**歸檔**在這裡（不是刪掉）：標注完 retire 只是搬進來，
# 之後驗證、回溯、重標都還讀得到，但清單與開檔一律只看 non_labelled。
DEFAULT_RETIRED_DIR = Path("data") / "retired_raw"

# 模組層常數：保證是絕對路徑，模組載入時就解析好
RAW_DIR = PROJECT_ROOT / DEFAULT_RAW_DIR
LABEL_DIR = PROJECT_ROOT / DEFAULT_LABEL_DIR
CANDIDATE_DIR = PROJECT_ROOT / DEFAULT_CANDIDATE_DIR
IN_PROGRESS_DIR = PROJECT_ROOT / DEFAULT_IN_PROGRESS_DIR
RETIRED_DIR = PROJECT_ROOT / DEFAULT_RETIRED_DIR

# 原始淨值檔可能帶的檔名後綴（`<code>_daily_nav.csv`）
NAV_SUFFIX = "_daily_nav"

# 驗證腳本（`retire_raw()` 的呼叫端用它跑 validate，見 post_label_retire 的說明）
VALIDATE_SCRIPT = PROJECT_ROOT / "scripts" / "validate_labels.py"

# 新命名：`<code>_<YYYYMMDD>_<YYYYMMDD>`（窗口）。
# 代碼可以是純數字基金（`024973`）、「兩字母前綴 + 6 位數字」的指數
# （`SH000001`、`SZ399006`），或美股／海外 ETF 的 ticker（`USO`、`KWEB`、
# `ARKK`，1–6 個英文字母）；解析時一律轉大寫，前三種既有行為完全不變。
# 2026-12-10：原本只認前兩種，導致美股 ticker 的窗口在 annotate／annotate_gui
# 的清單裡完全看不到（檔案在磁碟上、dataio 卻解析不出 fund 而回 None）。
_TICKER_FUND = r"[A-Za-z]{1,6}"
_WINDOW_FUND = rf"(?P<fund>(?:\d+|[A-Za-z]{{2}}\d{{6}}|{_TICKER_FUND}))"
_WINDOW_STEM = re.compile(
    rf"^{_WINDOW_FUND}_(?P<start>\d{{8}})_(?P<end>\d{{8}})$"
)
# 純前綴式代碼（沒有窗口的 `<code>.csv` / `<code>_daily_nav.csv` 也認）
_PREFIX_FUND = re.compile(r"^[A-Za-z]{2}\d{6}$")
# 只有字母的 ticker（僅限大寫，避免把 `readme.csv` 這種普通檔名當成代碼）
_TICKER_STEM = re.compile(r"^[A-Z]{1,6}$")
# 歸檔撞名時的流水號後綴（`<code>_<s>_<e>_1.csv`）；只在解析不出窗口時才剝掉
_RETIRED_SUFFIX = re.compile(r"_\d+$")

__all__ = [
    "PROJECT_ROOT",
    "CONFIG_PATH",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_RAW_DIR",
    "DEFAULT_LABEL_DIR",
    "DEFAULT_CANDIDATE_DIR",
    "DEFAULT_IN_PROGRESS_DIR",
    "DEFAULT_RETIRED_DIR",
    "RAW_DIR",
    "LABEL_DIR",
    "CANDIDATE_DIR",
    "IN_PROGRESS_DIR",
    "RETIRED_DIR",
    "NAV_SUFFIX",
    "VALIDATE_SCRIPT",
    "RawEntry",
    "as_day",
    "fmt_day",
    "raw_filename",
    "validate_fund",
    "label_filename",
    "candidate_filename",
    "in_progress_filename",
    "window_from_stem",
    "csv_date_span",
    "list_raw_entries",
    "list_label_entries",
    "list_in_progress_entries",
    "list_retired_entries",
    "fund_code_from_name",
    "find_entry",
    "find_raw",
    "find_in_progress",
    "label_path_for",
    "candidate_path_for",
    "in_progress_path",
    "raw_data_span",
    "retire_blockers",
    "retire_raw",
    "post_label_retire",
    "retired_path",
    "load_config",
    "cfg_get",
    "get_raw_dir",
    "get_label_dir",
    "get_candidate_dir",
    "get_in_progress_dir",
    "get_retired_dir",
    "list_funds",
    "list_raw_funds",
    "nav_csv_path",
    "raw_csv_path",
    "label_path",
    "candidate_path",
    "load_nav",
    "load_raw",
    "read_nav_csv",
    "cached_nav_path",
    "log_nav",
]


# --------------------------------------------------------------------------- #
# 日期與檔名
# --------------------------------------------------------------------------- #
def as_day(value) -> date:
    """把各種日期寫法轉成 `datetime.date`。

    接受 `date` / `datetime` / `pd.Timestamp` / `'YYYY-MM-DD'` / `'YYYYMMDD'`；
    空字串或解析不出來丟 `ValueError`（訊息含原值，方便追呼叫端）。
    """
    if isinstance(value, datetime):  # pd.Timestamp 也是 datetime 子類
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError("日期不可空白")
    try:
        if len(text) == 8 and text.isdigit():
            return date(int(text[0:4]), int(text[4:6]), int(text[6:8]))
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"無法解析日期：{value!r}（要 YYYY-MM-DD 或 YYYYMMDD）") from None


def fmt_day(value) -> str:
    """日期 → 檔名用的 `YYYYMMDD`。"""
    return as_day(value).strftime("%Y%m%d")


#: 基金代碼的合法形狀：純數字（場內基金 6 位）、`SH000001` 這種前綴式、
#: 或 `USO` 這種英文字母 ticker。**不含**空白、`/`、`\`、`.`。
_FUND_RE = re.compile(r"^(?:\d{1,12}|[A-Za-z]{2}\d{6}|[A-Za-z]{1,6})$")


def validate_fund(code) -> str:
    """檢查基金代碼，回傳去掉前後空白的字串；不合法就 raise ``ValueError``。

    review #17：``raw_filename`` / ``label_filename`` 這類函式會把代碼直接
    接進檔名，舊版對 ``"../x"``、``"a/b"``、空字串照樣組出一個路徑——呼叫端
    傳錯（或資料檔名被改壞）就會寫到意料之外的目錄。這裡用白名單擋掉。
    """
    text = str(code).strip()
    if not text or not _FUND_RE.match(text):
        raise ValueError(
            f"非法基金代碼 {code!r}：只接受數字、`SH000001` 這種 2 字母+6 數字、"
            f"或 1-6 個英文字母的 ticker（不得含空白／路徑分隔符）"
        )
    return text


def raw_filename(fund, start, end) -> str:
    """原始淨值檔名：`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`（代碼先過白名單）。"""
    return f"{validate_fund(fund)}_{fmt_day(start)}_{fmt_day(end)}.csv"


def label_filename(fund, start, end) -> str:
    """標注檔名：與原始檔同一個窗口。"""
    return raw_filename(fund, start, end)


def candidate_filename(fund, start, end) -> str:
    """預標候選檔名：與原始檔同一個窗口。"""
    return raw_filename(fund, start, end)


def in_progress_filename(fund, start, end) -> str:
    """進行中進度檔名：與原始檔同一個窗口（只差目錄）。"""
    return raw_filename(fund, start, end)


def window_from_stem(name) -> tuple[str, date, date] | None:
    """從檔名（或路徑）解析出 `(基金代碼, 窗口首日, 窗口末日)`。

    只認新命名 `<code>_<YYYYMMDD>_<YYYYMMDD>.csv`；舊命名或不合格式回 None。
    """
    m = _WINDOW_STEM.match(Path(str(name)).stem)
    if m is None:
        return None
    try:
        return m.group("fund").upper(), as_day(m.group("start")), as_day(m.group("end"))
    except ValueError:
        return None


#: ``csv_date_span`` 的 memo：``(絕對路徑, mtime_ns, size) -> span``。
#: 列清單時同一個檔案會被算很多次（`_scan_dir` 對每個目錄都掃一遍），每次
#: 都整檔 ``pd.read_csv`` 讓 `--list` 在大目錄上變慢（review #22）。key 帶
#: mtime+size，檔案一被改就自動失效。
_SPAN_CACHE: dict[tuple[str, int, int], tuple[date, date, int] | None] = {}


def _span_cache_key(p: Path) -> tuple[str, int, int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))


def csv_date_span(path) -> tuple[date, date, int] | None:
    """讀 CSV 取 `(首日, 末日, 列數)`；讀不到／沒有日期欄回 None。

    淨值/候選檔用 `Date` 欄；標注檔（7 欄 gold）沒有 `Date`，改用
    `start_date` / `end_date` 的首尾。列數對淨值檔是交易日數、對標注檔是段數。

    結果按 `(路徑, mtime_ns, 大小)` memoize（review #22）：同一個檔案在
    一次列清單裡被反覆問到時不再重讀整檔。
    """
    p = Path(path)
    key = _span_cache_key(p)
    if key is not None and key in _SPAN_CACHE:
        return _SPAN_CACHE[key]
    span = _csv_date_span_uncached(p)
    if key is not None:
        _SPAN_CACHE[key] = span
    return span


def _csv_date_span_uncached(p: Path) -> tuple[date, date, int] | None:
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except Exception:  # noqa: BLE001 - 壞檔不該讓整個清單爆掉
        return None
    if df is None or len(df) == 0:
        return None
    cols = {str(c).strip().lower(): c for c in df.columns}
    rows = len(df)
    try:
        if "date" in cols:
            stamps = pd.to_datetime(df[cols["date"]], errors="coerce").dropna()
            if len(stamps) == 0:
                return None
            return stamps.min().date(), stamps.max().date(), rows
        if "start_date" in cols and "end_date" in cols:
            starts = pd.to_datetime(df[cols["start_date"]], errors="coerce").dropna()
            ends = pd.to_datetime(df[cols["end_date"]], errors="coerce").dropna()
            if len(starts) == 0 or len(ends) == 0:
                return None
            return starts.min().date(), ends.max().date(), rows
    except Exception:  # noqa: BLE001
        return None
    return None


# --------------------------------------------------------------------------- #
# 窗口清單
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RawEntry:
    """一個窗口：同一檔基金的一段區間（＝一個檔案）。

    Attributes
    ----------
    fund
        基金代碼（純數字；指數為兩字母前綴，例如 `SH000001`）。
    path
        檔案路徑。
    start, end
        窗口首尾日。新命名直接取檔名；舊命名由內容首尾日推得。
    days
        交易日數（由檔案內容算；讀不到內容時為 0）。
    """

    fund: str
    path: Path
    start: date
    end: date
    days: int


def _entry_from_path(p: Path) -> RawEntry | None:
    """把單一 CSV 變成 `RawEntry`；不是資料檔就回 None。

    新命名以**檔名**為窗口宣告（內容首尾可能因為基金晚成立而更短），舊命名
    （`<code>.csv` / `<code>_daily_nav.csv`）才由內容取首尾日。
    """
    win = window_from_stem(p.name)
    span = csv_date_span(p)
    if win is not None:
        fund, start, end = win
        if start > end:
            return None
        return RawEntry(fund, p, start, end, 0 if span is None else span[2])
    code = _fund_code_from_filename(p.name)
    if code is None or span is None:
        return None
    start, end, rows = span
    if start > end:
        return None
    return RawEntry(code, p, start, end, rows)


def _scan_dir(directory: Path) -> list[RawEntry]:
    """掃一個目錄下所有可解析的 CSV，依 `(fund, start, end, 檔名)` 排序。"""
    if not directory.is_dir():
        return []
    out: list[RawEntry] = []
    for f in sorted(directory.glob("*.csv")):
        entry = _entry_from_path(f)
        if entry is not None:
            out.append(entry)
    out.sort(key=lambda e: (e.fund, e.start, e.end, e.path.name))
    return out


def list_raw_entries(
    cfg: dict | None = None, *, raw_dir: Path | str | None = None
) -> list[RawEntry]:
    """列出 `data/non_labelled` 下所有窗口，依 `(fund, start)` 排序。

    一檔基金可以有多筆（多個窗口）。舊命名也會被列成一個窗口（由內容取首尾日）。
    """
    d = _as_abs_dir(raw_dir) if raw_dir is not None else get_raw_dir(cfg)
    return _scan_dir(d)


def list_label_entries(
    cfg: dict | None = None, *, label_dir: Path | str | None = None
) -> list[RawEntry]:
    """列出 `data/labelled` 下所有已標注窗口（`days` 是段數）。"""
    d = _as_abs_dir(label_dir) if label_dir is not None else get_label_dir(cfg)
    return _scan_dir(d)


def list_in_progress_entries(
    cfg: dict | None = None, *, in_progress_dir: Path | str | None = None
) -> list[RawEntry]:
    """列出 `data/in_progress` 下的進行中進度（`days` 是段數），依 `(fund, start)` 排序。

    只認窗口命名 `<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv`：這個目錄是使用者存
    半成品的地方，格式錯了就不該出現在清單裡（略過，不拋錯）。`days` 沿用
    `list_label_entries` 的語意＝段數；讀不到內容的壞檔（`days` 算不出來）也
    直接略過——把它列出來只會讓入口多一個點不開的窗口。
    """
    d = (
        _as_abs_dir(in_progress_dir)
        if in_progress_dir is not None
        else get_in_progress_dir(cfg)
    )
    if not d.is_dir():
        return []
    out: list[RawEntry] = []
    for f in sorted(d.glob("*.csv")):
        if window_from_stem(f.name) is None:
            continue  # 不合窗口命名：略過（不要把舊檔混進清單）
        entry = _entry_from_path(f)
        if entry is not None and entry.days > 0:
            out.append(entry)
    out.sort(key=lambda e: (e.fund, e.start, e.end, e.path.name))
    return out


def find_in_progress(
    fund,
    start=None,
    end=None,
    cfg: dict | None = None,
    *,
    in_progress_dir: Path | str | None = None,
) -> Path | None:
    """找該窗口的進行中進度檔；找不到（或範圍不符）回 None。

    精確窗口才命中：給 start/end 時只認同一個窗口，不做「覆蓋」或「最接近」
    的模糊比對——進度檔是半成品，拿錯窗口的段進來會直接蓋掉手上的標注。
    """
    code = str(fund).strip()
    d = (
        _as_abs_dir(in_progress_dir)
        if in_progress_dir is not None
        else get_in_progress_dir(cfg)
    )
    lo = None if start is None else as_day(start)
    hi = None if end is None else as_day(end)
    if lo is not None and hi is not None:
        p = d / in_progress_filename(code, lo, hi)
        if p.is_file():
            return p
    for e in list_in_progress_entries(cfg, in_progress_dir=d):
        if e.fund != code:
            continue
        if (lo is None or e.start == lo) and (hi is None or e.end == hi):
            return e.path
    return None


def list_retired_entries(cfg: dict | None = None) -> list[RawEntry]:
    """列出 `data/retired_raw`（已歸檔的原始淨值）下的窗口，依 `(fund, start)` 排序。

    只給「查得到歸檔資料」用（例如 `load_nav()` 的備援）；**不可以**拿來當
    「現有窗口」顯示或開檔——那條路徑只走 `list_raw_entries()` / `find_raw()`。

    同秒撞名歸檔時檔名會被加上 `_1` / `_2` 流水號（見 `retire_raw()`），這裡
    解析前先把流水號去掉，否則歸檔過的窗口會從清單消失。
    """
    d = get_retired_dir(cfg)
    if not d.is_dir():
        return []
    out: list[RawEntry] = []
    for f in sorted(d.glob("*.csv")):
        entry = _entry_from_path(f)
        if entry is None:
            # 撞名流水號：`<code>_<s>_<e>_1.csv` → 用去掉流水號的名字再解析一次
            trimmed = _RETIRED_SUFFIX.sub("", f.stem)
            if trimmed == f.stem:
                continue
            entry = _entry_from_path(f.with_name(trimmed + f.suffix))
            if entry is None:
                continue
            entry = RawEntry(entry.fund, f, entry.start, entry.end, entry.days)
        out.append(entry)
    out.sort(key=lambda e: (e.fund, e.start, e.end, e.path.name))
    return out


def retired_path(fund, start, end, cfg: dict | None = None) -> Path:
    """該窗口歸檔後的原始淨值路徑 `<retired_dir>/<code>_<s>_<e>.csv`。

    不檢查存在；撞名時 `retire_raw()` 會加 `_1` / `_2`，所以這條只是「首選名」。
    """
    return get_retired_dir(cfg) / raw_filename(fund, start, end)


def _span_days(entry: RawEntry) -> int:
    """窗口的日曆天數（用來在「覆蓋整個請求」的候選裡挑最寬的）。"""
    return (entry.end - entry.start).days


def find_entry(
    fund,
    start=None,
    end=None,
    cfg: dict | None = None,
    *,
    raw_dir: Path | str | None = None,
) -> RawEntry | None:
    """找該基金的視窗，回 `RawEntry`；找不到回 None。

    命中順序：
        1. 精確窗口（檔名或區間完全相同）
        2. 覆蓋整個請求區間者（取最寬；一樣寬取較晚開始）
        3. 該檔「最近」的窗口（有給 start 取起日最接近，否則取最新窗口）
        4. None
    """
    code = str(fund).strip()
    entries = [e for e in list_raw_entries(cfg, raw_dir=raw_dir) if e.fund == code]
    if not entries:
        return None

    lo = None if start is None else as_day(start)
    hi = None if end is None else as_day(end)

    if lo is not None and hi is not None:
        for e in entries:
            if e.start == lo and e.end == hi:
                return e
        wanted = raw_filename(code, lo, hi)
        for e in entries:
            if e.path.name == wanted:
                return e

    covering = [
        e
        for e in entries
        if (lo is None or e.start <= lo) and (hi is None or e.end >= hi)
    ]
    if covering:
        return max(covering, key=lambda e: (_span_days(e), e.start))

    if lo is not None:
        return min(entries, key=lambda e: (abs((e.start - lo).days), -e.end.toordinal()))
    return max(entries, key=lambda e: (e.start, e.end))


def find_raw(
    fund,
    start=None,
    end=None,
    cfg: dict | None = None,
    *,
    raw_dir: Path | str | None = None,
) -> Path | None:
    """找該基金的原始淨值檔（命中順序見 `find_entry()`）；找不到回 None。"""
    entry = find_entry(fund, start, end, cfg, raw_dir=raw_dir)
    return None if entry is None else entry.path


def label_path_for(fund, start, end, cfg: dict | None = None) -> Path:
    """該窗口的標注檔路徑 `<label_dir>/<code>_<s>_<e>.csv`（不檢查存在）。"""
    return get_label_dir(cfg) / label_filename(fund, start, end)


def candidate_path_for(fund, start, end, cfg: dict | None = None) -> Path:
    """該窗口的候選檔路徑 `<candidate_dir>/<code>_<s>_<e>.csv`（不檢查存在）。"""
    return get_candidate_dir(cfg) / candidate_filename(fund, start, end)


def in_progress_path(
    fund,
    start,
    end,
    cfg: dict | None = None,
    *,
    create: bool = True,
) -> Path:
    """該窗口的進行中進度檔 `<in_progress_dir>/<code>_<s>_<e>.csv`。

    `create=True`（預設）順手建立目錄，因為呼叫端就是要寫檔；純查詢
    （`--list`、判斷有沒有進度）請傳 `create=False`，不要留下空目錄。
    """
    d = get_in_progress_dir(cfg)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d / in_progress_filename(fund, start, end)


# --------------------------------------------------------------------------- #
# 標注完成後回收原始檔
# --------------------------------------------------------------------------- #
def _label_segments(path: Path) -> list[tuple[date | None, date | None]]:
    """讀 7 欄標注檔的 `(start_date, end_date)`，依 start 排序；讀不到回空 list。"""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception:  # noqa: BLE001 - 壞檔＝沒有可用段
        return []
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "start_date" not in cols or "end_date" not in cols:
        return []

    def _maybe(value):
        stamp = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(stamp) else stamp.date()

    rows = [
        (_maybe(s), _maybe(e))
        for s, e in zip(df[cols["start_date"]], df[cols["end_date"]])
    ]
    rows.sort(key=lambda r: (r[0] is None, r[0] or date.min, r[1] or date.max))
    return rows


def _maybe_day(value) -> date | None:
    """把 `date` / `datetime` / `pd.Timestamp` / 字串轉成 `date`；空值與壞值回 None。"""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return as_day(value)
    except (TypeError, ValueError):
        return None


def _normalise_segments(segments) -> list[tuple[date | None, date | None]]:
    """把 `[(起, 迄), …]` 正規化成 `_label_segments()` 那種排序形狀（壞值→None）。"""
    rows = [(_maybe_day(s), _maybe_day(e)) for s, e in segments]
    rows.sort(key=lambda r: (r[0] is None, r[0] or date.min, r[1] or date.max))
    return rows


def raw_data_span(
    fund, start, end, cfg: dict | None = None
) -> tuple[date, date] | None:
    """該窗口原始淨值檔**實際**的第一／最後一個日期；找不到或讀不到回 None。

    檔名上的兩個日期是「請求區間」，不是資料本身：`161725_20240901_20261204.csv`
    的第一筆淨值其實是 2024-09-02（09-01 是星期日）。所以「標注有沒有覆蓋整個
    窗口」只能拿這裡讀到的實際日期比，不能拿檔名比。
    """
    entry = find_entry(fund, start, end, cfg)
    if entry is None:
        return None
    span = csv_date_span(entry.path)
    if span is None:
        return None
    return span[0], span[1]


def retire_blockers(
    fund, start, end, cfg: dict | None = None, *, segments=None
) -> list[str]:
    """列出「這個窗口現在還不能退休原始檔」的原因；空 list＝可以退休。

    `retire_raw()` 用它決定刪不刪檔；`finish()` 在寫 labelled **之前**先用它
    預檢，有問題就當場列給使用者看，而不是關窗後才印一行訊息。

    `segments` 不給＝讀 `labelled/<檔名>`（退休當下的真實檔案）；給了＝用這份
    「即將寫入的段」（`[(起, 迄), …]`）判斷，所以第一次完成（labelled 還不
    存在）也能先查。段數／覆蓋率一律跟原始資料的實際首尾日比（`raw_data_span`）。

    Returns
    -------
    list[str]
        * 這個窗口本來就沒有原始檔 → `[]`（例如只從 labelled 開檔）
        * 這個窗口的原始檔已經歸檔過（`retired_raw/` 有精確檔）→ `[]`
        * 找不到標注檔 → `找不到標注檔 labelled/<檔名>`
        * 段數 < 2 → `標注只有 N 段（至少需 2 段）`
        * 首段起日晚於資料首日 → `首段起日 X 晚於原始資料首日 Y（標注沒覆蓋整個窗口）`
        * 末段迄日早於資料末日 → `末段迄日 X 早於原始資料末日 Y（標注沒覆蓋整個窗口）`
        * 命中的原始檔不是這個窗口 → `找到的原始檔 <檔名> 不是這個窗口`
    """
    code = str(fund).strip()
    lo, hi = as_day(start), as_day(end)
    entry = find_entry(code, lo, hi, cfg)
    if entry is None:
        return []  # 沒有原始檔＝沒有東西可退休，不是問題

    same_window = entry.path.name == raw_filename(code, lo, hi) or (
        entry.start == lo and entry.end == hi
    )
    if not same_window:
        # 這個窗口的原始檔早就歸檔過（non_labelled 已無此檔，find_entry 退回同基金
        # 的另一個窗口）：歸檔是完成後的正常狀態，不是 blocker。
        if retired_path(code, lo, hi, cfg).exists():
            return []
        return [f"找到的原始檔 {entry.path.name} 不是這個窗口"]

    if segments is None:
        lp = label_path_for(code, lo, hi, cfg)
        if not lp.exists():
            return [f"找不到標注檔 labelled/{lp.name}"]
        rows = _label_segments(lp)
    else:
        rows = _normalise_segments(segments)
    if len(rows) < 2:
        return [f"標注只有 {len(rows)} 段（至少需 2 段）"]

    span = raw_data_span(code, lo, hi, cfg)
    if span is None:
        return []  # 讀不到實際日期就無從比對（壞檔留給 retire_raw 的刪檔步驟）
    raw_first, raw_last = span
    first_start, last_end = rows[0][0], rows[-1][1]
    blockers: list[str] = []
    if first_start is None or first_start > raw_first:
        blockers.append(
            f"首段起日 {first_start} 晚於原始資料首日 {raw_first}（標注沒覆蓋整個窗口）"
        )
    if last_end is None or last_end < raw_last:
        blockers.append(
            f"末段迄日 {last_end} 早於原始資料末日 {raw_last}（標注沒覆蓋整個窗口）"
        )
    return blockers


def _unique_retired_path(target: Path) -> Path:
    """歸檔目標撞名時往後找 `<stem>_1.csv` / `<stem>_2.csv` …（不覆蓋既有歸檔）。"""
    if not target.exists():
        return target
    n = 1
    while True:
        candidate = target.with_name(f"{target.stem}_{n}{target.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def retire_raw(
    fund, start, end, cfg: dict | None = None
) -> tuple[bool, str]:
    """標注完成後把對應的 non_labelled 檔**歸檔**到 retired_raw/；回 `(是否歸檔, 訊息)`。

    能不能退休全部交給 `retire_blockers()` 判斷（缺一不可，避免把還沒標好的
    窗口的資料搬走）；這裡只負責「擋掉就回原因、沒擋就搬檔」。

    搬移用 `os.replace()`（同磁碟就是 rename，不會留半份檔）；跨磁碟（EXDEV）時
    改走「複製 → fsync → 同磁碟 rename → 刪來源」，任何一步失敗都清掉半成品並
    回報失敗。歸檔目錄不存在就先建。同秒／同名撞名時檔名後加 `_1`、`_2`，不覆蓋
    既有歸檔。

    成功回 `(True, "已歸檔 non_labelled/<檔名> → retired_raw/（已標注）")`。

    已經歸檔過的窗口（non_labelled 沒有精確檔、但 `retired_raw/` 有）不算失敗：
    回 `(True, "已歸檔（先前完成）：retired_raw/<檔名>")`，不會再搬同基金的其他
    窗口。連歸檔都沒有（例如只從 labelled 開檔）則回 `(True, "已無原始檔，略過歸檔")`。
    """
    code = str(fund).strip()
    lo, hi = as_day(start), as_day(end)
    blockers = retire_blockers(code, lo, hi, cfg)
    if blockers:
        return False, "未歸檔：" + "；".join(blockers)

    entry = find_entry(code, lo, hi, cfg)
    target = retired_path(code, lo, hi, cfg)
    same_window = entry is not None and (
        entry.path.name == raw_filename(code, lo, hi)
        or (entry.start == lo and entry.end == hi)
    )
    if not same_window:
        if target.exists():
            return True, f"已歸檔（先前完成）：retired_raw/{target.name}"
        if entry is None:
            return True, "已無原始檔，略過歸檔"
        return False, f"未歸檔：找到的原始檔 {entry.path.name} 不是這個窗口"
    target = _unique_retired_path(target)
    tmp: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(entry.path, target)
        except OSError as exc:
            # review #22：跨磁碟（EXDEV）時 rename 不可能；改「複製到目標磁碟 → fsync →
            # 同磁碟 rename → 才刪來源」。任何一步失敗都清掉半成品並回報失敗。
            if exc.errno != errno.EXDEV:
                raise
            tmp = target.with_name(target.name + ".part")
            with open(entry.path, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, target)
            tmp = None
            entry.path.unlink()
    except OSError as exc:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
        return False, f"未歸檔：{type(exc).__name__}: {exc}"
    return True, f"已歸檔 non_labelled/{entry.path.name} → retired_raw/（已標注）"


def post_label_retire(
    fund,
    start,
    end,
    labelled_path: Path | str | None = None,
    errors: int | None = 0,
    cfg: dict | None = None,
) -> tuple[bool, str]:
    """標注器關閉後共用的收尾：驗證 0 error 且標注檔存在才 `retire_raw()`（歸檔）。

    前端（`annotate.py` / `annotate_gui.py`）各自跑 `validate_labels.py` 印輸出，
    把解析到的 `errors` 傳進來；這支只負責「該不該歸檔、怎麼說」，兩邊不要各抄一份。

    Returns
    -------
    (retired, message)
        * 有 error（含無法解析）→ `(False, "驗證有 N 個 error，保留 non_labelled 檔以便重標")`
        * 標注檔不存在 → `(False, "未歸檔：找不到標注檔 …")`
        * 這個窗口已歸檔過 → `(True, "已歸檔（先前完成）：retired_raw/<檔名>")`
        * 完全沒有原始檔 → `(True, "已無原始檔，略過歸檔")`
        * 其餘 → 直接回 `retire_raw()` 的結果
    """
    lp = (
        Path(labelled_path)
        if labelled_path is not None
        else label_path_for(fund, start, end, cfg)
    )
    if errors is None:
        return False, "驗證結果無法解析，保留 non_labelled 檔以便重標"
    if errors:
        return False, f"驗證有 {errors} 個 error，保留 non_labelled 檔以便重標"
    if not lp.exists():
        return False, f"未歸檔：找不到標注檔 labelled/{lp.name}"
    return retire_raw(fund, start, end, cfg)


# --------------------------------------------------------------------------- #
# 設定與目錄
# --------------------------------------------------------------------------- #
def load_config(path: Path | str | None = None) -> dict:
    """讀取 config.toml。找不到時回傳空 dict（呼叫端應自行提供預設值）。

    未給 `path` 時，環境變數 `TRENDSEG_CONFIG` 可指向替代設定檔（實驗用：
    例如把 `[data].label_dir` 指到一份「規則化後的 GT 副本」）；未設定則用
    專案根目錄的 `config.toml`。
    """
    if path is not None:
        p = Path(path)
    else:
        p = Path(os.environ.get("TRENDSEG_CONFIG") or CONFIG_PATH)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
    if not p.exists():
        return {}
    with open(p, "rb") as fh:
        return tomllib.load(fh)


def cfg_get(cfg: dict, *keys: str, default=None):
    """安全地取巢狀設定值，例如 cfg_get(cfg, "scale", "main", "min_len", default=20)。"""
    node = cfg
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def _as_abs_dir(value: Path | str) -> Path:
    """把目錄路徑正規化成絕對路徑；相對路徑以 PROJECT_ROOT 為基準。"""
    p = Path(value)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def _dir_from_cfg(
    cfg: dict | None,
    key: str,
    default: Path,
    explicit: Path | str | None = None,
) -> Path:
    """解析目錄：顯式參數 > config.toml `[data].<key>` > 預設值（全部轉絕對路徑）。"""
    if explicit is not None:
        return _as_abs_dir(explicit)
    if cfg is None:
        cfg = load_config()
    return _as_abs_dir(cfg_get(cfg, "data", key, default=default))


def get_raw_dir(cfg: dict | None = None) -> Path:
    """回傳原始淨值目錄（預設 `data/non_labelled`）的絕對路徑。

    讀 config.toml 的 `[data].raw_dir`，缺鍵時用 DEFAULT_RAW_DIR；
    相對路徑以 PROJECT_ROOT 解析。
    """
    return _dir_from_cfg(cfg, "raw_dir", DEFAULT_RAW_DIR)


def get_label_dir(cfg: dict | None = None) -> Path:
    """回傳人手標注目錄（預設 `data/labelled`）的絕對路徑。"""
    return _dir_from_cfg(cfg, "label_dir", DEFAULT_LABEL_DIR)


def get_candidate_dir(cfg: dict | None = None) -> Path:
    """回傳候選標注目錄（預設 `data/candidates`）的絕對路徑。"""
    return _dir_from_cfg(cfg, "candidate_dir", DEFAULT_CANDIDATE_DIR)


def get_in_progress_dir(cfg: dict | None = None) -> Path:
    """回傳進行中進度目錄（預設 `data/in_progress`）的絕對路徑。

    讀 config.toml 的 `[data].in_progress_dir`，缺鍵時用 DEFAULT_IN_PROGRESS_DIR。
    """
    return _dir_from_cfg(cfg, "in_progress_dir", DEFAULT_IN_PROGRESS_DIR)


def get_retired_dir(cfg: dict | None = None) -> Path:
    """回傳已歸檔原始淨值目錄（預設 `data/retired_raw`）的絕對路徑。

    讀 config.toml 的 `[data].retired_dir`，缺鍵時用 DEFAULT_RETIRED_DIR。
    歸檔的檔案不會出現在「現有窗口」清單裡，只有 `load_nav()` 會拿來當備援。
    """
    return _dir_from_cfg(cfg, "retired_dir", DEFAULT_RETIRED_DIR)


# --------------------------------------------------------------------------- #
# 相容層：舊的單檔命名 API（呼叫端仍可用，新程式請用上面的窗口 API）
# --------------------------------------------------------------------------- #
def _fund_code_from_filename(name: str) -> str | None:
    """從檔名抽出基金代碼；認不得就回傳 None。

    接受三種命名：`<code>_<s>_<e>.csv`、`<code>.csv`、`<code>_daily_nav.csv`。
    代碼可以是純數字基金（`024973`）、兩字母前綴指數（`SH000001`、`sz399006`）
    或美股 ticker（`USO`、`KWEB`）；一律轉**大寫**回傳，純數字代碼行為不變。
    """
    win = window_from_stem(name)
    if win is not None:
        return win[0]
    stem = Path(name).stem
    if stem.endswith(NAV_SUFFIX):
        stem = stem[: -len(NAV_SUFFIX)]
    if stem.isdigit():
        return stem
    if _PREFIX_FUND.match(stem):
        return stem.upper()
    if _TICKER_STEM.match(stem):
        return stem.upper()
    return None


def fund_code_from_name(name: str) -> str | None:
    """檔名 → 基金代碼（新命名／`<code>.csv`／`<code>_daily_nav.csv` 都認）。

    認不得（不是純數字代碼）回 None；`scripts/migrate_filenames.py` 與清單類
    函式共用同一套判斷。
    """
    return _fund_code_from_filename(name)


def list_raw_funds(
    raw_dir: Path | str | None = None, cfg: dict | None = None
) -> list[str]:
    """列出 raw_dir 下可用的基金代碼（去重、排序）。

    一檔基金有多個窗口也只回一個代碼。接受新舊命名（見 `_fund_code_from_filename`），
    其他檔案（說明檔、暫存檔）一律忽略。目錄不存在時回傳空 list。
    """
    d = get_raw_dir(cfg) if raw_dir is None else _as_abs_dir(raw_dir)
    if not d.is_dir():
        return []
    codes = set()
    for f in d.glob("*.csv"):
        code = _fund_code_from_filename(f.name)
        if code is not None:
            codes.add(code)
    return sorted(codes)


def list_funds(output_dir: Path | str | None = None) -> list[str]:
    """列出 output_dir 下所有具備 `<code>_daily_nav.csv` 的基金代碼（排序後）。

    這是舊的 fund_analyzer 目錄格式；新資料請用 `list_raw_funds()`。
    """
    d = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    if not d.is_dir():
        return []
    return [
        sub.name
        for sub in sorted(d.iterdir())
        if sub.is_dir() and (sub / f"{sub.name}_daily_nav.csv").exists()
    ]


def nav_csv_path(fund: str, output_dir: Path | str | None = None) -> Path:
    """回傳舊格式淨值檔路徑 `<output_dir>/<fund>/<fund>_daily_nav.csv`（不檢查存在）。"""
    d = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    return d / str(fund) / f"{fund}_daily_nav.csv"


def raw_csv_path(
    fund: str, raw_dir: Path | str | None = None, cfg: dict | None = None
) -> Path:
    """回傳「該檔某一個」淨值檔路徑（舊語意，僅給還沒改成多窗口的呼叫端用）。

    順序：最新窗口 → `<code>.csv` → `<code>_daily_nav.csv` → `<code>.csv`
    （都不存在時回最後一個，不拋錯）。**新程式請用 `find_raw()` / `find_entry()`**。
    """
    d = get_raw_dir(cfg) if raw_dir is None else _as_abs_dir(raw_dir)
    latest = find_entry(fund, cfg=cfg if raw_dir is None else None, raw_dir=raw_dir)
    if latest is not None:
        return latest.path
    plain = d / f"{fund}.csv"
    if plain.exists():
        return plain
    suffixed = d / f"{fund}{NAV_SUFFIX}.csv"
    if suffixed.exists():
        return suffixed
    return plain


def label_path(
    fund: str, label_dir: Path | str | None = None, cfg: dict | None = None
) -> Path:
    """回傳「該檔某一個」標注檔路徑（舊語意）。

    順序：最新窗口的標注檔（存在就用）→ `<label_dir>/<fund>.csv`。
    **新程式請用 `label_path_for(fund, start, end)`**。
    """
    d = get_label_dir(cfg) if label_dir is None else _as_abs_dir(label_dir)
    entries = list_label_entries(
        cfg=cfg if label_dir is None else None,
        label_dir=label_dir,
    )
    mine = [e for e in entries if e.fund == str(fund).strip()]
    if mine:
        return max(mine, key=lambda e: (e.start, e.end)).path
    return d / f"{fund}.csv"


def candidate_path(
    fund: str, candidate_dir: Path | str | None = None, cfg: dict | None = None
) -> Path:
    """回傳「該檔某一個」候選檔路徑（舊語意，同 `label_path()`）。

    順序：最新窗口的候選檔（存在就用）→ `<candidate_dir>/<fund>.csv`。
    **新程式請用 `candidate_path_for(fund, start, end)`**。
    """
    d = (
        get_candidate_dir(cfg)
        if candidate_dir is None
        else _as_abs_dir(candidate_dir)
    )
    entries = _scan_dir(d)
    mine = [e for e in entries if e.fund == str(fund).strip()]
    if mine:
        return max(mine, key=lambda e: (e.start, e.end)).path
    return d / f"{fund}.csv"


# --------------------------------------------------------------------------- #
# 讀資料
# --------------------------------------------------------------------------- #
def _read_nav_csv(p: Path) -> pd.DataFrame:
    """讀淨值 CSV 並正規化（index=date，欄位 nav / ret / log_nav）。"""
    df = pd.read_csv(p, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c: c.lower() for c in df.columns}
    df = df.rename(columns=lower)

    if "date" not in df.columns:
        raise ValueError(f"{p} 缺少 Date 欄位（實際欄位：{list(df.columns)}）")
    if "nav" not in df.columns:
        raise ValueError(f"{p} 缺少 NAV 欄位（實際欄位：{list(df.columns)}）")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df = df.dropna(subset=["date", "nav"])
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date")

    if "dailyreturn" in df.columns:
        df["ret"] = pd.to_numeric(df["dailyreturn"], errors="coerce")
    else:
        df["ret"] = df["nav"].pct_change() * 100.0

    out = df.set_index("date")[["nav", "ret"]].copy()
    # NAV<=0 不可能取對數（log 前先丟）；但**不能靜默丟**——review #10c：
    # 丟幾筆、丟哪些日期要講出來，並記在 attrs 讓上層可以回報。
    keep = out["nav"] > 0
    if not keep.all():
        dropped_index = out.index[~keep]
        shown = ", ".join(str(d.date()) for d in dropped_index[:5])
        more = "" if len(dropped_index) <= 5 else f" …（共 {len(dropped_index)} 筆）"
        print(
            f"[dataio] 警告：{p.name} 丟棄 {int((~keep).sum())} 筆 NAV<=0 的列："
            f"{shown}{more}",
            file=sys.stderr,
        )
        out = out[keep].copy()
    out.attrs["dropped_nav_le"] = int((~keep).sum())
    out["log_nav"] = np.log(out["nav"].astype(float))
    out.index.name = "date"
    return out


def read_nav_csv(path: Path | str) -> pd.DataFrame:
    """讀指定的淨值 CSV（`_read_nav_csv` 的公開版；驗證流程要直接指定來源）。

    回傳格式與 `load_nav()` 一致：index=date、欄位 nav / ret / log_nav。
    """
    return _read_nav_csv(Path(path))


def load_raw(
    fund: str,
    raw_dir: Path | str | None = None,
    cfg: dict | None = None,
    start=None,
    end=None,
) -> pd.DataFrame:
    """載入某檔某個窗口的原始淨值。

    窗口用 `find_raw()` 找（精確 → 覆蓋 → 最近）；`start` / `end` 給了就再把
    讀出來的序列裁到 `[start, end]`（兩端含）。都不給＝取該檔最新的窗口。

    Parameters
    ----------
    fund
        基金代碼。
    raw_dir
        覆寫原始淨值目錄（測試用；None＝跟 config.toml 走）。
    cfg
        config dict（None＝現讀 config.toml）。
    start, end
        窗口起迄（`date` / `'YYYY-MM-DD'` / None）。

    Returns
    -------
    pd.DataFrame
        index: DatetimeIndex（交易日，遞增、唯一、已正規化到日）
        columns: `nav`（float）、`ret`（float，百分比數值）、`log_nav`（float）
    """
    entry = find_entry(fund, start, end, cfg, raw_dir=raw_dir)
    if entry is None:
        d = get_raw_dir(cfg) if raw_dir is None else _as_abs_dir(raw_dir)
        hint = ""
        if start is not None and end is not None:
            hint = f"（查過窗口 {raw_filename(fund, start, end)} 及所有既有窗口）"
        raise FileNotFoundError(f"找不到淨值檔：{d / (str(fund).strip() + '.csv')}{hint}")

    df = _read_nav_csv(entry.path)
    if start is not None or end is not None:
        lo = None if start is None else pd.Timestamp(as_day(start))
        hi = None if end is None else pd.Timestamp(as_day(end))
        mask = pd.Series(True, index=df.index)
        if lo is not None:
            mask &= df.index >= lo
        if hi is not None:
            mask &= df.index <= hi
        df = df[mask]
    return df


def _cached_nav_csv(fund: str) -> Path | None:
    """該檔全歷史快取 CSV 路徑（`data/.cache/<code>_cumulative.csv`）；沒有回 None。

    純路徑判斷，**不發網路請求**：驗證流程不能卡在網路上。
    """
    code = str(fund).strip()
    try:
        from trendseg import fetch as _fetch  # 延後 import：fetch 模組會 import dataio

        p = Path(_fetch.CACHE_DIR) / f"{code}{_fetch.CACHE_CSV_SUFFIX}"
    except Exception:  # noqa: BLE001 - 拿不到常數就退回預設目錄
        p = PROJECT_ROOT / "data" / ".cache" / f"{code}_cumulative.csv"
    return p if p.is_file() else None


def cached_nav_path(fund: str) -> Path | None:
    """`data/.cache/<code>_cumulative.csv` 的路徑（沒有回 None；**不連網**）。

    驗證流程拿它當「原始檔已歸檔、retired 也沒有」時的最後備援來源。
    """
    return _cached_nav_csv(fund)


def cached_stock_nav_path(fund: str) -> Path | None:
    """交易所商品的全歷史快取（`data/.cache/stock/<CODE>_hfq.csv`）；沒有回 None。

    個股／指數的歷史只存在 `trendseg.stockfetch` 的快取裡，`cached_nav_path()`
    （東財基金快取）找不到，所以驗證與回溯需要這條路徑。純路徑判斷，**不連網**。
    """
    code = str(fund).strip().upper()
    if code.startswith("US."):
        code = code[3:]
    try:
        from trendseg import stockfetch as _stockfetch  # 延後 import：抓取模組較重

        key = _stockfetch.file_code(_stockfetch.normalize_code(code))
        p = Path(_stockfetch.STOCK_CACHE_DIR) / f"{key}_hfq.csv"
    except Exception:  # noqa: BLE001 - 形狀不合或常數拿不到，就當作沒有快取
        return None
    return p if p.is_file() else None


def load_nav(
    fund: str, output_dir: Path | str | None = None, cfg: dict | None = None
) -> pd.DataFrame:
    """載入單一基金淨值（依序找 raw → 歸檔 → 全歷史快取 → 舊的 fund_analyzer 輸出）。

    為什麼要找到「歸檔」與「快取」：標注完成後原始檔已經搬進 `data/retired_raw/`，
    之後驗證／回溯還需要同一份淨值。這條路徑只影響 `load_nav()`（唯讀查詢），
    `list_raw_entries()` / `find_raw()` 仍然只看 `data/non_labelled/`，所以歸檔
    的檔不會被當成「現有窗口」顯示或開啟。

    Parameters
    ----------
    fund
        基金代碼。
    output_dir
        舊格式的 fund_analyzer 輸出根目錄。**顯式給定時行為與改版前一致**
        （只讀 `<output_dir>/<fund>/<fund>_daily_nav.csv`），這是為了不破壞
        既有呼叫端；不給時依序找 `data/non_labelled` 的窗口檔（最新窗口優先）
        → `data/retired_raw` 的歸檔檔（最新窗口優先）→ `data/.cache/
        <fund>_cumulative.csv`（純讀檔，不連網）→ `DEFAULT_OUTPUT_DIR`。
    cfg
        設定 dict（只影響 raw / retired 目錄的解析，測試用；不給就用 config.toml）。

    Returns
    -------
    pd.DataFrame
        index: DatetimeIndex（交易日，遞增、唯一、已正規化到日）
        columns: `nav`（float）、`ret`（float，百分比數值）、`log_nav`（float）
    """
    if output_dir is not None:
        p = nav_csv_path(fund, output_dir)
        if not p.exists():
            raise FileNotFoundError(f"找不到淨值檔：{p}")
        return _read_nav_csv(p)

    p = find_raw(fund, cfg=cfg)
    if p is not None:
        return _read_nav_csv(p)

    code = str(fund).strip()
    retired = [e for e in list_retired_entries(cfg) if e.fund == code]
    if retired:
        return _read_nav_csv(max(retired, key=lambda e: (e.start, e.end)).path)

    cached = _cached_nav_csv(code)
    if cached is not None:
        return _read_nav_csv(cached)

    stock_cached = cached_stock_nav_path(code)
    if stock_cached is not None:
        return _read_nav_csv(stock_cached)

    legacy = nav_csv_path(fund)
    if legacy.exists():
        return _read_nav_csv(legacy)

    raise FileNotFoundError(
        "找不到淨值檔：{fund}（已查 {raw}、{retired}、{cache} 與舊路徑 {legacy}）".format(
            fund=fund,
            raw=get_raw_dir(cfg),
            retired=get_retired_dir(cfg),
            cache=PROJECT_ROOT / "data" / ".cache",
            legacy=legacy,
        )
    )


def _window_slice(df: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """把淨值序列裁到 `lo..hi`（兩端含）。"""
    mask = (df.index >= pd.Timestamp(lo)) & (df.index <= pd.Timestamp(hi))
    return df[mask]


def _slice_or_raise(df: pd.DataFrame, lo, hi, fund: str, source) -> pd.DataFrame:
    """裁窗口，並把「實際拿到什麼」講清楚。

    review #10a：舊版備援路徑（全歷史快取／``load_nav``）裁完可能是**空的**，
    卻照樣回傳一個空 DataFrame——上層於是以為這個窗口有資料。現在：
    - 裁完 0 列 → ``FileNotFoundError``（缺資料要爆，不要靜默變空樣本）；
    - 實際起迄 != 要求起迄 → 記在 ``df.attrs["truncated"]``，讓呼叫端能把
      「這個窗口其實被截短了」寫進 ``meta["truncated"]``。
    """
    out = _window_slice(df, lo, hi)
    if out.empty:
        raise FileNotFoundError(
            f"窗口 {raw_filename(fund, lo, hi)} 在 {source} 裡裁不到任何一列"
            f"（來源範圍 {df.index.min()}..{df.index.max()}）"
        )
    got_lo = as_day(out.index.min())
    got_hi = as_day(out.index.max())
    if (got_lo, got_hi) != (as_day(lo), as_day(hi)):
        out.attrs["truncated"] = (got_lo, got_hi)
    return out


def load_window_nav(
    fund: str,
    start=None,
    end=None,
    cfg: dict | None = None,
) -> pd.DataFrame:
    """載入某檔「指定窗口」的淨值（訓練／評估用）。

    與 `load_nav()` 的差別：這裡要的是**特定窗口**，不是「該檔最新的一份」。
    來源順序＝ raw 精確窗口檔 → 歸檔精確窗口檔 → 全歷史快取（裁窗口）
    → `load_nav()` 最後備援（裁窗口）。找不到、或裁完一天都沒有，一律丟
    `FileNotFoundError`，讓呼叫端明確知道這個窗口缺資料（而不是拿到別段資料）。

    Parameters
    ----------
    fund
        基金代碼。
    start, end
        窗口起迄（`date` / `'YYYY-MM-DD'`）。兩者都必須給。
    cfg
        config dict（None＝現讀 config.toml）。

    Returns
    -------
    pd.DataFrame
        格式同 `load_nav()`：index=DatetimeIndex（交易日），
        columns=`nav` / `ret` / `log_nav`，已裁到 `[start, end]`。
    """
    code = str(fund).strip()
    if start is None or end is None:
        raise ValueError("load_window_nav 需要明確的 start 與 end")
    lo, hi = as_day(start), as_day(end)

    exact = get_raw_dir(cfg) / raw_filename(code, lo, hi)
    if exact.is_file():
        return _read_nav_csv(exact)

    archived = retired_path(code, lo, hi, cfg)
    if archived.is_file():
        return _read_nav_csv(archived)

    cached = _cached_nav_csv(code)
    if cached is not None:
        return _slice_or_raise(_read_nav_csv(cached), lo, hi, code, cached)

    try:
        df = load_nav(code, cfg=cfg)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"找不到窗口 {raw_filename(code, lo, hi)} 的淨值：{exc}"
        ) from exc
    return _slice_or_raise(df, lo, hi, code, "load_nav")


def log_nav(df: pd.DataFrame) -> pd.Series:
    """回傳 log 淨值序列（趨勢判斷用，消除淨值水平的差異）。"""
    return np.log(df["nav"].astype(float))
