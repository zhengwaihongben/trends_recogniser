"""`annotate_gui.py` 的可測邏輯：純函式，**不 import tkinter、不 import pandas**。

介面（Tk 元件、執行緒、子進程）全部留在 `annotate_gui.py`；所有「輸入 → 值」的
判斷（日期解析、日誌格式、Treeview 摘要、快選區間、區間交集、validate 輸出解析）
都放這裡。好處是 `tests/test_annotate_gui.py` 不需要顯示器、不會連網、不會拖進
numpy / matplotlib，跑起來是毫秒級。

日期一律用 `datetime.date` 傳遞；文字格式固定 `YYYY-MM-DD`（與
`trendseg.window.parse_day()`、標注器 CLI 的 `--start/--end` 同一套）。
"""

from __future__ import annotations

import errno
import os
import re
import shutil
from datetime import date, datetime
from pathlib import Path

from annotate_common import (
    MODEL_SOURCE,
    REVIEWED as LABEL_REVIEWED,
    SEEDED as LABEL_SEEDED,
    parse_validate_summary,
    review_state_of,
)

__all__ = [
    "ACTION_BUTTONS",
    "CANDIDATE_ONLY_STATUS",
    "DEFAULT_START",
    "DELETE_BUTTON",
    "DELETE_CANDIDATE_DIR",
    "DELETE_DIR",
    "DELETE_IN_PROGRESS_DIR",
    "DELETE_TITLE",
    "FORCE_REFRESH_LABEL",
    "IN_PROGRESS_HINT",
    "IN_PROGRESS_STATUS",
    "LOG_TIME_FMT",
    "MISSING_RAW_NOTE",
    "MODEL_SOURCE",
    "PARTIAL_STATUS",
    "QUICK_KINDS",
    "QUICK_ONE_YEAR",
    "QUICK_THREE_YEARS",
    "QUICK_DATA_START",
    "UNLABELED_STATUS",
    "parse_day",
    "parse_window",
    "label_window",
    "double_click_log",
    "button_summary",
    "fmt_log_line",
    "label_status",
    "partial_status",
    "in_progress_status",
    "is_in_progress_row",
    "window_text",
    "written_log",
    "summarize_raw",
    "blank_record",
    "merge_window_records",
    "row_key",
    "row_has_raw",
    "row_has_in_progress",
    "row_status",
    "row_days_text",
    "row_values",
    "status_bar",
    "missing_raw_log",
    "suggest_dates",
    "years_back",
    "quick_dates",
    "pick_range",
    "parse_validate_summary",
    "backup_stamp",
    "backup_path_for",
    "describe_delete",
    "describe_delete_in_progress",
    "labelled_warning",
    "delete_raw_files",
    "delete_in_progress_file",
]

# 未指定開始日期時的預設起點。與 `trendseg.window.DEFAULT_START` 同值；這裡刻意
# 複製一份常數，避免為了拿一個字串而把 pandas 拖進這個純邏輯模組。
DEFAULT_START = "2024-01-01"

# 日誌每行的時間戳格式（HH:MM:SS）。
LOG_TIME_FMT = "%H:%M:%S"

# 三個日期快選按鈕（文字直接當按鈕標籤與 `quick_dates()` 的 kind）。
QUICK_ONE_YEAR = "近1年"
QUICK_THREE_YEARS = "近3年"
QUICK_DATA_START = "資料起點"
QUICK_KINDS = (QUICK_ONE_YEAR, QUICK_THREE_YEARS, QUICK_DATA_START)

# 動作列：只抓取 / 抓取並標注 / 離開；勾選框不算按鈕（見 `button_summary()`）。
# 「只抓取」是單獨的抓取入口：只把淨值寫進 data/non_labelled/ 就結束，不開標注器。
ACTION_BUTTONS = ("只抓取", "抓取並標注", "離開")

# 「抓取並標注」左側的勾選框文字：勾了＝無視快取、一定重抓。
FORCE_REFRESH_LABEL = "強制重新抓取（忽略快取）"

# 清單下方的「刪除此窗口」按鈕：沒有選取列時 disabled（見 `annotate_gui.py`）。
DELETE_BUTTON = "刪除此窗口"
# 確認對話框的標題；內容由 `describe_delete()` 產生。
DELETE_TITLE = "刪除此窗口"

# 刪除＝搬到這三個目錄（**不是**真的 unlink）：時間戳接在原檔名後面。
# 這裡是相對路徑的預設值；GUI 會以專案根目錄解析後傳絕對路徑進來。
# `deleted_in_progress/` 只放 `data/in_progress/` 的半成品（原始淨值與 labelled 不動）。
DELETE_DIR = Path("data") / ".tmp" / "deleted_raw"
DELETE_CANDIDATE_DIR = Path("data") / ".tmp" / "deleted_candidate"
DELETE_IN_PROGRESS_DIR = Path("data") / ".tmp" / "deleted_in_progress"

# 清單「標注狀態」欄的五種字樣（優先序：已標注 > 進行中 > 已開啟 > 只有候選 > 未標注）。
UNLABELED_STATUS = "未標注"
CANDIDATE_ONLY_STATUS = "只有候選"
IN_PROGRESS_STATUS = "進行中"
PARTIAL_STATUS = "已開啟"

# 只有進度檔、原始淨值檔已不在：交易日數無從得知，狀態要加註這句（標注器也開不起來）。
MISSING_RAW_NOTE = "（原始淨值已缺失）"

# 清單下方說明文字：講清楚「進行中」是什麼狀態。
IN_PROGRESS_HINT = "進行中＝按過 Ctrl+S 但還沒按完成"

# labelled 檔 source 欄的「模型預標」值（與 `tools/labeler_logic.MODEL` 同值）。
# 由 `annotate_common` 提供：CLI 與 GUI 讀同一份標注檔，不能各有一個字串常數。
# 仍含此值的窗口算「已開啟」還沒審完。

# 備份檔名用的時間戳格式：`YYYYMMDD_HHMMSS`。
BACKUP_TIME_FMT = "%Y%m%d_%H%M%S"

_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def parse_day(text, name: str = "日期") -> date | None:
    """解析 `YYYY-MM-DD`；空白 / None 回 None，格式或日期不合法丟 `ValueError`。

    訊息可直接顯示給使用者（繁中）。與 `trendseg.window.parse_day()` 的差別：
    這裡回 `datetime.date`，不接受 `2024-1-1` 這種非零填充寫法（CLI 也不接受，
    兩邊保持一致）。
    """
    if text is None:
        return None
    if isinstance(text, datetime):
        return text.date()
    if isinstance(text, date):
        return text
    s = str(text).strip()
    if not s:
        return None
    if not _DAY_RE.fullmatch(s):
        raise ValueError(f"{name}格式錯誤：{s!r}（要 YYYY-MM-DD，例如 2024-01-01）")
    try:
        return date(int(s[0:4]), int(s[5:7]), int(s[8:10]))
    except ValueError:
        raise ValueError(f"{name}不是有效日期：{s!r}") from None


def parse_window(
    start_text,
    end_text,
    *,
    default_start=DEFAULT_START,
    default_end=None,
) -> tuple[date, date]:
    """把表單兩個日期欄解析成 `(開始, 結束)`。

    空白＝用預設值：開始 → `default_start`；結束 → `default_end`（None 表今天）。
    格式錯、日期不存在、`開始 > 結束` 都丟 `ValueError`（訊息含是哪一欄）。
    """
    lo = parse_day(start_text, "開始日期")
    if lo is None:
        lo = parse_day(default_start, "開始日期")
    if lo is None:
        raise ValueError("開始日期不可空白（要 YYYY-MM-DD，例如 2024-01-01）")

    hi = parse_day(end_text, "結束日期")
    if hi is None:
        hi = parse_day(default_end if default_end is not None else date.today(), "結束日期")
    if hi is None:
        raise ValueError("結束日期不可空白（要 YYYY-MM-DD，例如 2026-12-04）")

    if lo > hi:
        raise ValueError(f"開始日期 {lo.isoformat()} 晚於結束日期 {hi.isoformat()}")
    return lo, hi


def label_window(
    raw_span,
    start_text=None,
    end_text=None,
    *,
    default_start=DEFAULT_START,
    today=None,
) -> tuple[date, date]:
    """雙擊清單要開的標注窗口：該檔 raw 實際區間優先，沒有才用輸入框。

    `raw_span` 是 `(首日, 末日)`（date / ISO 字串皆可，即
    `fetch.existing_raw_window()` 的回傳值）。它不存在、端點解析不出來、首日晚於
    末日或只有一端時，退回 `parse_window()`：空白欄位照預設值補（起＝
    `default_start`，迄＝`today`／今天）。
    """
    if raw_span is not None:
        try:
            span = tuple(raw_span)
            first = parse_day(span[0], "資料起點") if len(span) >= 2 else None
            last = parse_day(span[1], "資料終點") if len(span) >= 2 else None
        except (TypeError, ValueError):
            first = last = None
        if first is not None and last is not None and first <= last:
            return first, last
    return parse_window(
        start_text, end_text, default_start=default_start, default_end=today
    )


def double_click_log(fund, window_days) -> str:
    """雙擊清單開標注器時的一行日誌（固定格式，測試靠它驗文案）。

    例：`雙擊 024973：直接開啟標注器（資料 2025-08-01..2026-12-04）`
    """
    code = str(fund or "").strip() or "-"
    start, end = window_days
    return f"雙擊 {code}：直接開啟標注器（資料 {_fmt_day(start)}..{_fmt_day(end)}）"


def button_summary(labels=None) -> str:
    """動作列按鈕摘要：`按鈕：抓取並標注 / 離開（2 顆）`。

    `--selftest` 與測試共用；`labels` 省略時用 `ACTION_BUTTONS`。
    """
    items = tuple(labels) if labels is not None else ACTION_BUTTONS
    return f"按鈕：{' / '.join(str(item) for item in items)}（{len(items)} 顆）"


def fmt_log_line(ts, msg) -> str:
    """組一行日誌：`HH:MM:SS 訊息`。

    `ts` 可傳 `datetime` / `time` / 任何有 `strftime()` 的物件 / 字串（ISO 時間
    會轉成時分秒，其他字串原樣使用）；行尾換行一併去掉，避免日誌框多出空行。
    """
    text = str(msg).replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    return f"{_stamp(ts)} {text}"


def _stamp(ts) -> str:
    """把時間物件 / 字串轉成 `HH:MM:SS`。"""
    if isinstance(ts, datetime):
        return ts.strftime(LOG_TIME_FMT)
    if isinstance(ts, str):
        text = ts.strip()
        if not text:
            return datetime.now().strftime(LOG_TIME_FMT)
        try:
            return datetime.fromisoformat(text).strftime(LOG_TIME_FMT)
        except ValueError:
            return text
    if hasattr(ts, "strftime"):
        try:
            return ts.strftime(LOG_TIME_FMT)
        except (ValueError, TypeError):
            pass
    return datetime.now().strftime(LOG_TIME_FMT)


def _fmt_day(value) -> str:
    """單一日期 → `YYYY-MM-DD`；None / 空白顯示 `-`。"""
    if value is None:
        return "-"
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    return text or "-"


def _fmt_int(value) -> str:
    """整數欄位 → 字串；None 顯示 `-`，轉不動就原樣顯示。"""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(int(value))
    try:
        return str(int(value))
    except (TypeError, ValueError):
        text = str(value).strip()
        return text or "-"


def window_text(first=None, last=None, start=None, end=None) -> str:
    """窗口欄文字：優先用實際首尾交易日，沒有才用請求的起訖日。

    例：`2025-08-01..2026-12-04`；兩端都沒有時顯示 `-`。
    """
    left = _fmt_day(first if first is not None else start)
    right = _fmt_day(last if last is not None else end)
    if left == "-" and right == "-":
        return "-"
    return f"{left}..{right}"


def _segment_count(segments) -> int | None:
    """段數轉正整數；None、讀不到、非正數一律回 None（＝當作沒有段落）。"""
    try:
        n = None if segments is None else int(segments)
    except (TypeError, ValueError):
        return None
    if n is None or n <= 0:
        return None
    return n


def label_status(segments) -> str:
    """標注狀態欄文字：`未標注` / `已標注 N 段`（段數讀不到一律算未標注）。"""
    n = _segment_count(segments)
    if n is None:
        return UNLABELED_STATUS
    return f"已標注 {n} 段"


def partial_status(segments) -> str:
    """`已開啟 N 段`：labelled 檔已寫出，但還含 `source="model"` 的列（沒審完）。"""
    n = _segment_count(segments)
    if n is None:
        return UNLABELED_STATUS
    return f"{PARTIAL_STATUS} {n} 段"


def in_progress_status(segments) -> str:
    """`進行中 N 段`：`data/in_progress/` 進度檔的段數；讀不到就只寫「進行中」。"""
    n = _segment_count(segments)
    if n is None:
        return IN_PROGRESS_STATUS
    return f"{IN_PROGRESS_STATUS} {n} 段"


def written_log(path, bars=None, first=None, last=None) -> str:
    """「只抓取 / 抓取並標注」寫檔後的一行日誌（含筆數與實際區間）。

    例：`已寫入 non_labelled/024973_20250801_20261204.csv（320 筆，2025-08-01..2026-12-04）`
    """
    name = str(path or "").replace("\\", "/")
    name = name.rsplit("/", 1)[-1] if "/" in name else name
    where = window_text(first, last)
    parts = []
    if bars is not None:
        parts.append(f"{_fmt_int(bars)} 筆")
    if where != "-":
        parts.append(where)
    tail = f"（{'，'.join(parts)}）" if parts else ""
    return f"已寫入 non_labelled/{name or '-'}{tail}"


def summarize_raw(infos) -> list[tuple[str, str, str, str]]:
    """把每個窗口轉成 Treeview 的四欄（代碼 / 窗口 / 交易日數 / 標注狀態）。

    輸入是 dict 的序列（一檔一窗口一筆），可含鍵 `fund`（或 `code`）、`first`、
    `last`、`start`、`end`、`bars`、`segments`、`status`；缺鍵、None、讀不到的
    日期一律顯示 `-`。回傳值直接餵給 `Treeview.insert(values=...)`。
    """
    rows: list[tuple[str, str, str, str]] = []
    for info in infos or ():
        data = info or {}
        code = str(data.get("fund") or data.get("code") or "").strip()
        where = window_text(
            data.get("first"),
            data.get("last"),
            start=data.get("start"),
            end=data.get("end"),
        )
        status = data.get("status")
        if status is None:
            status = label_status(data.get("segments"))
        rows.append(
            (code or "-", where, _fmt_int(data.get("bars")), str(status) or "未標注")
        )
    return rows


def suggest_dates(
    fund, today, first_day=None, *, default_start=DEFAULT_START
) -> tuple[str, str]:
    """「資料起點」的 `(開始, 結束)` 文字：起＝該檔 raw 首日，迄＝today。

    `first_day` 是該檔現有 raw 檔首日（date / ISO 字串 / None），由呼叫端查好傳
    進來——這支不碰檔案系統，才測得動。沒有基金代碼或查不到首日時退回
    `default_start`。
    """
    end = parse_day(today, "今天") or date.today()
    day = None
    if str(fund or "").strip():
        day = parse_day(first_day, "資料起點")
    if day is None:
        day = parse_day(default_start, "預設起點")
    if day is None:
        day = end
    if day > end:  # 資料首日晚於今天（資料異常）→ 不給出反向區間
        day = end
    return day.isoformat(), end.isoformat()


def years_back(today, years: int) -> date:
    """`today` 往前推 `years` 年；2/29 遇到非閏年退回 2/28。"""
    day = parse_day(today, "今天") or date.today()
    try:
        return day.replace(year=day.year - int(years))
    except ValueError:
        return day.replace(year=day.year - int(years), day=28)


def quick_dates(
    kind: str, today, first_day=None, *, default_start=DEFAULT_START
) -> tuple[str, str]:
    """快選按鈕 → `(開始, 結束)` 文字。認不得的 kind 丟 `ValueError`。"""
    end = parse_day(today, "今天") or date.today()
    if kind == QUICK_ONE_YEAR:
        return years_back(end, 1).isoformat(), end.isoformat()
    if kind == QUICK_THREE_YEARS:
        return years_back(end, 3).isoformat(), end.isoformat()
    if kind == QUICK_DATA_START:
        day = parse_day(first_day, "資料起點")
        if day is None:
            day = parse_day(default_start, "預設起點") or end
        return min(day, end).isoformat(), end.isoformat()
    raise ValueError(f"未知的快選種類：{kind!r}（可用 {' / '.join(QUICK_KINDS)}）")


def _max_day(left: date | None, right: date | None) -> date | None:
    """兩者取大；None 代表「不限」這一端。"""
    if left is None:
        return right
    if right is None:
        return left
    return left if left >= right else right


def _min_day(left: date | None, right: date | None) -> date | None:
    """兩者取小；None 代表「不限」這一端。"""
    if left is None:
        return right
    if right is None:
        return left
    return left if left <= right else right


def pick_range(
    requested: tuple[date | None, date | None],
    available: tuple[date | None, date | None],
) -> tuple[date | None, date | None, bool]:
    """「請求區間」與「資料實際區間」取交集。

    Parameters
    ----------
    requested
        `(起, 迄)`；`None` 表示該端不限（使用者留白）。
    available
        該檔資料實際首尾交易日 `(first, last)`。

    Returns
    -------
    (start, end, adjusted)
        * 交集非空 → `(交集起, 交集迄, 邊界是否被夾動)`
        * 交集為空（請求整段落在資料範圍外）→ `(None, None, True)`；
          呼叫端據此改用 `available`，並先問使用者要不要換區間。

    夾邊只影響「超出資料範圍」的那一端；請求原本就在資料範圍內時
    `adjusted` 為 False，介面不必多印提示。
    """
    req_lo, req_hi = requested
    avail_lo, avail_hi = available
    lo = _max_day(req_lo, avail_lo)
    hi = _min_day(req_hi, avail_hi)
    if lo is not None and hi is not None and lo > hi:
        return None, None, True
    adjusted = lo != req_lo or hi != req_hi
    return lo, hi, adjusted


# `parse_validate_summary()` 由 `annotate_common` 提供（CLI / GUI 共用；上面的
# import 已把它匯入本模組，`__all__` 與既有呼叫端不受影響）。


# --------------------------------------------------------------------------- #
# 刪除此窗口：備份檔名、確認文案、搬移（不碰 data/labelled/）
# --------------------------------------------------------------------------- #
def backup_stamp(when=None) -> str:
    """時間戳字串 `YYYYMMDD_HHMMSS`；`when` 省略＝現在。

    接受 `datetime` / `date` / ISO 字串 / 已經是 `YYYYMMDD_HHMMSS` 的字串；
    日期（沒有時間）補 `_000000`，`YYYYMMDD` 同理。解析不出來的字串原樣
    （去掉空白與路徑分隔字元）當後綴，至少不會讓整個流程爆掉。
    """
    if when is None:
        return datetime.now().strftime(BACKUP_TIME_FMT)
    if isinstance(when, datetime):
        return when.strftime(BACKUP_TIME_FMT)
    if isinstance(when, date):
        return f"{when.strftime('%Y%m%d')}_000000"
    text = str(when).strip()
    if not text:
        return datetime.now().strftime(BACKUP_TIME_FMT)
    try:
        return datetime.fromisoformat(text).strftime(BACKUP_TIME_FMT)
    except ValueError:
        pass
    if re.fullmatch(r"\d{8}_\d{6}", text):
        return text
    if re.fullmatch(r"\d{8}", text):
        return f"{text}_000000"
    cleaned = re.sub(r"[^0-9A-Za-z]+", "", text)[:15]
    return cleaned or datetime.now().strftime(BACKUP_TIME_FMT)


def backup_path_for(path, when=None, *, backup_root=None) -> Path:
    """要搬去的備份路徑：`<backup_root>/<原檔名去副檔名>_<時間戳><副檔名>`。

    例：`data/non_labelled/024973_20250801_20261204.csv` →
    `data/.tmp/deleted_raw/024973_20250801_20261204_20261205_134506.csv`。
    保留原檔名（含窗口起訖），同一秒撞名由 `delete_raw_files()` 加流水號解決。
    """
    src = Path(path)
    root = Path(backup_root) if backup_root is not None else DELETE_DIR
    suffix = src.suffix or ".csv"
    return root / f"{src.stem}_{backup_stamp(when)}{suffix}"


def _entry_value(entry, *names, default=None):
    """從 `RawEntry`（物件）或 dict 取第一個不是 None 的欄位。"""
    for name in names:
        value = entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)
        if value is not None:
            return value
    return default


def describe_delete(entry) -> str:
    """刪除確認對話框的內容：代碼 / 窗口 / 交易日數＋備份與不動 labelled 的說明。

    `entry` 可以是 `dataio.RawEntry` 或含 `fund`/`start`/`end`/`days`（或
    `code`/`first`/`last`/`bars`）的 dict。這支不碰檔案系統，測試可直接比對文字。
    """
    fund = str(_entry_value(entry, "fund", "code", default="") or "").strip() or "-"
    where = window_text(_entry_value(entry, "start", "first"), _entry_value(entry, "end", "last"))
    days = _fmt_int(_entry_value(entry, "days", "bars"))
    return (
        f"基金代碼：{fund}\n"
        f"窗口　　：{where}\n"
        f"交易日數：{days}\n\n"
        "確定要刪除 data/non_labelled/ 裡的這個原始淨值檔嗎？\n\n"
        "原始檔會先備份到 data/.tmp/deleted_raw/，\n"
        "候選檔（若有）會搬到 data/.tmp/deleted_candidate/。\n"
        "不會動到 data/labelled/ 底下任何檔案。"
    )


# --------------------------------------------------------------------------- #
# 清單一列：原始窗口 ∪ 進行中窗口（同一窗口只一列，狀態以「進行中」優先）
# --------------------------------------------------------------------------- #
# `blank_record()` 產生的來源記錄欄位；`merge_window_records()` 逐欄補值。
_RECORD_FIELDS = (
    "raw_path",
    "raw_days",
    "label_segments",
    "label_has_model",
    "in_progress_path",
    "in_progress_segments",
    "candidate_path",
)


def row_key(fund, start=None, end=None) -> tuple[str, str, str]:
    """窗口識別鍵 `(基金代碼, 起始 ISO, 結束 ISO)`：清單去重與排序都靠它。

    同一個 `(fund, start, end)` 不論來自 `data/non_labelled/` 還是
    `data/in_progress/`，算出來的鍵都一樣，所以兩種來源的同一窗口只會留一列。
    """
    code = str(fund or "").strip() or "-"
    return code, _fmt_day(start), _fmt_day(end)


def blank_record(fund, start=None, end=None) -> dict:
    """一個窗口的來源記錄（欄位全空），供 `merge_window_records()` 逐項補值。"""
    record: dict = {"fund": row_key(fund, start, end)[0], "start": start, "end": end}
    record.update({name: None for name in _RECORD_FIELDS})
    record["label_has_model"] = False
    return record


def merge_window_records(records) -> list[dict]:
    """把 raw / in_progress 等來源記錄併成「一窗口一列」，回傳排好序的清單。

    同一 `(fund, start, end)` 出現多次（例如 raw 與 in_progress 各一筆）只留一列；
    欄位先到先贏、空值由後到的補上，`label_has_model` 取聯集。輸入可以是
    `dataio.RawEntry` 或 `blank_record()` 產生的 dict。回傳的 dict 欄位與
    `annotate_gui.WindowRow` 一一對應，可直接 `WindowRow(**row)`。
    """
    merged: dict[tuple[str, str, str], dict] = {}
    for source in records or ():
        if source is None:
            continue
        fund = _entry_value(source, "fund", "code")
        start = _entry_value(source, "start", "first")
        end = _entry_value(source, "end", "last")
        key = row_key(fund, start, end)
        row = merged.get(key)
        if row is None:
            row = blank_record(fund, start, end)
            merged[key] = row
        for name in _RECORD_FIELDS:
            value = _entry_value(source, name)
            if value is None:
                continue
            if name == "label_has_model":
                row[name] = bool(row.get(name)) or bool(value)
            elif row.get(name) is None:
                row[name] = value
    return [merged[key] for key in sorted(merged)]


def row_has_raw(record) -> bool:
    """這一列是否還有原始淨值檔（＝標注器開得起來、交易日數算得出來）。"""
    if _entry_value(record, "raw_path") is not None:
        return True
    return bool(_entry_value(record, "has_raw", default=False))


def row_has_in_progress(record) -> bool:
    """這一列是否有進行中的標注進度（`data/in_progress/` 有檔）。"""
    if _entry_value(record, "in_progress_path") is not None:
        return True
    return bool(_entry_value(record, "has_in_progress", default=False))


def row_status(record) -> str:
    """清單「標注狀態」欄文字。優先序：

    1. `已標注 N 段`：labelled 有段，且已無 `source="model"` 的列（審完了）
    2. `進行中 N 段`：`data/in_progress/` 有進度檔（同窗口有 raw 也以進行中優先）
    3. `已開啟 N 段`：labelled 有段，但仍含 model 列（開過、沒審完）
    4. `只有候選`：只有 candidates 檔
    5. `未標注`：三者都沒有

    沒有 raw、只剩進度檔的列（狀況 2）會在後面加註 `（原始淨值已缺失）`，
    因為標注器少了原始淨值就開不起來；labelled 已存在的情況（狀況 1／3）
    不受影響——那本來就是標注完成的正常狀態（raw 可能已被退休刪除）。

    「已標注 vs 已開啟」的判定來自 `annotate_common.review_state_of()`：這是
    CLI `--list/--next` 用的同一份 predicate，兩邊不會再對同一個檔給出不同答案
    （空檔、壞檔都不算審核過）。
    """
    segments = _segment_count(_entry_value(record, "label_segments"))
    seeded = review_state_of(
        segments, bool(_entry_value(record, "label_has_model", default=False))
    )
    if seeded == LABEL_REVIEWED:
        return f"已標注 {segments} 段"
    if row_has_in_progress(record):
        text = in_progress_status(_entry_value(record, "in_progress_segments"))
        if not row_has_raw(record):
            return f"{text}{MISSING_RAW_NOTE}"
        return text
    if seeded == LABEL_SEEDED:
        return partial_status(segments)
    if _entry_value(record, "candidate_path") is not None or bool(
        _entry_value(record, "has_candidate", default=False)
    ):
        return CANDIDATE_ONLY_STATUS
    return UNLABELED_STATUS


def is_in_progress_row(record) -> bool:
    """這一列在清單上是否顯示為「進行中」（＝刪除時只搬進度檔）。

    以 `row_status()` 的結果判斷，而不是只看有沒有進度檔：
    labelled 已審完的窗口即使殘留進度檔，顯示的仍是「已標注 N 段」，
    刪除時要維持「刪原始檔」的既有行為。
    """
    return row_status(record).startswith(IN_PROGRESS_STATUS)


def row_days_text(record) -> str:
    """清單「交易日數」欄：raw 的交易日數；只剩進度檔（無 raw）時顯示 `-`。"""
    if not row_has_raw(record):
        return "-"
    return _fmt_int(_segment_count(_entry_value(record, "raw_days", "days", "bars")))


def row_values(record) -> tuple[str, str, str, str]:
    """來源記錄 → Treeview 一列（代碼 / 窗口 / 交易日數 / 標注狀態）。"""
    return summarize_raw(
        [
            {
                "fund": _entry_value(record, "fund", "code"),
                "start": _entry_value(record, "start", "first"),
                "end": _entry_value(record, "end", "last"),
                "bars": row_days_text(record),
                "status": row_status(record),
            }
        ]
    )[0]


def status_bar(rows, prefix: str = "就緒") -> str:
    """底部狀態列文字：`就緒（6 個窗口，進行中 2）`。"""
    items = list(rows or ())
    progress = sum(1 for row in items if row_has_in_progress(row))
    return f"{prefix}（{len(items)} 個窗口，進行中 {progress}）"


def missing_raw_log(fund, start=None, end=None) -> str:
    """雙擊「只有進度檔」的列時的日誌：缺原始淨值，標注器開不起來。"""
    code = str(fund or "").strip() or "-"
    where = window_text(start=start, end=end)
    target = code if where == "-" else f"{code} {where}"
    return f"找不到原始淨值檔，無法開啟標注器；請先重新抓取 {target}"


def labelled_warning(label_name) -> str:
    """該窗口已有標注檔時的一行提醒（只刪原始檔，不碰標注檔）。"""
    name = str(label_name or "").strip() or "-"
    return f"注意：此窗口已有標注檔 {name}，本次只刪除原始檔"


def _unique_path(target: Path) -> Path:
    """同一秒撞名時加流水號：`<stem>_1.csv`、`<stem>_2.csv`…，不覆蓋舊備份。"""
    if not target.exists():
        return target
    serial = 1
    while True:
        candidate = target.parent / f"{target.stem}_{serial}{target.suffix}"
        if not candidate.exists():
            return candidate
        serial += 1


def _copy_then_remove(src: Path, target: Path) -> None:
    """跨磁碟搬移的退路：複製 → fsync → 刪來源。

    `os.replace()` 跨 volume（junction、外接碟、另一個磁碟機）會丟 `EXDEV`／
    `OSError`，直接讓刪除流程失敗；這裡改成先寫完整內容再刪來源。複製中途
    失敗就把半成品刪掉並把例外往外丟——絕不留下「來源已刪、內容卻不完整」。
    """
    try:
        with open(src, "rb") as fh, open(target, "wb") as out:
            shutil.copyfileobj(fh, out)
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        try:
            target.unlink()
        except OSError:
            pass
        raise
    os.unlink(src)


def _move_file(src: Path, target: Path) -> Path:
    """把檔案搬到 `target`（先建目錄）並回新路徑；用 `os.replace` 覆蓋同名檔。

    跨磁碟時 `os.replace` 會失敗，改走 `_copy_then_remove()`（複製＋fsync＋
    unlink）；其他錯誤照原樣往上丟，呼叫端會把它印成「搬移失敗」而不是謊報成功。
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, target)
    except OSError as exc:
        if getattr(exc, "errno", None) != errno.EXDEV:
            raise
        _copy_then_remove(Path(src), target)
    return target


def delete_raw_files(
    raw_path,
    candidate_path=None,
    when=None,
    *,
    backup_root=None,
    candidate_backup_root=None,
) -> dict:
    """把某窗口的原始檔（與候選檔）**搬**到備份目錄，回傳結果摘要（不丟例外）。

    Parameters
    ----------
    raw_path
        `data/non_labelled/<code>_<s>_<e>.csv`（不存在＝`raw_missing`，不報錯）。
    candidate_path
        `data/candidates/<同窗口>.csv`；None 或不存在就略過。
    when
        備份檔名的時間戳（測試傳固定時間）；省略＝現在。
    backup_root / candidate_backup_root
        備份目錄（GUI 傳 `data/.tmp/deleted_raw/`、`data/.tmp/deleted_candidate/`）。

    Returns
    -------
    dict
        `raw_removed` / `raw_backup` / `raw_missing` / `candidate_removed` /
        `candidate_backup` / `candidate_missing` / `messages`（可直接印進日誌）。
        **這支永遠不碰 `data/labelled/`**：標注檔存不存在由呼叫端自己判斷。
    """
    raw = Path(raw_path)
    backup_dir = Path(backup_root) if backup_root is not None else DELETE_DIR
    candidate_dir = (
        Path(candidate_backup_root)
        if candidate_backup_root is not None
        else DELETE_CANDIDATE_DIR
    )
    result: dict = {
        "raw_path": raw,
        "raw_backup": None,
        "raw_removed": False,
        "raw_missing": False,
        "candidate_path": None,
        "candidate_backup": None,
        "candidate_removed": False,
        "candidate_missing": False,
        "messages": [],
    }

    if not raw.is_file():
        result["raw_missing"] = True
        result["messages"].append(f"檔案已不存在：{raw}")
    else:
        try:
            target = _move_file(raw, _unique_path(backup_path_for(raw, when, backup_root=backup_dir)))
        except OSError as exc:
            result["messages"].append(f"搬移原始檔失敗：{type(exc).__name__}: {exc}")
        else:
            result["raw_backup"] = target
            result["raw_removed"] = True
            result["messages"].append(f"已刪除原始檔（備份 → {target}）")

    if candidate_path is not None:
        candidate = Path(candidate_path)
        result["candidate_path"] = candidate
        if candidate == raw:
            pass  # 同一條路徑不可以搬兩次
        elif not candidate.is_file():
            result["candidate_missing"] = True
        else:
            try:
                target = _move_file(
                    candidate,
                    _unique_path(backup_path_for(candidate, when, backup_root=candidate_dir)),
                )
            except OSError as exc:
                result["messages"].append(f"搬移候選檔失敗：{type(exc).__name__}: {exc}")
            else:
                result["candidate_backup"] = target
                result["candidate_removed"] = True
                result["messages"].append(f"已搬移候選檔（備份 → {target}）")

    return result


# --------------------------------------------------------------------------- #
# 刪除「進行中」進度檔：只搬 data/in_progress/，raw 與 labelled 一律不動
# --------------------------------------------------------------------------- #
def describe_delete_in_progress(entry) -> str:
    """刪除「進行中」列的確認文案：講清楚只刪進度、raw 與 labelled 都不動。

    `entry` 可以是 `annotate_gui.WindowRow` 或含 `fund`/`start`/`end`/
    `in_progress_segments`（或 `days`/`segments`）的 dict。這支不碰檔案系統。
    """
    fund = str(_entry_value(entry, "fund", "code", default="") or "").strip() or "-"
    where = window_text(_entry_value(entry, "start", "first"), _entry_value(entry, "end", "last"))
    segments = _fmt_int(
        _entry_value(entry, "in_progress_segments", "days", "segments")
    )
    return (
        f"基金代碼：{fund}\n"
        f"窗口　　：{where}\n"
        f"進度段數：{segments}\n\n"
        "確定要刪除 data/in_progress/ 裡的進行中標注進度嗎？\n\n"
        "這是刪除進行中的標注進度，原始淨值與已完成的標注都不會動：\n"
        "進度檔會先搬到 data/.tmp/deleted_in_progress/，\n"
        "data/non_labelled/ 與 data/labelled/ 底下的檔案一律不動。"
    )


def delete_in_progress_file(path, when=None, *, backup_root=None) -> dict:
    """把進行中的進度檔**搬**到備份目錄，回傳結果摘要（不丟例外）。

    只搬 `data/in_progress/<code>_<s>_<e>.csv` 這一支；同一窗口的原始淨值檔與
    labelled 檔完全不碰（這支連它們的路徑都不會有）。不存在＝`in_progress_missing`，
    不報錯（沿用 `delete_raw_files()` 的風格）。

    Returns
    -------
    dict
        `in_progress_path` / `in_progress_backup` / `in_progress_removed` /
        `in_progress_missing` / `messages`（可直接印進日誌）。
    """
    progress = Path(path)
    backup_dir = (
        Path(backup_root) if backup_root is not None else DELETE_IN_PROGRESS_DIR
    )
    result: dict = {
        "in_progress_path": progress,
        "in_progress_backup": None,
        "in_progress_removed": False,
        "in_progress_missing": False,
        "messages": [],
    }
    if not progress.is_file():
        result["in_progress_missing"] = True
        result["messages"].append(f"檔案已不存在：{progress}")
        return result
    try:
        target = _move_file(
            progress, _unique_path(backup_path_for(progress, when, backup_root=backup_dir))
        )
    except OSError as exc:
        result["messages"].append(f"搬移進度檔失敗：{type(exc).__name__}: {exc}")
    else:
        result["in_progress_backup"] = target
        result["in_progress_removed"] = True
        result["messages"].append(f"已刪除進行中進度（備份 → {target}）")
    return result
