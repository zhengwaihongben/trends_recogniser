"""標注窗口（--start / --end）：把基金歷史裁到使用者指定的日期區間。

為什麼要有這支模組
------------------
同一檔基金有十年以上淨值，但標注往往只做人手選定的一段（例如 2024 年之後）。
`trendseg.labeling.validate()` 的 `incomplete` / `segment_long` / tiling 全都是
「以傳進來的 index 為準」，所以「選窗口」實作上等於「先把 index 裁好再交給
下游」。裁切規則只寫在這裡，標注器（tools/labeler.py）、入口程式（annotate.py）
與驗證腳本（scripts/validate_labels.py）共用，避免三邊對日期格式的容忍度不同。

`DEFAULT_START` 是專案唯一的預設起點：要改預設只改這裡，不要在各處硬寫日期。
"""

from __future__ import annotations

import datetime
import re

import pandas as pd

# 未指定 --start 時的預設起點（互動模式的預設值、--list 的「建議窗口」都用它）。
DEFAULT_START = "2024-01-01"

_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

__all__ = [
    "DEFAULT_START",
    "parse_day",
    "as_index",
    "clip_index",
    "window_bounds",
    "suggest_window",
    "fmt_window",
    "outside_counts",
]


def as_index(nav_index) -> pd.DatetimeIndex:
    """把任意日期序列轉成 naive、正規化到 00:00 的 DatetimeIndex。"""
    idx = pd.DatetimeIndex(pd.to_datetime(nav_index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def parse_day(text, *, name: str = "日期") -> pd.Timestamp | None:
    """解析 `YYYY-MM-DD`。

    空白 / None 回 None（代表「不指定」）。格式不對丟 `ValueError`，訊息可直接
    印給使用者（繁中）；這裡不吞錯，因為呼叫端要決定是重問還是退出。
    """
    if text is None:
        return None
    if isinstance(text, (pd.Timestamp, datetime.date, datetime.datetime)):
        # 已經解析過的日期物件（例如 window_bounds 把 Timestamp 再傳回來）直接放行
        return pd.Timestamp(text).normalize()
    s = str(text).strip()
    if not s:
        return None
    if not _DAY_RE.fullmatch(s):
        raise ValueError(f"{name}格式錯誤：{text!r}（要 YYYY-MM-DD，例如 2024-01-01）")
    try:
        ts = pd.Timestamp(s)
    except (ValueError, TypeError):
        raise ValueError(f"{name}不是有效日期：{text!r}") from None
    if pd.isna(ts):
        raise ValueError(f"{name}不是有效日期：{text!r}")
    return ts.normalize()


def clip_index(index, start=None, end=None) -> pd.DatetimeIndex:
    """把交易日索引裁到 `[start, end]`（兩端都含當日；端點可為 None）。

    只保留原本就在索引裡的日期，不補值也不重取樣——窗口邊界就是窗口內第一個
    / 最後一個交易日，`labeling.validate()` 的首尾檢查因此自然通過。
    """
    idx = as_index(index)
    lo = parse_day(start, name="開始日期")
    hi = parse_day(end, name="結束日期")
    if lo is not None:
        idx = idx[idx >= lo]
    if hi is not None:
        idx = idx[idx <= hi]
    return idx


def window_bounds(index, start=None, end=None) -> tuple[pd.DatetimeIndex, str]:
    """裁到 `[start, end]`，並把「不能用」的窗口翻成繁中訊息。

    回傳 `(裁剪後索引, 錯誤訊息)`；成功時訊息是空字串，失敗時索引是空的
    （呼叫端不必再自己判斷先後順序、格式、空窗口）。
    """
    full = as_index(index)
    try:
        lo = parse_day(start, name="開始日期")
        hi = parse_day(end, name="結束日期")
    except ValueError as exc:
        return full[:0], str(exc)
    if lo is not None and hi is not None and lo > hi:
        return full[:0], f"開始日期 {lo.date()} 晚於結束日期 {hi.date()}"
    idx = clip_index(full, lo, hi)
    if len(idx) == 0:
        rng = fmt_window(lo, hi)
        return idx, f"窗口 {rng} 內沒有交易日"
    return idx, ""


def suggest_window(index) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """建議窗口：`max(該檔首日, DEFAULT_START) .. 該檔末日`。

    若整檔都在預設起點之前（很舊就停止更新的基金），退回整段歷史，避免建議出
    一個空窗口。
    """
    idx = as_index(index)
    if len(idx) == 0:
        return None, None
    lo = max(idx[0], pd.Timestamp(DEFAULT_START).normalize())
    if lo > idx[-1]:
        return idx[0], idx[-1]
    return lo, idx[-1]


def fmt_window(start, end) -> str:
    """格式化成 `2024-01-01..2026-12-02`；None 顯示為 `-`。"""

    def _one(value) -> str:
        if value is None:
            return "-"
        ts = pd.Timestamp(value)
        return "-" if pd.isna(ts) else ts.date().isoformat()

    return f"{_one(start)}..{_one(end)}"


def outside_counts(df, index, *, scale: str = "main") -> tuple[int, int]:
    """數標注框裡「窗口外」的段：回傳 `(完全在窗口外, 跨越窗口邊界)`。

    只算指定的 scale（預設 main）；日期解析不出來的列不計入，留給 validate 去
    報 bad_date。完全在窗口外的段開啟時會被 normalize 丟掉，跨越邊界的段會被
    裁到窗口端點——兩者都該在狀態列提醒使用者。
    """
    idx = as_index(index)
    if df is None or len(df) == 0 or len(idx) == 0:
        return 0, 0
    rows = df
    if "scale" in df.columns:
        rows = df[df["scale"].astype(str).str.strip() == scale]
    if len(rows) == 0:
        return 0, 0
    starts = pd.to_datetime(rows["start_date"], errors="coerce")
    ends = pd.to_datetime(rows["end_date"], errors="coerce")
    outside = (ends < idx[0]) | (starts > idx[-1])
    clipped = (~outside.fillna(False)) & ((starts < idx[0]) | (ends > idx[-1]))
    return int(outside.fillna(False).sum()), int(clipped.fillna(False).sum())
