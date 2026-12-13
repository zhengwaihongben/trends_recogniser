# -*- coding: utf-8 -*-
"""把「基金淨值」與「交易所價格」收斂成同一個抓取介面。

為什麼需要
----------
`annotate_gui` / `annotate.py` 的抓取入口原本只認東財基金（`trendseg.fetch`）。
個股（`600519`、`AAPL`）、指數（`SH000001`）雖然通過了代碼格式檢查，卻會被拿去
東財基金接口查詢而失敗。`trendseg.stockfetch` 已經有交易所資料（騰訊／Yahoo），
缺的只是一層「看代碼決定走哪條路」的分流。

分流規則（與 `trendseg.assets` 一致，只看代碼形狀與 `[assets].stocks`）：

* ``stock`` / ``index`` → `stockfetch`（騰訊 A 股/指數、Yahoo 美股；``hfq`` 後復權）
* 其餘（含場內 ETF/LOF 的 6 位數代碼）→ `trendseg.fetch`（東財累計淨值）
* ``US.AAPL`` 這種寫法正規化成 ``AAPL``（raw 檔名與 `data/.cache/stock/` 都用
  不帶市場前綴的寫法，見 `stockfetch.file_code`）。

對外介面刻意與既有呼叫端一致：

* `full_nav()` → ``(list[(date, float)], note)``：給 GUI 的全歷史抓取。
* `fetch_range_any()` → DataFrame（``Date/NAV/DailyReturn``，且 ``attrs`` 帶
  `fetch.SOURCE_USED_KEY`）：給 CLI 的區間抓取。

兩者對「抓不到」都拋 `fetch.FetchError`（`stockfetch.StockError` 是它的子類）。
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

from . import fetch as navfetch
from . import stockfetch
from .assets import asset_class

__all__ = [
    "EXCHANGE_CLASSES",
    "canonical_code",
    "fetch_range_any",
    "full_nav",
    "is_exchange",
    "kind_of",
    "nav_pairs",
]

#: 走交易所資料的資產類別（`trendseg.assets` 的類別名）。
EXCHANGE_CLASSES = ("stock", "index")

#: 正規化後可接受的代碼形狀：SH000001 / 000001 / 600519 / AAPL（US. 前綴已剝除）。
_CODE_RE = re.compile(r"^(?:[A-Z]{2}\d{6}|\d{1,12}|[A-Z]{1,6})$")
_MARKET_SIX_RE = re.compile(r"^(?:SH|SZ|BJ)(\d{6})$")


def canonical_code(code) -> str:
    """把使用者輸入正規化成專案內的代碼寫法（大寫、個股去市場前綴）。

    * 個股（`SH600519`、`US.AAPL`）→ 檔名形式 `600519` / `AAPL`，與
      `data/non_labelled/` 既有檔名、`data/.cache/stock/` 一致（避免同一個
      標的出現兩種代碼，切分時被當成兩支而洩漏）。
    * 指數（`SH000001`）保留前綴：裸 `000001` 在本專案是華夏成長（基金），
      且 `stockfetch.normalize_code("000001")` 會誤指別檔。
    * 基金（`024973`、`000001`）原樣。

    Raises
    ------
    fetch.FetchError
        空字串或形狀無法辨識。
    """
    text = str(code or "").strip().upper()
    if not text:
        raise navfetch.FetchError("代碼不可為空")
    if text.startswith("US."):
        text = text[3:]
    if not _CODE_RE.match(text):
        raise navfetch.FetchError(
            f"無法辨識的代碼：{code!r}（可用 6 位數字、SH000001 這類指數碼、美股 ticker）"
        )
    if asset_class(text) == "stock":
        match = _MARKET_SIX_RE.match(text)
        if match:  # SH600519 / SZ159915 → 600519 / 159915
            return match.group(1)
    return text


def kind_of(code) -> str:
    """``"exchange"``（走 stockfetch）或 ``"fund"``（走東財基金）。"""
    return "exchange" if asset_class(canonical_code(code)) in EXCHANGE_CLASSES else "fund"


def is_exchange(code) -> bool:
    """這個代碼是否該走交易所資料（個股／指數）。"""
    try:
        return kind_of(code) == "exchange"
    except navfetch.FetchError:
        return False


def nav_pairs(frame) -> list[tuple[date, float]]:
    """把 DataFrame（``Date``/``NAV``，或 DatetimeIndex）轉成升序、去重的 ``(date, nav)``。

    與 GUI 的 `annotate_gui.nav_pairs` 同語義：NAV ≤ 0 或無法解析的列丟掉，
    同一天只留最後一筆，回傳依日期排序。
    """
    if frame is None:
        return []
    if isinstance(frame, (list, tuple)):
        pairs: dict[date, float] = {}
        for item in frame:
            try:
                day, nav = item[0], float(item[1])
            except (TypeError, ValueError, IndexError):
                continue
            if nav > 0:
                pairs[day if isinstance(day, date) else pd.Timestamp(day).date()] = nav
        return sorted(pairs.items())

    df = pd.DataFrame(frame)
    if df.empty or "NAV" not in df.columns:
        return []
    if "Date" in df.columns:
        dates = pd.to_datetime(df["Date"], errors="coerce")
    else:
        dates = pd.to_datetime(df.index, errors="coerce")
    navs = pd.to_numeric(df["NAV"], errors="coerce")
    out: dict[date, float] = {}
    for day, nav in zip(dates, navs):
        if pd.isna(day) or pd.isna(nav) or float(nav) <= 0:
            continue
        out[day.date()] = float(nav)
    return sorted(out.items())


def _note(from_cache: bool, origin: str) -> str:
    base = "快取" if from_cache else "網路"
    origin = str(origin or "").strip()
    return f"{base}／{origin}" if origin else base


def full_nav(code, *, refresh: bool = False) -> tuple[list[tuple[date, float]], str]:
    """抓某個代碼的全歷史 ``(pairs, note)``；`refresh=True` 時無視快取重抓。

    Raises
    ------
    fetch.FetchError
        抓回的資料不足 2 筆，或來源端出錯。
    """
    canonical = canonical_code(code)
    if kind_of(canonical) == "exchange":
        history = stockfetch.full_history(canonical, refresh=refresh)
        pairs = nav_pairs(history.frame)
        if len(pairs) < 2:
            raise navfetch.FetchError(f"{canonical}：抓回的歷史不足 2 筆，無法標注")
        return pairs, _note(bool(history.from_cache), history.source)

    cached = getattr(navfetch, "cached_nav", None)
    if callable(cached):
        try:
            result = cached(canonical, refresh=refresh)
            frame = getattr(result, "frame", result)
            pairs = nav_pairs(frame)
            if len(pairs) >= 2:
                return pairs, _note(
                    bool(getattr(result, "from_cache", False)),
                    str(getattr(result, "source", "") or ""),
                )
        except Exception:  # noqa: BLE001 - 快取層壞掉不該擋住抓取，改走直抓
            pass
    frame = navfetch.fetch_cumulative_nav(canonical)
    pairs = nav_pairs(frame)
    if len(pairs) < 2:
        raise navfetch.FetchError(f"基金 {canonical}：抓回的累計淨值不足 2 筆，無法標注")
    return pairs, str(frame.attrs.get(navfetch.SOURCE_USED_KEY) or "").strip()


def fetch_range_any(
    code,
    start=None,
    end=None,
    *,
    source=None,
    refresh: bool = False,
    timeout: float | None = None,
):
    """抓 ``[start, end]`` 的日資料；回傳 ``Date/NAV/DailyReturn`` DataFrame。

    交易所商品走 `stockfetch.get_range`（attrs 會標上來源），基金走
    `fetch.fetch_range`（不支援 ``refresh``，沿用其快取策略）。

    ``timeout`` 只是為了與 `fetch.fetch_range` 的呼叫介面一致（交易所來源用
    自己的逾時），這裡接受但不使用。
    """
    canonical = canonical_code(code)
    if kind_of(canonical) == "exchange":
        frame = stockfetch.get_range(canonical, start, end, refresh=refresh)
        if frame is None or frame.empty:
            raise navfetch.FetchError(f"{canonical}：{start}..{end} 之間沒有資料")
        if not frame.attrs.get(navfetch.SOURCE_USED_KEY):
            frame.attrs[navfetch.SOURCE_USED_KEY] = stockfetch.source_for(canonical)
        return frame
    return navfetch.fetch_range(canonical, start, end, source=source)
