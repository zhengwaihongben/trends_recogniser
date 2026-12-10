#!/usr/bin/env python
"""訓練資料窗口規劃器：為趨勢分段模型補齊「1 年期」語料窗口（只規劃，不標注）。

背景
----
現有語料（143 窗／64 檔／3,604 段）分布偏斜：2018–2026 的窗幾乎沒有 5–9 交易日的
短方向段，2018／2021／2023／2025 的窗太少，且標的重複。這支腳本從一份**內建標的
清單**（寬基／行業／QDII／債券／商品／美股）抓全歷史，為 2018..2026 每年挑一批
「1 年期」窗口（預設每年 12 個，共 108 個），挑選規則見下。

窗口規則
--------
1. 每年一個日曆年窗口：該年**第一個交易日 .. 最後一個交易日**，且不超過該檔的
   資料末日（2026 年就截到資料末日）。
2. 該年可用交易日 < 200 不選（2026 放寬到 >= 180，因為年度還沒走完）。
3. 波動度 ``vol = std(daily_log_return, ddof=1) * sqrt(244)``，只用**該年窗口內**
   的日對日 log 報酬計算（``std`` 用 ddof=1，與 pandas 預設一致）。
4. 每年按 vol 由高到低挑，套限制：同一代碼全計畫最多 3 次且每年最多 1 次；
   同一類型每年最多 4 次；每年至少 1 個非「寬基」（候選足夠時，會用一個非寬基
   換掉最低 vol 的寬基）。
5. 去重：若 ``(代碼, 年)`` 窗口與 ``data/labelled``／``data/retired_raw``／
   ``data/non_labelled`` 既有檔案的重疊**占新窗口**的比例 > 50%，跳過並列報。
6. 檔名沿用專案慣例 ``data/non_labelled/<code>_<YYYYMMDD>_<YYYYMMDD>.csv``，三欄
   ``Date,NAV,DailyReturn``（NAV 復權後、DailyReturn 百分比、首列空字串）。
   個股／ETF／指數走 ``hfq``（後復權），基金走累計淨值（``trendseg.fetch`` 預設）。

模式
----
``--dry-run``（預設）只印計畫表，**不寫任何檔**；若另外顯式給 ``--plan-out``，
只寫那一份計畫 CSV（方便貼報告／留底），仍然不寫任何淨值檔。
``--write`` 才真的把窗口寫進 ``data/non_labelled/``（本輪刻意不用）。

介面
----
``TARGETS``                 內建標的清單（``Target``）
``load_history(target)``    唯一的抓取接點（測試 monkeypatch 這一層即可離線）
``annual_vol(nav)``         年化波動度（純函式）
``year_window(index, year)`` 年度窗口邊界（純函式）
``build_candidates(...)``   歷史 → 年度候選窗口（純函式）
``overlap_ratio(...)``      兩個日期區間的重疊比例（純函式）
``split_duplicates(...)``   去重（純函式）
``select_windows(...)``     每年挑選（純函式）
``window_rows(...)``        窗口 → 三欄寫檔表
``main(argv, ...)``         CLI 入口

限制：不新增第三方依賴；不用 ``np.dot``／``@``（這台機器的 BLAS DLL 會讓行程
無聲消失，詳見 ``trendseg/_env.py``）。
"""

from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

# --- 環境 bootstrap：必須早於任何 numpy / pandas 匯入 ------------------------
ROOT = Path(__file__).resolve().parent.parent
_ENV_ROOT = Path(r"C:\Users\user\anaconda3\envs\machine_learning")
if _ENV_ROOT.is_dir():
    _ENV_BIN = str(_ENV_ROOT / "Library" / "bin")
    os.environ["PATH"] = _ENV_BIN + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(_ENV_BIN)
        except OSError:
            pass
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trendseg import dataio, fetch, stockfetch  # noqa: E402

# --------------------------------------------------------------------------- #
# 常數
# --------------------------------------------------------------------------- #
TRADING_DAYS_PER_YEAR = 244
MIN_DAYS = 200
MIN_DAYS_2026 = 180
OVERLAP_LIMIT = 0.5
MAX_PER_CODE = 3
MAX_PER_TYPE = 4
MAX_PER_US = 3
BROAD = "寬基"
BOND = "債券"
US = "美股"
TYPE_ORDER = ("寬基", "行業", "QDII", "債券", "商品", "美股")
# 這些年份若「債券」類型一窗都沒選到，就硬塞該年 vol 最高的債券標的（擠掉最後一名）
BOND_FLOOR_YEARS = (2018, 2021, 2024, 2026)
FIRST_YEAR = 2018
LAST_YEAR = 2026
DEFAULT_PER_YEAR = 12

DEFAULT_PLAN_PATH = ROOT / "data" / "train_window_plan.csv"
PLAN_COLUMNS = (
    "code",
    "market",
    "type",
    "year",
    "start",
    "end",
    "days",
    "vol",
    "written",
    "note",
)

__all__ = [
    "TRADING_DAYS_PER_YEAR",
    "MIN_DAYS",
    "MIN_DAYS_2026",
    "OVERLAP_LIMIT",
    "MAX_PER_CODE",
    "MAX_PER_TYPE",
    "BROAD",
    "TYPE_ORDER",
    "FIRST_YEAR",
    "LAST_YEAR",
    "DEFAULT_PER_YEAR",
    "DEFAULT_PLAN_PATH",
    "PLAN_COLUMNS",
    "Target",
    "Window",
    "ExistingSpan",
    "Failure",
    "TARGETS",
    "file_code",
    "canonical_code",
    "min_days_for",
    "parse_years",
    "annual_vol",
    "year_window",
    "normalise_frame",
    "load_history",
    "collect_histories",
    "build_candidates",
    "overlap_ratio",
    "existing_spans",
    "split_duplicates",
    "select_windows",
    "window_rows",
    "write_window_csv",
    "write_plan",
    "format_table",
    "type_distribution",
    "main",
]


# --------------------------------------------------------------------------- #
# 標的清單
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Target:
    """一個候選標的。

    Attributes
    ----------
    code
        抓取代碼：A 股／ETF／指數為 ``SH510300`` 這種帶市場前綴的寫法、美股為
        ``US.SPY``、場外基金為純數字 ``162411``。
    market
        抓取方式：``fund``（場外基金，走 ``trendseg.fetch``）、``stock``（走
        ``stockfetch``／騰訊，含 ETF 與指數）、``us``（走 Yahoo）。
    type
        粗分類：寬基／行業／QDII／債券／商品／美股（**不是**抓取方式）。
    name
        中文名（只給輸出用）。
    fallback
        主抓取方式失敗時改試哪一個（QDII 的場外／場內兩條路都通，能用哪個走哪個）。
    """

    code: str
    market: str
    type: str
    name: str = ""
    fallback: str = ""

    @property
    def attempts(self) -> tuple[tuple[str, str], ...]:
        """依序嘗試的 ``(market, code)`` 清單。"""
        out = [(self.market, self.code)]
        if self.fallback and self.fallback != self.market:
            out.append((self.fallback, self.code))
        return tuple(out)


def file_code(target_or_code) -> str:
    """抓取代碼 → 檔名用代碼：``SH510300`` → ``510300``、``US.SPY`` → ``SPY``。

    場外基金（純數字）原樣回傳。
    """
    text = str(target_or_code).strip()
    if text.upper().startswith(stockfetch.US_PREFIX):
        return text[len(stockfetch.US_PREFIX):].upper()
    if len(text) == 8 and text[:2].upper() in {"SH", "SZ", "HK"} and text[2:].isdigit():
        return text[2:]
    return text


def canonical_code(code) -> str:
    """既有檔名／代碼 → 比對用的正規形式（去市場前綴、轉大寫）。"""
    return file_code(code).upper()


# 格式：(代碼, 抓取方式, 類型, 中文名[, fallback])
# 說明：513xxx 是滬市 ETF（騰訊 fqkline 抓得到），162411 等是 LOF（走場外基金較穩），
# 兩條路都試一次，抓不到就進失敗清單，不讓腳本 crash。
TARGETS: tuple[Target, ...] = (
    # ---- A 股 ETF／指數（stock，hfq）----
    Target("SH510300", "stock", BROAD, "滬深300ETF"),
    Target("SH510500", "stock", BROAD, "中證500ETF"),
    Target("SZ159915", "stock", BROAD, "創業板ETF"),
    Target("SH588000", "stock", BROAD, "科創50ETF"),
    Target("SZ159920", "stock", BROAD, "恒生ETF"),
    Target("SZ159949", "stock", BROAD, "創業板50ETF"),
    Target("SH512480", "stock", "行業", "半導體ETF"),
    Target("SH515790", "stock", "行業", "光伏ETF"),
    Target("SH516160", "stock", "行業", "新能源ETF"),
    Target("SH512660", "stock", "行業", "軍工ETF"),
    Target("SH512010", "stock", "行業", "醫藥ETF"),
    Target("SH512800", "stock", "行業", "銀行ETF"),
    Target("SH512000", "stock", "行業", "券商ETF"),
    Target("SH512400", "stock", "行業", "有色金屬ETF"),
    Target("SH515220", "stock", "行業", "煤炭ETF"),
    Target("SH512200", "stock", "行業", "房地產ETF"),
    Target("SZ159928", "stock", "行業", "消費ETF"),
    Target("SH512170", "stock", "行業", "醫療ETF"),
    Target("SH512690", "stock", "行業", "酒ETF"),
    Target("SH515030", "stock", "行業", "新能源車ETF"),
    Target("SZ159869", "stock", "行業", "遊戲ETF"),
    Target("SH512980", "stock", "行業", "傳媒ETF"),
    Target("SZ159611", "stock", "行業", "電力ETF"),
    Target("SH511010", "stock", "債券", "國債ETF"),
    Target("SH511260", "stock", "債券", "十年國債ETF"),
    Target("SH511380", "stock", "債券", "可轉債ETF"),
    Target("SH511180", "stock", "債券", "上證可轉債ETF"),
    # ---- QDII／商品（stock 優先，抓不到改走場外基金）----
    Target("SH513050", "stock", "QDII", "中概互聯ETF", fallback="fund"),
    Target("SH513100", "stock", "QDII", "納指ETF", fallback="fund"),
    Target("SH513500", "stock", "QDII", "標普500ETF", fallback="fund"),
    Target("SH513030", "stock", "QDII", "德國ETF", fallback="fund"),
    Target("SH513520", "stock", "QDII", "日經ETF", fallback="fund"),
    Target("SH513330", "stock", "QDII", "恒生互聯網ETF", fallback="fund"),
    Target("SZ159941", "stock", "QDII", "納指100ETF(深)", fallback="fund"),
    Target("SZ162411", "fund", "商品", "華寶標普油氣LOF", fallback="stock"),
    Target("SZ160216", "fund", "商品", "國泰大宗商品LOF", fallback="stock"),
    Target("SZ161125", "fund", "QDII", "易方達標普500LOF", fallback="stock"),
    Target("SZ164824", "fund", "QDII", "工銀印度LOF", fallback="stock"),
    Target("SH501018", "fund", "商品", "南方原油LOF", fallback="stock"),
    Target("SZ161226", "fund", "商品", "國投瑞銀白銀期貨LOF", fallback="stock"),
    Target("000216", "fund", "商品", "華安黃金ETF聯接"),
    # ---- 美股（us，Yahoo，hfq）----
    Target("US.SPY", "us", "美股", "S&P500"),
    Target("US.QQQ", "us", "美股", "納斯達克100"),
    Target("US.IWM", "us", "美股", "羅素2000"),
    Target("US.EEM", "us", "美股", "新興市場"),
    Target("US.FXI", "us", "美股", "中國大盤"),
    Target("US.KWEB", "us", "美股", "中概互聯網"),
    Target("US.ARKK", "us", "美股", "ARK創新"),
    Target("US.SMH", "us", "美股", "半導體"),
    Target("US.XLE", "us", "美股", "能源"),
    Target("US.XLF", "us", "美股", "金融"),
    Target("US.XLK", "us", "美股", "科技"),
    Target("US.XBI", "us", "美股", "生技"),
    Target("US.XLV", "us", "美股", "醫療"),
    Target("US.XLI", "us", "美股", "工業"),
    Target("US.XLB", "us", "美股", "原材料"),
    Target("US.XLU", "us", "美股", "公用事業"),
    Target("US.TLT", "us", "美股", "20年期美債"),
    Target("US.GLD", "us", "美股", "黃金"),
    Target("US.USO", "us", "美股", "原油"),
)


# --------------------------------------------------------------------------- #
# 資料結構
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Window:
    """一個候選（或選中）的年度窗口。"""

    target: Target
    year: int
    start: date
    end: date
    days: int
    vol: float

    @property
    def code(self) -> str:
        """檔名用代碼（``510300`` / ``SPY`` / ``162411``）。"""
        return file_code(self.target.code)

    @property
    def type(self) -> str:
        return self.target.type

    @property
    def market(self) -> str:
        return self.target.market

    @property
    def key(self) -> tuple[str, int]:
        return (self.code, self.year)


@dataclass(frozen=True)
class ExistingSpan:
    """既有資料檔的窗口（去重用）。"""

    code: str
    start: date
    end: date
    source: str = ""


@dataclass(frozen=True)
class Failure:
    """抓取失敗的一筆（進報告）。"""

    code: str
    market: str
    type: str
    name: str
    reason: str


# --------------------------------------------------------------------------- #
# 純函式：年份、窗口、波動
# --------------------------------------------------------------------------- #
def min_days_for(year: int) -> int:
    """該年最少需要幾個交易日才算一個合格窗口（2026 年度未完，放寬到 180）。"""
    return MIN_DAYS_2026 if int(year) >= LAST_YEAR else MIN_DAYS


def parse_years(text: str) -> list[int]:
    """解析 ``--years``：支援 ``2018-2026``、``2018,2019``、``2018-2020,2023``。"""
    years: list[int] = []
    for chunk in str(text).replace("，", ",").split(","):
        piece = chunk.strip()
        if not piece:
            continue
        if "-" in piece:
            lo_text, _, hi_text = piece.partition("-")
            lo, hi = int(lo_text), int(hi_text)
            if hi < lo:
                raise ValueError(f"年份區間反向：{piece!r}")
            years.extend(range(lo, hi + 1))
        else:
            years.append(int(piece))
    if not years:
        raise ValueError("--years 是空的")
    return sorted(dict.fromkeys(years))


def annual_vol(nav, *, periods: int = TRADING_DAYS_PER_YEAR) -> float:
    """年化波動度：``std(log(NAV_t / NAV_{t-1}), ddof=1) * sqrt(periods)``。

    只用傳進來的序列（呼叫端負責先裁到年度窗口），不跨窗口借用前一日。
    筆數不足 3（算不出 2 個以上 log 報酬）回 0.0。
    """
    values = np.asarray(nav, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 3:
        return 0.0
    log_returns = np.log(values[1:] / values[:-1])
    log_returns = log_returns[np.isfinite(log_returns)]
    if log_returns.size < 2:
        return 0.0
    return float(np.std(log_returns, ddof=1) * np.sqrt(periods))


def year_window(
    index: pd.DatetimeIndex, year: int
) -> tuple[date, date, int] | None:
    """該年的窗口 ``(首日, 末日, 交易日數)``；該年沒有資料回 None。

    首日＝該年第一個交易日的資料列、末日＝該年最後一個交易日的資料列（資料本身
    已裁到資料末日，所以 2026 年自然截斷）。``index`` 必須已排序、唯一。
    """
    if len(index) == 0:
        return None
    stamps = pd.DatetimeIndex(index)
    lo = pd.Timestamp(year=int(year), month=1, day=1)
    hi = pd.Timestamp(year=int(year), month=12, day=31)
    mask = (stamps >= lo) & (stamps <= hi)
    hit = stamps[mask]
    if len(hit) == 0:
        return None
    return hit[0].date(), hit[-1].date(), int(len(hit))


def normalise_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """任何 3 欄（Date/NAV）或 index=Date+NAV 的表 → 標準化全歷史表。

    回傳 index=DatetimeIndex（升冪、唯一、正規化到日）、單欄 ``NAV``（float、>0）。
    讀不出任何一筆就回空表（呼叫端視為該檔沒資料）。
    """
    if frame is None or len(frame) == 0:
        return pd.DataFrame({"NAV": pd.Series(dtype="float")},
                            index=pd.DatetimeIndex([], name="Date"))
    if "NAV" not in frame.columns:
        return pd.DataFrame({"NAV": pd.Series(dtype="float")},
                            index=pd.DatetimeIndex([], name="Date"))
    raw_dates = frame["Date"] if "Date" in frame.columns else pd.Series(np.asarray(frame.index))
    dates = pd.DatetimeIndex(pd.to_datetime(raw_dates, errors="coerce")).normalize()
    values = pd.to_numeric(frame["NAV"], errors="coerce")
    table = pd.DataFrame({"Date": dates, "NAV": values.to_numpy()})
    table = table.dropna(subset=["Date", "NAV"])
    table = table[table["NAV"] > 0]
    table = table.drop_duplicates(subset="Date", keep="last").sort_values("Date")
    out = table.set_index("Date")[["NAV"]].astype(float)
    out.index.name = "Date"
    return out


# --------------------------------------------------------------------------- #
# 抓取（唯一的連網接點）
# --------------------------------------------------------------------------- #
def _fetch_market_frame(market: str, code: str, timeout: float) -> pd.DataFrame:
    """按抓取方式拿全歷史（回傳未正規化的表）。"""
    if market == "fund":
        result = fetch.cached_nav(code, timeout=timeout)
        return result.frame
    history = stockfetch.full_history(code, adjust="hfq")
    return history.frame


def load_history(target: Target, *, timeout: float = 20.0) -> pd.DataFrame:
    """抓（或讀快取）該標的全歷史，回傳標準化表（index=Date、欄位 NAV）。

    依 ``target.attempts`` 逐條嘗試（場內／場外兩條路），全部失敗才丟
    ``fetch.FetchError``，訊息帶上每個方式的失敗原因。
    """
    errors: list[str] = []
    for market, code in target.attempts:
        try:
            frame = normalise_frame(_fetch_market_frame(market, code, timeout))
        except Exception as exc:  # noqa: BLE001 - 任何抓取失敗都只記一筆
            errors.append(f"{market}:{type(exc).__name__}: {_short(exc)}")
            continue
        if len(frame) >= 2:
            return frame
        errors.append(f"{market}:只有 {len(frame)} 筆資料")
    raise fetch.FetchError(
        f"{target.code} 抓取失敗（{'；'.join(errors) or '無可用方式'}）"
    )


def _short(exc: BaseException, limit: int = 150) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[:limit] + "…"


def collect_histories(
    targets, loader=None, *, timeout: float = 20.0, verbose: bool = True
) -> tuple[dict[str, pd.DataFrame], list[Failure]]:
    """逐檔抓全歷史；回傳 ``({code: frame}, [Failure, ...])``，永不因單檔失敗中斷。"""
    load = loader if loader is not None else (lambda t: load_history(t, timeout=timeout))
    histories: dict[str, pd.DataFrame] = {}
    failures: list[Failure] = []
    for index, target in enumerate(targets, start=1):
        if verbose:
            print(f"  [{index}/{len(targets)}] {target.code} {target.name} …", flush=True)
        try:
            frame = normalise_frame(load(target))
        except Exception as exc:  # noqa: BLE001 - 單檔失敗只記錄
            failures.append(
                Failure(
                    code=file_code(target.code),
                    market=target.market,
                    type=target.type,
                    name=target.name,
                    reason=f"{type(exc).__name__}: {_short(exc)}",
                )
            )
            continue
        if len(frame) < 2:
            failures.append(
                Failure(
                    code=file_code(target.code),
                    market=target.market,
                    type=target.type,
                    name=target.name,
                    reason=f"只有 {len(frame)} 筆資料",
                )
            )
            continue
        histories[target.code] = frame
    return histories, failures


# --------------------------------------------------------------------------- #
# 候選窗口
# --------------------------------------------------------------------------- #
def build_candidates(
    targets, histories: dict[str, pd.DataFrame], years, *, min_vol: float = 0.0
) -> list[Window]:
    """歷史 + 年份 → 所有合格的年度候選窗口（還沒套數量／類型限制）。"""
    out: list[Window] = []
    for target in targets:
        frame = histories.get(target.code)
        if frame is None or len(frame) < 2:
            continue
        index = pd.DatetimeIndex(frame.index)
        nav = frame["NAV"].to_numpy(dtype=float)
        for year in years:
            span = year_window(index, year)
            if span is None:
                continue
            start, end, days = span
            if days < min_days_for(year):
                continue
            mask = np.asarray(
                (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end)),
                dtype=bool,
            )
            vol = annual_vol(nav[mask])
            if vol < float(min_vol):
                continue
            out.append(Window(target, int(year), start, end, days, vol))
    return out


# --------------------------------------------------------------------------- #
# 去重
# --------------------------------------------------------------------------- #
def overlap_ratio(
    start: date, end: date, other_start: date, other_end: date
) -> float:
    """``[start, end]`` 與 ``[other_start, other_end]`` 的重疊**占前者**的比例。

    用日曆天數計算（含頭含尾）。前者是「新窗口」，所以回傳值回答的是「這個新
    窗口有多少比例已經被既有檔案覆盖」，這也是去重規則的語意。
    """
    lo = max(start, other_start)
    hi = min(end, other_end)
    if lo > hi:
        return 0.0
    span = (end - start).days + 1
    if span <= 0:
        return 0.0
    return float((hi - lo).days + 1) / float(span)


def existing_spans(cfg: dict | None = None) -> list[ExistingSpan]:
    """讀 ``data/labelled``、``data/retired_raw``、``data/non_labelled`` 的窗口。

    只讀檔名／內容首尾，不修改任何東西；讀不到的目錄當成空的。
    """
    groups = (
        ("labelled", lambda: dataio.list_label_entries(cfg)),
        ("retired_raw", lambda: dataio.list_retired_entries(cfg)),
        ("non_labelled", lambda: dataio.list_raw_entries(cfg)),
    )
    spans: list[ExistingSpan] = []
    for source, fetch_entries in groups:
        try:
            entries = fetch_entries()
        except Exception:  # noqa: BLE001 - 目錄不見／壞檔都不該擋規劃
            continue
        for entry in entries:
            spans.append(
                ExistingSpan(
                    code=canonical_code(entry.fund),
                    start=entry.start,
                    end=entry.end,
                    source=source,
                )
            )
    return spans


def split_duplicates(
    candidates, spans, *, limit: float = OVERLAP_LIMIT
) -> tuple[list[Window], list[tuple[Window, ExistingSpan, float]]]:
    """把與既有窗口重疊 > ``limit`` 的候選踢掉；回傳 ``(保留, [(候選, 既有, 比例)])``。"""
    by_code: dict[str, list[ExistingSpan]] = {}
    for span in spans:
        by_code.setdefault(canonical_code(span.code), []).append(span)

    kept: list[Window] = []
    skipped: list[tuple[Window, ExistingSpan, float]] = []
    for window in candidates:
        worst: tuple[ExistingSpan, float] | None = None
        for span in by_code.get(canonical_code(window.code), ()):
            ratio = overlap_ratio(window.start, window.end, span.start, span.end)
            if worst is None or ratio > worst[1]:
                worst = (span, ratio)
        if worst is not None and worst[1] > limit:
            skipped.append((window, worst[0], worst[1]))
        else:
            kept.append(window)
    return kept, skipped


# --------------------------------------------------------------------------- #
# 每年挑選
# --------------------------------------------------------------------------- #
def _type_cap(window_type: str, max_per_type: int, max_per_us: int | None) -> int:
    """類型上限；美股另有較緊的上限（``max_per_us``，None＝與其他類型同上限）。"""
    if window_type == US and max_per_us is not None:
        return max_per_us
    return max_per_type


def select_windows(
    candidates,
    years,
    per_year: int = DEFAULT_PER_YEAR,
    *,
    max_per_code: int = MAX_PER_CODE,
    max_per_type: int = MAX_PER_TYPE,
    max_per_us: int | None = MAX_PER_US,
    bond_floor_years=BOND_FLOOR_YEARS,
) -> tuple[list[Window], dict[tuple[str, int], str]]:
    """每年按 vol 由高到低挑 ``per_year`` 個，套代碼／類型上限與兩道保底。

    保底一：每年至少 1 個非「寬基」（候選足夠時），用 vol 最高的非寬基換掉
    vol 最低的寬基。保底二：``bond_floor_years`` 內若該年「債券」0 窗、而該年
    有債券候選，就把 vol 最高的債券硬塞進該年（優先擠掉 vol 最低的寬基，
    否則擠掉 vol 最低的非債券窗）；硬塞同樣受「同代碼 ≤ ``max_per_code``」約束。

    回傳 ``(選中的窗口（依年份、vol 排序）, {(code, year): 備註})``；備註只記
    「保底換人」這種非預設行為。
    """
    if per_year < 0:
        raise ValueError(f"per_year 不可為負（實際 {per_year}）")
    by_year: dict[int, list[Window]] = {int(y): [] for y in years}
    for window in candidates:
        if window.year in by_year:
            by_year[window.year].append(window)

    floor_years = {int(y) for y in bond_floor_years}
    chosen: list[Window] = []
    notes: dict[tuple[str, int], str] = {}
    code_uses: dict[str, int] = {}

    pools = {
        year: sorted(by_year[year], key=lambda w: (-w.vol, w.code, w.start))
        for year in by_year
    }
    # 年份順序：候選「代碼」越少的年份越先挑。代碼 ≤ max_per_code 是全局限制，
    # 若照年份遞增貪心，後面年份（例如資料只到當年的 2026）會被前面年份吃光
    # 可用代碼而湊不滿 per_year。
    order = sorted(
        by_year, key=lambda y: (len({window.code for window in pools[y]}), y)
    )

    picked_by_year: dict[int, list[Window]] = {year: [] for year in by_year}
    type_counts: dict[int, dict[str, int]] = {year: {} for year in by_year}
    cursors: dict[int, int] = {year: 0 for year in by_year}

    def _fits(year: int, window: Window) -> bool:
        if code_uses.get(window.code, 0) >= max_per_code:
            return False
        return type_counts[year].get(window.type, 0) < _type_cap(
            window.type, max_per_type, max_per_us
        )

    def _take(year: int) -> Window | None:
        """從該年池子游標往後找第一個符合上限的候選；找到就登記並前進游標。"""
        pool = pools[year]
        while cursors[year] < len(pool):
            window = pool[cursors[year]]
            cursors[year] += 1
            if window in picked_by_year[year] or not _fits(year, window):
                continue
            picked_by_year[year].append(window)
            type_counts[year][window.type] = (
                type_counts[year].get(window.type, 0) + 1
            )
            code_uses[window.code] = code_uses.get(window.code, 0) + 1
            return window
        return None

    def _register(year: int, window: Window) -> None:
        picked_by_year[year].append(window)
        type_counts[year][window.type] = type_counts[year].get(window.type, 0) + 1
        code_uses[window.code] = code_uses.get(window.code, 0) + 1

    # 保底二（先預留）：指定年份先卡一個「債券」名額。債券 vol 天生很低，若等
    # 輪抽結束才硬塞，債券代碼的 3 次額度很可能已被別年吃光（2026 就塞不進來），
    # 所以先保留；保留同樣受「同代碼 ≤max_per_code」約束。
    for year in sorted(floor_years & set(by_year)):
        if len(picked_by_year[year]) >= per_year:
            continue
        bond = next(
            (
                window
                for window in pools[year]
                if window.type == BOND and _fits(year, window)
            ),
            None,
        )
        if bond is not None:
            _register(year, bond)
            notes[bond.key] = "保底債券（該年保留）"

    # 蛇形輪抽：每一輪每個年份各拿一個「當前最高 vol 且不違反上限」的候選。
    # 這樣高波動年份不會在前面幾輪就把別年的代碼額度吃光，每年都盡量接近滿額。
    for _round in range(per_year):
        progressed = False
        for year in order:
            if len(picked_by_year[year]) >= per_year:
                continue
            if _take(year) is not None:
                progressed = True
        if not progressed:
            break

    for year in order:
        picked = picked_by_year[year]
        pool = pools[year]
        type_count = type_counts[year]

        # 保底一：每年至少 1 個非「寬基」（候選足夠時）：用 vol 最高的非寬基換掉
        # vol 最低的寬基
        if picked and all(window.type == BROAD for window in picked):
            replacement = next(
                (
                    window
                    for window in pool
                    if window.type != BROAD
                    and window not in picked
                    and type_count.get(window.type, 0)
                    < _type_cap(window.type, max_per_type, max_per_us)
                    and code_uses.get(window.code, 0) < max_per_code
                ),
                None,
            )
            victim = min(picked, key=lambda w: w.vol) if picked else None
            if replacement is not None and victim is not None:
                picked.remove(victim)
                picked.append(replacement)
                type_count[victim.type] = max(0, type_count.get(victim.type, 0) - 1)
                type_count[replacement.type] = type_count.get(replacement.type, 0) + 1
                code_uses[victim.code] = max(0, code_uses.get(victim.code, 0) - 1)
                code_uses[replacement.code] = code_uses.get(replacement.code, 0) + 1
                notes[replacement.key] = f"保底非寬基（取代 {victim.code}）"

        # 保底二：指定年份至少 1 個「債券」
        if year in floor_years and not any(w.type == BOND for w in picked):
            bond = next(
                (
                    window
                    for window in pool
                    if window.type == BOND
                    and window not in picked
                    and code_uses.get(window.code, 0) < max_per_code
                ),
                None,
            )
            if bond is not None:
                type_count[bond.type] = type_count.get(bond.type, 0) + 1
                if len(picked) < per_year:
                    picked.append(bond)
                    code_uses[bond.code] = code_uses.get(bond.code, 0) + 1
                    notes[bond.key] = "保底債券（補足名額）"
                else:
                    evictable = [w for w in picked if w.type == BROAD] or [
                        w for w in picked if w.type != BOND
                    ]
                    victim = (
                        min(evictable, key=lambda w: (w.vol, w.code))
                        if evictable
                        else None
                    )
                    if victim is not None:
                        type_count[victim.type] = max(
                            0, type_count.get(victim.type, 0) - 1
                        )
                        code_uses[victim.code] = max(
                            0, code_uses.get(victim.code, 0) - 1
                        )
                        picked.remove(victim)
                        picked.append(bond)
                        code_uses[bond.code] = code_uses.get(bond.code, 0) + 1
                        notes[bond.key] = f"保底債券（取代 {victim.code}）"
                    else:
                        picked.append(bond)
                        code_uses[bond.code] = code_uses.get(bond.code, 0) + 1
                        notes[bond.key] = "保底債券（補足名額）"

    for year in order:
        chosen.extend(
            sorted(picked_by_year[year], key=lambda w: (-w.vol, w.code))
        )

    chosen.sort(key=lambda w: (w.year, -w.vol, w.code))
    return chosen, notes


# --------------------------------------------------------------------------- #
# 寫檔
# --------------------------------------------------------------------------- #
def window_rows(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """把窗口切成寫檔用的三欄表（``Date,NAV,DailyReturn``）。

    NAV 為復權後淨值（4 位小數）；DailyReturn 是百分比（4 位小數、首列空字串，
    第一列不借用窗口外的前一日）。窗口內不足 2 筆丟 ``fetch.FetchError``。
    """
    index = pd.DatetimeIndex(frame.index)
    mask = (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
    slice_ = frame.loc[mask]
    if len(slice_) < 2:
        raise fetch.FetchError(
            f"{start}..{end} 只有 {len(slice_)} 筆，不足 2 筆無法寫成淨值序列"
        )
    nav = slice_["NAV"].astype(float)
    returns = (nav / nav.shift(1) - 1.0) * 100.0
    values = returns.round(4).astype(object).where(returns.notna(), "")
    values.iloc[0] = ""
    return pd.DataFrame(
        {
            "Date": pd.DatetimeIndex(slice_.index).strftime("%Y-%m-%d"),
            "NAV": nav.round(4).to_numpy(),
            "DailyReturn": values.to_numpy(),
        }
    )[list(fetch.COLUMNS)]


def write_window_csv(
    frame: pd.DataFrame, start: date, end: date, path, code: str, window=None
) -> Path:
    """寫一個窗口到 ``path``（三欄、utf-8-sig）；父目錄不存在會建。

    ``code`` 只用在錯誤訊息；``window``（有給時）用來檢查檔名與內容首尾一致。
    """
    rows = window_rows(frame, start, end)
    target = fetch.write_nav_csv(rows, path)
    if window is not None:
        first = str(rows["Date"].iloc[0])
        last = str(rows["Date"].iloc[-1])
        wanted = f"{start.isoformat()}..{end.isoformat()}"
        got = f"{first}..{last}"
        if wanted != got:
            raise fetch.FetchError(
                f"{code} 寫入 {target} 後首尾不一致（預期 {wanted}，實際 {got}）"
            )
    return target


def write_plan(rows, path) -> Path:
    """把計畫寫成 CSV（欄序固定，純 utf-8、不帶 BOM；父目錄不存在會建）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(list(rows), columns=list(PLAN_COLUMNS))
    table.to_csv(target, index=False, encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
# 輸出格式
# --------------------------------------------------------------------------- #
def _pad(text: str, width: int) -> str:
    """依終端顯示寬度補空白（中文算 2 格）。"""
    wide = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - wide)


def type_distribution(windows) -> list[tuple[str, int]]:
    """``[window, ...]`` → 依 ``TYPE_ORDER`` 排好的 ``[(類型, 個數)]``（只列 >0）。"""
    counts: dict[str, int] = {}
    for window in windows:
        counts[window.type] = counts.get(window.type, 0) + 1
    ordered = [name for name in TYPE_ORDER if counts.get(name)]
    ordered += [name for name in sorted(counts) if name not in TYPE_ORDER]
    return [(name, counts[name]) for name in ordered]


def format_table(windows, notes: dict | None = None) -> list[str]:
    """每年一段的計畫表（純文字行）；沒有窗口的年份也會印一行。"""
    notes = notes or {}
    lines: list[str] = []
    years = sorted({w.year for w in windows})
    by_year: dict[int, list[Window]] = {}
    for window in windows:
        by_year.setdefault(window.year, []).append(window)
    for year in years:
        group = sorted(by_year[year], key=lambda w: (-w.vol, w.code))
        lines.append(f"== {year}：{len(group)} 窗 ==")
        lines.append(
            "  "
            + _pad("代碼", 9)
            + _pad("類型", 6)
            + _pad("起", 12)
            + _pad("訖", 12)
            + _pad("交易日", 8)
            + _pad("vol", 9)
            + "備註"
        )
        for window in group:
            lines.append(
                "  "
                + _pad(window.code, 9)
                + _pad(window.type, 6)
                + _pad(window.start.isoformat(), 12)
                + _pad(window.end.isoformat(), 12)
                + _pad(str(window.days), 8)
                + _pad(f"{window.vol:.4f}", 9)
                + notes.get(window.key, "")
            )
        dist = type_distribution(group)
        lines.append(
            "  類型分布：" + "、".join(f"{name} {count}" for name, count in dist)
        )
    return lines


def _plan_row(window: Window, *, written: int, note: str) -> list:
    return [
        window.code,
        window.market,
        window.type,
        window.year,
        window.start.isoformat(),
        window.end.isoformat(),
        window.days,
        round(window.vol, 4),
        written,
        note,
    ]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="規劃趨勢分段模型的 1 年期訓練窗口（預設只印計畫，不寫檔）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只印計畫表、不寫任何檔（預設行為；與 --write 同時給時以 --dry-run 為準）",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="真的把窗口寫進 data/non_labelled/（本輪不要用）",
    )
    parser.add_argument(
        "--per-year",
        type=int,
        default=DEFAULT_PER_YEAR,
        help=f"每年挑幾個窗口（預設 {DEFAULT_PER_YEAR}）",
    )
    parser.add_argument(
        "--years",
        default=f"{FIRST_YEAR}-{LAST_YEAR}",
        help=f"年份清單，支援 2018-2026 或 2018,2019（預設 {FIRST_YEAR}-{LAST_YEAR}）",
    )
    parser.add_argument(
        "--min-vol",
        type=float,
        default=0.0,
        help="低於這個年化波動度的候選直接丟掉（預設 0＝不過濾）",
    )
    parser.add_argument(
        "--max-per-type",
        type=int,
        default=MAX_PER_TYPE,
        help=f"每年每類型最多幾個窗口（預設 {MAX_PER_TYPE}）",
    )
    parser.add_argument(
        "--max-per-us",
        type=int,
        default=MAX_PER_US,
        help=f"每年「美股」類型最多幾個窗口（預設 {MAX_PER_US}，較其他類型緊）",
    )
    parser.add_argument(
        "--plan-out",
        default=None,
        help=f"計畫 CSV 路徑（預設 {DEFAULT_PLAN_PATH}，只在 --write 時寫）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="淨值檔輸出目錄（預設 data/non_labelled；測試用）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="單次抓取逾時秒數（預設 20）",
    )
    return parser


def main(
    argv=None,
    *,
    loader=None,
    existing=None,
    targets=None,
    out_dir=None,
) -> int:
    """CLI 入口；回傳 process exit code（0＝跑完，單檔失敗不算錯誤）。

    Parameters
    ----------
    argv
        參數清單（None＝讀 ``sys.argv[1:]``）。
    loader
        抓取函式 ``target -> DataFrame``；測試注入假資料用（None＝``load_history``）。
    existing
        既有窗口清單或回傳清單的函式；測試注入用（None＝讀三個資料目錄）。
    targets
        標的清單（None＝``TARGETS``）。
    out_dir
        淨值檔輸出目錄（None＝``dataio.get_raw_dir()``）。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    write_mode = bool(args.write) and not bool(args.dry_run)
    years = parse_years(args.years)
    target_list = list(TARGETS if targets is None else targets)
    raw_setting = out_dir if out_dir is not None else args.out_dir
    raw_dir = Path(raw_setting) if raw_setting else dataio.get_raw_dir()
    plan_path = Path(args.plan_out) if args.plan_out is not None else DEFAULT_PLAN_PATH

    print("訓練窗口規劃器", flush=True)
    print(
        f"  年份 {years[0]}..{years[-1]}（{len(years)} 年）｜每年 {args.per_year} 窗"
        f"｜類型上限 {args.max_per_type}（美股 {args.max_per_us}）"
        f"｜min_vol {args.min_vol}｜模式 {'寫檔' if write_mode else 'dry-run（不寫檔）'}",
        flush=True,
    )
    print(
        f"  標的清單 {len(target_list)} 檔（寬基／行業／QDII／債券／商品／美股）"
        f"｜債券保底年份 {'/'.join(str(y) for y in BOND_FLOOR_YEARS)}",
        flush=True,
    )
    print("\n[1/4] 抓全歷史（有快取就直接用）", flush=True)
    histories, failures = collect_histories(
        target_list, loader, timeout=args.timeout
    )
    print(f"  可用 {len(histories)} 檔、失敗 {len(failures)} 檔", flush=True)

    print("\n[2/4] 建年度候選窗口", flush=True)
    candidates = build_candidates(
        target_list, histories, years, min_vol=args.min_vol
    )
    print(f"  合格候選 {len(candidates)} 個（窗口 >= 交易日門檻且 vol >= min_vol）", flush=True)

    if existing is None:
        spans = existing_spans()
    elif callable(existing):
        spans = existing()
    else:
        spans = list(existing)
    print(f"  既有窗口 {len(spans)} 個（labelled／retired_raw／non_labelled）", flush=True)
    kept, duplicates = split_duplicates(candidates, spans)
    print(f"  去重後 {len(kept)} 個、重疊 >{int(OVERLAP_LIMIT * 100)}% 跳過 {len(duplicates)} 個", flush=True)

    print("\n[3/4] 每年挑選", flush=True)
    chosen, notes = select_windows(
        kept,
        years,
        args.per_year,
        max_per_type=args.max_per_type,
        max_per_us=args.max_per_us,
    )
    print(f"  選中 {len(chosen)} 窗", flush=True)
    for year in years:
        count = sum(1 for window in chosen if window.year == year)
        flag = "" if count >= args.per_year else f"  ← 只湊到 {count}/{args.per_year}"
        print(f"    {year}: {count} 窗{flag}", flush=True)

    print("\n[4/4] 計畫表", flush=True)
    for line in format_table(chosen, notes):
        print(line, flush=True)

    # 代碼使用次數（上限 3 次／代碼）
    usage: dict[str, int] = {}
    for window in chosen:
        usage[window.code] = usage.get(window.code, 0) + 1
    if usage:
        top = sorted(usage.items(), key=lambda item: (-item[1], item[0]))
        print(
            "\n代碼使用次數：" + "、".join(f"{code}×{count}" for code, count in top),
            flush=True,
        )

    if duplicates:
        print(f"\n去重跳過（重疊 >{int(OVERLAP_LIMIT * 100)}%）共 {len(duplicates)} 筆：", flush=True)
        for window, span, ratio in sorted(
            duplicates, key=lambda item: (item[0].year, item[0].code)
        ):
            print(
                f"  {window.code} {window.year} {window.start}..{window.end} "
                f"與 {span.source}/{span.code}_{span.start}_{span.end} "
                f"重疊 {ratio * 100:.0f}%",
                flush=True,
            )

    if failures:
        print(f"\n抓取失敗 {len(failures)} 檔（已跳過）：", flush=True)
        for failure in failures:
            print(
                f"  {failure.code} [{failure.type}] {failure.name}：{failure.reason}",
                flush=True,
            )
    else:
        print("\n抓取失敗：無", flush=True)

    # 寫檔（--write）或只寫計畫 CSV（顯式 --plan-out）
    plan_rows: list[list] = []
    written_count = 0
    if write_mode:
        print(f"\n寫入淨值檔 → {raw_dir}", flush=True)
        for window in chosen:
            frame = histories.get(window.target.code)
            target_path = raw_dir / dataio.raw_filename(
                window.code, window.start, window.end
            )
            note = notes.get(window.key, "")
            try:
                if frame is None:
                    raise fetch.FetchError("沒有可用的歷史資料")
                write_window_csv(
                    frame, window.start, window.end, target_path, window.code, window
                )
            except Exception as exc:  # noqa: BLE001 - 單檔寫入失敗只記一筆
                print(
                    f"  ✗ {window.code} {window.year}：{type(exc).__name__}: {_short(exc)}",
                    flush=True,
                )
                plan_rows.append(_plan_row(window, written=0, note=f"寫入失敗：{_short(exc, 60)}"))
                continue
            written_count += 1
            print(f"  ✓ {target_path.name}", flush=True)
            plan_rows.append(_plan_row(window, written=1, note=note))
    else:
        for window in chosen:
            plan_rows.append(_plan_row(window, written=0, note=notes.get(window.key, "")))

    if write_mode or args.plan_out is not None:
        written_plan = write_plan(plan_rows, plan_path)
        print(f"\n計畫 CSV：{written_plan}（{len(plan_rows)} 列）", flush=True)
    else:
        print("\n計畫 CSV：未寫（dry-run；要留底請顯式給 --plan-out）", flush=True)

    print("\n=== 計畫 CSV ===", flush=True)
    print(",".join(PLAN_COLUMNS), flush=True)
    for row in plan_rows:
        print(",".join(str(cell) for cell in row), flush=True)

    print(
        f"\n總窗數 {len(chosen)}（寫入 {written_count}）｜"
        f"每年 {args.per_year} 窗目標、去重跳過 {len(duplicates)}、失敗 {len(failures)}",
        flush=True,
    )
    dist = type_distribution(chosen)
    print("總類型分布：" + "、".join(f"{name} {count}" for name, count in dist), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
