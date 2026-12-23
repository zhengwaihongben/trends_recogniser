"""推論畫面的純邏輯層：資料整理、模型載入、推論、解碼與摘要。

這一層**不 import tkinter**，所以 `tests/test_predict_logic.py` 可以直接測，
GUI 只負責把結果畫出來。所有模型／解碼都走既有模組，不在這裡另寫一套：

* Stage 2：`scripts.run_stage2.window_probs(params, nav_df, cfg)`
* Stage 1：`scripts.run_stage1.window_probs(models, nav_df, cfg)`
* 解碼：`trendseg.decode.decode_segments(dir_probs, index, cfg, boundary_probs)`

`decode_segments()` 的第三個位置參數是 cfg、第四個才是 boundary_probs；本檔
只用關鍵字傳 boundary_probs，避免日後再看錯順序。
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
import threading
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# scripts/ 沒有 __init__.py，且兩支 run_stage*.py 彼此以同層模組 import；
# 把 scripts/ 放進 sys.path 再 import，和 predict_stage1.py 的做法一致。
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_stage1 import window_probs as _stage1_window_probs  # noqa: E402
from run_stage2 import window_probs as _stage2_window_probs  # noqa: E402
from trendseg import dataio  # noqa: E402
from trendseg import fetch as trend_fetch  # noqa: E402
from trendseg import fitseg as trend_fitseg  # noqa: E402
from trendseg import model as trend_model  # noqa: E402
from trendseg import navsource as trend_navsource  # noqa: E402
from trendseg import stage1 as trend_stage1  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import evaluate_window  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.train_data import zscore_settings as _zscore_settings  # noqa: E402

__all__ = [
    "ENGINE_STAGE1",
    "ENGINE_STAGE2",
    "ENGINE_LABELS",
    "LABEL_ORDER",
    "LABEL_TEXT",
    "LABEL_COLORS",
    "DEFAULT_MODEL_PATHS",
    "MIN_WARN_DAYS",
    "FULL_FEATURE_DAYS",
    "parse_date",
    "parse_date_range",
    "default_boundary_weight",
    "validate_boundary_weight",
    "GRANULARITY_BALANCED",
    "GRANULARITY_FINE",
    "GRANULARITY_LABELS",
    "FINE_DECODE",
    "validate_granularity",
    "normalize_nav_dataframe",
    "read_nav_csv",
    "load_window",
    "FETCH_SOURCE_DEFAULT",
    "FETCH_SOURCE_TEXT",
    "WINDOW_EDGE_TOLERANCE_DAYS",
    "local_window_gap",
    "fetch_window",
    "load_window_with_fetch",
    "load_engine",
    "load_ensemble",
    "default_ensemble_paths",
    "ENSEMBLE_SEEDS",
    "window_probs",
    "predict_with_model",
    "infer",
    "redecode",
    "segment_rows",
    "EXPORT_KINDS",
    "result_export_folder",
    "suggest_export_path",
    "segments_dataframe",
    "daily_dataframe",
    "export_result",
    "export_png",
    "ExportCancelled",
    "write_csv_cancellable",
    "RunGuard",
    "RUN_IDLE",
    "RUN_RUNNING",
    "RUN_DONE",
    "RUN_ERROR",
    "RUN_CANCELLED",
    "status_decision",
    "load_gold_for_window",
    "default_model_path",
    "default_stage2_model_path",
    "stage2_mode",
    "stage2_model_path",
    "STAGE2_PARAMS_TEMPLATE",
    "engine_label",
]

ENGINE_STAGE2 = "stage2"
ENGINE_STAGE1 = "stage1"
ENGINE_LABELS = {
    ENGINE_STAGE2: "Stage 2 神經網路（預設）",
    ENGINE_STAGE1: "Stage 1 GBDT",
}
#: Stage 2 參數檔一律存成 ``stage2_<mode>_seed<n>_params.npz``（`run_stage2.py`
#: 的命名規則），``<mode>`` 來自 `[training].zscore_mode`。推論端的預設路徑必須
#: 跟著 config 走：寫死 ``slice`` 會讓 causal 訓練的權重被另一種標準化推論，
#: 是 review #20/#11 指的隱性 train/infer 不一致。
STAGE2_PARAMS_TEMPLATE = "stage2_{mode}_seed{seed}_params.npz"
STAGE2_ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def stage2_mode(cfg: dict | None = None) -> str:
    """目前的切片標準化模式（`slice` / `causal`）；壞值由 `zscore_settings` 檢查。"""
    return _zscore_settings(dataio.load_config() if cfg is None else cfg)[0]


def stage2_model_path(mode: str, seed: int = 0) -> Path:
    """`artifacts/stage2_<mode>_seed<seed>_params.npz`（檔名只有這一份來源）。"""
    return STAGE2_ARTIFACT_DIR / STAGE2_PARAMS_TEMPLATE.format(mode=mode, seed=int(seed))


def default_stage2_model_path(cfg: dict | None = None) -> Path:
    """內建 Stage 2 模型的預設路徑：seed0，模式由 `[training].zscore_mode` 決定。"""
    return stage2_model_path(stage2_mode(cfg), 0)


#: 向後相容用的匯入時快照（舊程式碼/文件會 import 這個 dict）。新程式碼請用
#: `default_model_path(engine)` / `default_stage2_model_path()`，它們每次都重讀 config。
DEFAULT_MODEL_PATHS = {
    ENGINE_STAGE2: default_stage2_model_path(),
    ENGINE_STAGE1: STAGE2_ARTIFACT_DIR / "stage1_model.pkl",
}

#: Stage 2 官方 3 種子；ensemble 推論把三份模型的逐日機率算術平均。
#: 量測（143 窗語料、部署解碼、2026-12-10）：單 seed 平均 test F1 0.639、
#: ensemble 0.648，邊界 MAE 1.71 → 1.57 日、±1 日 0.675 → 0.706。
ENSEMBLE_SEEDS = (0, 1, 2)

#: 切分粒度模式。`balanced` = 部署預設（config.toml 的 `[decode]` 原值）；
#: `fine` = 細分模式，覆寫兩個解碼旋鈕——段結構不併短段（`merge_short_span=0`）
#: 並提高邊界權重到 0.08，讓短趨勢與長趨勢中間的平台都切得出來。
#: 量測（178 窗語料、3 種子 ensemble、2026-12-11）：fine 的 test F1 0.598（balanced 0.612），
#: 但段數比 0.669 → 0.828、短段召回 0.428 → 0.473、短段精確 0.630 → 0.779；
#: 005223（707 交易日）41 → 47 段、001092 34 → 40 段。→ 只在使用者要求更細時開。
GRANULARITY_BALANCED = "balanced"
GRANULARITY_FINE = "fine"
GRANULARITY_LABELS = {GRANULARITY_BALANCED: "平衡", GRANULARITY_FINE: "細分"}
#: `fine` 模式的解碼覆寫值（寫進 summary，GUI/CLI 會顯示）。
FINE_DECODE = {"merge_short_span": 0, "boundary_weight": 0.08}

#: 與 `decode.LABEL_ORDER` / 標注器相同的三色；GUI 的圖例與表格都用這組。
LABEL_ORDER = ("up", "down", "range")
LABEL_TEXT = {"up": "上漲", "down": "下跌", "range": "盤整"}
LABEL_COLORS = {"up": "#b53d4c", "down": "#257445", "range": "#7f8c8d"}

# --------------------------------------------------------------------------- #
# 背景工作的互斥與狀態機（給 GUI 用；本檔不 import tkinter，可直接單元測試）
# --------------------------------------------------------------------------- #
RUN_IDLE = "idle"
RUN_RUNNING = "running"
RUN_DONE = "done"
RUN_ERROR = "error"
RUN_CANCELLED = "cancelled"


class RunGuard:
    """一次只能有一個背景推論在跑。

    互斥**只由真實的 `threading.Lock` 決定**：只有 `try_begin()` 回 `True` 的
    那一方能進入 RUNNING。外部的「忙碌旗標」（GUI 的 `_busy`）只是這個狀態的
    投影，不參與判斷，所以按鈕狀態被誤設也不會放出第二個 worker。

    狀態機：IDLE → RUNNING →（DONE／ERROR／CANCELLED）→ IDLE。
    只有在 RUNNING 才能宣告終態；從其他狀態宣告完成會 raise，避免「被清掉的
    失敗」看起來像成功。
    """

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._state = RUN_IDLE
        self._error: BaseException | None = None

    @property
    def state(self) -> str:
        with self._mutex:
            return self._state

    @property
    def busy(self) -> bool:
        return self.state == RUN_RUNNING

    @property
    def error(self) -> BaseException | None:
        with self._mutex:
            return self._error

    def try_begin(self) -> bool:
        """搶下執行權；已經在跑就回 False（不阻塞、不排隊）。"""
        with self._mutex:
            if self._state == RUN_RUNNING:
                return False
            self._state = RUN_RUNNING
            self._error = None
            return True

    def finish(self, state: str = RUN_DONE, error: BaseException | None = None) -> str:
        """從 RUNNING 宣告終態；非 RUNNING 呼叫是程式錯誤，直接 raise。"""
        if state not in (RUN_DONE, RUN_ERROR, RUN_CANCELLED):
            raise ValueError(f"未知的終態：{state!r}")
        with self._mutex:
            if self._state != RUN_RUNNING:
                raise RuntimeError(
                    f"RunGuard 只能從 {RUN_RUNNING} 進入 {state}，目前是 {self._state}"
                )
            self._state = state
            self._error = error
            return state

    def fail(self, exc: BaseException) -> str:
        return self.finish(RUN_ERROR, exc)

    def cancel(self) -> str:
        return self.finish(RUN_CANCELLED)

    def reset(self) -> str:
        """回到 IDLE；任何狀態都可呼叫（GUI 收尾／例外處理用）。"""
        with self._mutex:
            self._state = RUN_IDLE
            self._error = None
            return self._state


_STATUS_TERMINAL = (RUN_DONE, RUN_ERROR)
_STATUS_TONES = ("ready", "busy", "progress", "done", "error")


def status_decision(current_tone: str, new_tone: str) -> bool:
    """狀態列是否該被新訊息覆蓋（純函式，GUI 與測試共用）。

    * `error` / `done` 是終態：**不會**被之後的 `ready`／`busy`／`progress` 蓋掉，
      使用者才看得到失敗原因。
    * `busy` / `progress` 可互換（進度文字會更新），也可蓋掉 `ready`。
    * 終態永遠可以蓋掉任何狀態（下一次完成的結果或新的錯誤要能顯示）。
    """
    if new_tone not in _STATUS_TONES:
        raise ValueError(f"未知的狀態語氣：{new_tone!r}（可用 {list(_STATUS_TONES)}）")
    if current_tone not in _STATUS_TONES:
        return True
    if new_tone in _STATUS_TERMINAL:
        return True
    if current_tone in _STATUS_TERMINAL:
        return False
    if new_tone in (RUN_RUNNING, "busy", "progress"):
        return True
    return current_tone == "ready" and new_tone == "ready"


MIN_WARN_DAYS = 20
FULL_FEATURE_DAYS = 60

#: `fetch_window()` / `load_window_with_fetch()` 的預設來源；語意同 `trendseg.fetch`。
FETCH_SOURCE_DEFAULT = "auto"
#: 抓取來源 → 畫面上顯示的短名（`eastmoney` 就是東財 js 端點、`akshare` 是備援）。
FETCH_SOURCE_TEXT = {"eastmoney": "js", "akshare": "ak"}
#: 請求端點落在週末／連假時不該被當成「缺資料」，所以兩端各留 7 天容差。
WINDOW_EDGE_TOLERANCE_DAYS = 7

_DATE_ALIASES = ("date", "日期", "trade_date", "datetime")
_NAV_ALIASES = ("nav", "淨值", "value", "close", "unit_nav", "cumulative_nav")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{8}$")


# --------------------------------------------------------------------------- #
# 日期
# --------------------------------------------------------------------------- #
def parse_date(text) -> pd.Timestamp:
    """把 `YYYY-MM-DD` / `YYYYMMDD` 轉成已正規化的 `Timestamp`。

    不看系統時區、不接受其他格式；錯誤訊息會帶原值，GUI 可以直接顯示。
    也接受 `Timestamp` / `date` / `datetime`，讓 GUI 的請求物件可以直接傳進來。
    """
    if isinstance(text, pd.Timestamp):
        if pd.isna(text):
            raise ValueError("日期不可空白（格式：YYYY-MM-DD 或 YYYYMMDD）")
        return text.normalize()
    if isinstance(text, date):
        return pd.Timestamp(text.year, text.month, text.day)

    raw = "" if text is None else str(text).strip()
    if not raw:
        raise ValueError("日期不可空白（格式：YYYY-MM-DD 或 YYYYMMDD）")
    if not _DATE_RE.fullmatch(raw):
        raise ValueError(f"無法解析日期：{raw!r}（格式應為 YYYY-MM-DD 或 YYYYMMDD）")

    if len(raw) == 8 and raw.isdigit():
        y, m, d = int(raw[:4]), int(raw[4:6]), int(raw[6:])
    else:
        y, m, d = int(raw[:4]), int(raw[5:7]), int(raw[8:10])
    try:
        value = date(y, m, d)
    except ValueError as exc:
        raise ValueError(f"日期不存在：{raw!r}（{exc}）") from None
    return pd.Timestamp(value)


def parse_date_range(start_text, end_text) -> tuple[pd.Timestamp, pd.Timestamp]:
    """解析起迄日；起日晚於迄日時丟 `ValueError`。"""
    start = parse_date(start_text)
    end = parse_date(end_text)
    if start > end:
        raise ValueError(
            f"起日晚於迄日：{start:%Y-%m-%d} > {end:%Y-%m-%d}"
        )
    return start, end


# --------------------------------------------------------------------------- #
# 欄位 / 資料表
# --------------------------------------------------------------------------- #
def _normalized_name(value) -> str:
    return str(value).strip().lower()


def _find_column(columns, aliases: tuple[str, ...]):
    """依 aliases 的優先順序找第一個存在的欄名（不分大小寫、去前後空白）。"""
    by_name = {_normalized_name(c): c for c in columns}
    for alias in aliases:
        key = _normalized_name(alias)
        if key in by_name:
            return by_name[key]
    return None


def default_boundary_weight(cfg: dict | None = None) -> float:
    """`cfg["decode"]["boundary_weight"]`；缺鍵或壞值時回 `0.0`（2026-12-14 起部署預設 dir_only；舊版 0.05）。"""
    try:
        value = float(((cfg or {}).get("decode") or {}).get("boundary_weight", 0.0))
    except (TypeError, ValueError, AttributeError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def validate_boundary_weight(value) -> float:
    """邊界權重必須是 0.0–1.0 的有限數；GUI 與測試共用同一條規則。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"boundary_weight 必須是 0.0–1.0 的數字（收到 {value!r}）") from None
    if not math.isfinite(out) or not 0.0 <= out <= 1.0:
        raise ValueError(f"boundary_weight 必須介於 0.0–1.0（收到 {out:g}）")
    return out


def validate_granularity(value) -> str:
    """粒度模式只接受 `balanced` / `fine`（GUI 與測試共用）。"""
    text = str(value or GRANULARITY_BALANCED).strip().lower()
    if text not in GRANULARITY_LABELS:
        raise ValueError(
            f"granularity 必須是 {GRANULARITY_BALANCED!r} 或 {GRANULARITY_FINE!r}（收到 {value!r}）"
        )
    return text


def normalize_nav_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """正規化成專案契約：DatetimeIndex、排序、唯一、`nav` / `log_nav`。

    接受「日期欄 + 淨值欄」或已經以日期為 index 的 DataFrame。欄名不分大小寫、
    去前後空白，並接受中英文別名。淨值 <= 0、日期或淨值非數值的列一律丟棄；
    同一日期重複時保留最後一筆（與 `dataio._read_nav_csv()` 一致）。

    回傳欄位：`nav`、`ret`（百分比）、`log_nav`。
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("資料必須是 pandas DataFrame")

    work = df.copy()
    date_col = _find_column(work.columns, _DATE_ALIASES)
    nav_col = _find_column(work.columns, _NAV_ALIASES)

    if nav_col is None:
        extra = ""
        if _find_column(work.columns, ("daily_return", "報酬率", "return", "ret")):
            extra = "；目前只有日期與報酬率，無法還原淨值"
        raise ValueError(
            "缺少淨值欄位"
            f"{extra}。可用欄名：nav / 淨值 / value / close / unit_nav / cumulative_nav"
            f"（實際欄位：{list(work.columns)}）"
        )

    if date_col is not None:
        dates = pd.to_datetime(work[date_col], errors="coerce")
    elif isinstance(work.index, pd.DatetimeIndex):
        dates = pd.Series(work.index, index=work.index)
    else:
        raise ValueError(
            "缺少日期欄位。可用欄名：date / 日期 / trade_date / datetime"
            f"（實際欄位：{list(work.columns)}）"
        )

    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    dates = dates.dt.normalize()
    nav = pd.to_numeric(work[nav_col], errors="coerce")

    out = pd.DataFrame({"date": dates.to_numpy(), "nav": nav.to_numpy()})
    out = out.dropna(subset=["date", "nav"])
    out = out[out["nav"] > 0]
    if out.empty:
        raise ValueError(
            "沒有可用的淨值資料：日期或淨值無法解析，或所有 nav 都 <= 0"
        )
    out = out.drop_duplicates(subset="date", keep="last").sort_values("date")
    out = out.set_index("date")
    out.index = pd.DatetimeIndex(out.index).normalize()
    out.index.name = "date"
    out["nav"] = out["nav"].astype(float)
    out["ret"] = out["nav"].pct_change() * 100.0
    out["log_nav"] = dataio.log_nav(out)
    return out[["nav", "ret", "log_nav"]]


def _read_csv_any_encoding(path: Path) -> pd.DataFrame:
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise ValueError(f"CSV 編碼無法辨識（試過 UTF-8 / CP950 / Big5）：{path}") from last_exc


def read_nav_csv(path) -> pd.DataFrame:
    """讀 CSV 並轉成推論契約；錯誤訊息會指出是哪一個檔案。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到 CSV：{p}")
    try:
        raw = _read_csv_any_encoding(p)
    except pd.errors.EmptyDataError:
        raise ValueError(f"CSV 是空的：{p}") from None
    except Exception as exc:  # noqa: BLE001 - 統一轉成可顯示的中文錯誤
        raise ValueError(f"讀取 CSV 失敗：{p.name}（{type(exc).__name__}: {exc}）") from exc

    if raw.empty:
        raise ValueError(f"CSV 沒有資料列：{p.name}")
    try:
        return normalize_nav_dataframe(raw)
    except ValueError as exc:
        raise ValueError(f"{p.name}：{exc}") from exc


def load_window(fund: str, start, end, cfg: dict | None = None) -> pd.DataFrame:
    """讀基金窗口淨值，找不到時給出「去哪裡補資料」的明確說明。"""
    code = str(fund or "").strip()
    if not code:
        raise ValueError("請輸入基金代碼（例如 000369）")
    lo, hi = parse_date_range(start, end)
    try:
        raw = dataio.load_window_nav(code, lo, hi, cfg=cfg)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"找不到基金 {code} 在 {lo:%Y-%m-%d}–{hi:%Y-%m-%d} 的淨值資料。\n\n"
            "請確認 data/ 內已有這個窗口（data/labelled、data/retired_raw 或 "
            "data/.cache），或先執行 scripts\\fetch_nav.py 抓取。\n\n"
            f"詳細：{exc}"
        ) from exc

    if raw is None or len(raw) == 0:
        raise FileNotFoundError(
            f"基金 {code} 的窗口 {lo:%Y-%m-%d}–{hi:%Y-%m-%d} 沒有交易日資料。\n\n"
            "請確認窗口落在資料範圍內，或先用 scripts\\fetch_nav.py 補抓。"
        )
    try:
        return normalize_nav_dataframe(raw)
    except ValueError as exc:
        raise ValueError(f"基金 {code} 的淨值格式無法使用：{exc}") from exc


# --------------------------------------------------------------------------- #
# 即時抓取（本機資料不足時才上網）
# --------------------------------------------------------------------------- #
def _iso_day(value) -> str | None:
    return None if value is None else f"{pd.Timestamp(value):%Y-%m-%d}"


def _iso_window(pair) -> tuple[str | None, str | None] | None:
    """`(date, date)` → `("YYYY-MM-DD", "YYYY-MM-DD")`；空值回 None。"""
    if not pair:
        return None
    try:
        first, last = pair
    except (TypeError, ValueError):
        return None
    return (_iso_day(first), _iso_day(last))


def _format_window(pair) -> str:
    """給錯誤訊息用的人類可讀區間；一端是 None 就寫「不限」。"""
    if not pair:
        return "未知"
    first, last = pair
    return f"{_iso_day(first) or '不限'}–{_iso_day(last) or '不限'}"


def _short_message(exc, limit: int = 80) -> str:
    """例外 → 一行短原因（GUI 塞進 meta 列，所以去換行、截長度）。"""
    text = " ".join(str(exc).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _announce(callback) -> None:
    """呼叫進度回呼；回呼壞掉不能讓抓取失敗（GUI 只是拿它更新一行字）。"""
    if callable(callback):
        try:
            callback()
        except Exception:  # noqa: BLE001 - 進度回報是附加資訊
            pass


def local_window_gap(nav_df, start, end) -> tuple[bool, bool]:
    """本機窗口是否缺頭／缺尾，回 `(need_earlier, need_later)`。

    比對的是**實際交易日 index** 與請求區間，兩端各留
    `WINDOW_EDGE_TOLERANCE_DAYS` 天容差：請求起日落在週末或連假時，本機資料
    第一個交易日自然晚幾天，那不算缺資料（否則每次推論都會多做一次抓取）。
    空表視為兩端都缺，呼叫端才知道要上網補。
    """
    lo = pd.Timestamp(start).normalize()
    hi = pd.Timestamp(end).normalize()
    if not isinstance(nav_df, pd.DataFrame) or len(nav_df) == 0:
        return True, True
    index = pd.DatetimeIndex(nav_df.index)
    first = pd.Timestamp(index[0]).normalize()
    last = pd.Timestamp(index[-1]).normalize()
    tolerance = pd.Timedelta(days=WINDOW_EDGE_TOLERANCE_DAYS)
    return (first - lo) > tolerance, (hi - last) > tolerance


def fetch_window(
    fund: str,
    start,
    end,
    cfg: dict | None = None,
    *,
    source: str = FETCH_SOURCE_DEFAULT,
    timeout: float = 20.0,
    refresh: bool = False,
    fetch_range_fn=None,
) -> tuple[pd.DataFrame, dict]:
    """抓請求區間的日資料，寫進快取後重讀成正規化契約。

    基金走 `trendseg.fetch.fetch_range()`（東財累計淨值）；個股／指數走
    `trendseg.navsource.fetch_range_any()`（`stockfetch`，騰訊／Yahoo）。
    兩者都會把全歷史寫進自己的快取（基金 `data/.cache/<code>_cumulative.csv`、
    股票 `data/.cache/stock/<code>_hfq.csv`；都**不碰** `data/non_labelled`，
    標注佇列不會被污染），所以抓完再用 `dataio.load_window_nav()` 讀一次，
    拿到的一定是專案契約（DatetimeIndex + `nav` / `ret` / `log_nav`）。
    `fetch_range_fn` 供測試注入，signature 同 `fetch_range()`。

    Returns
    -------
    (pd.DataFrame, dict)
        `info` 至少含 `fetched` / `source_used` / `from_cache` /
        `requested_window` / `available_window` / `fund_name` / `refresh` /
        `cache_path`；`available_window` 是該檔**全歷史**的頭尾（不是請求區間）。

    Raises
    ------
    FileNotFoundError
        抓回的表是空的（區間與該檔歷史沒有交集）；訊息含請求區間與
        `available_window`，使用者可以直接改日期。
    ValueError
        代碼空白、日期格式錯，或抓回的欄位無法正規化。
    """
    code = str(fund or "").strip()
    if not code:
        raise ValueError("請輸入基金代碼（例如 000369）")
    lo, hi = parse_date_range(start, end)
    exchange = trend_navsource.is_exchange(code)
    word = "標的" if exchange else "基金"
    if fetch_range_fn is not None:
        fetcher = fetch_range_fn
    elif exchange:
        # 個股／指數走交易所資料（stockfetch），基金照舊走東財；見 trendseg.navsource。
        fetcher = trend_navsource.fetch_range_any
    else:
        fetcher = trend_fetch.fetch_range
    raw = fetcher(
        code,
        lo,
        hi,
        source=str(source or FETCH_SOURCE_DEFAULT),
        timeout=float(timeout),
        refresh=bool(refresh),
    )

    attrs = dict(getattr(raw, "attrs", {}) or {})
    source_used = attrs.get(trend_fetch.SOURCE_USED_KEY)
    from_cache = attrs.get(trend_fetch.ATTR_FROM_CACHE)
    info = {
        "fetched": True,
        "source_used": str(source_used) if source_used else None,
        "from_cache": None if from_cache is None else bool(from_cache),
        "requested_window": _iso_window(attrs.get(trend_fetch.ATTR_REQUESTED))
        or (f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}"),
        "available_window": _iso_window(attrs.get(trend_fetch.ATTR_AVAILABLE)),
        "fund_name": attrs.get("fund_name"),
        "refresh": bool(refresh),
        "cache_path": None,
        "warning": None,
        "local_window": None,
        "need_earlier": False,
        "need_later": False,
    }

    if raw is None or len(raw) == 0:
        raise FileNotFoundError(
            f"{word} {code} 在 {lo:%Y-%m-%d}–{hi:%Y-%m-%d} 抓不到日資料。\n\n"
            f"該{word}目前的歷史區間：{_format_window(info['available_window'])}。\n"
            "請確認代碼是否正確，或把日期改到上面的區間內再試一次。"
        )

    try:
        nav_df = normalize_nav_dataframe(raw)
    except ValueError as exc:
        raise ValueError(f"{word} {code} 抓回的淨值格式無法使用：{exc}") from exc

    # 抓取已把全歷史寫進快取；重讀一次，順便讓後續呼叫端看到同一份檔案。
    try:
        reread = dataio.load_window_nav(code, lo, hi, cfg=cfg)
    except FileNotFoundError:
        reread = None
    if reread is not None and len(reread) > 0:
        try:
            normalized = normalize_nav_dataframe(reread)
        except ValueError:
            normalized = None
        # 快取寫入失敗（權限／磁碟滿）時上面這行會拿到舊資料，只有不短於
        # 這次抓到的表才採用；否則用抓回來的表，免得把新資料蓋掉。
        if normalized is not None and len(normalized) >= len(nav_df):
            nav_df = normalized

    cache_path = dataio.cached_nav_path(code)
    info["cache_path"] = str(cache_path) if cache_path is not None else None
    info["local_window"] = _iso_window((nav_df.index[0], nav_df.index[-1]))
    return nav_df, info


def load_window_with_fetch(
    fund: str,
    start,
    end,
    cfg: dict | None = None,
    *,
    allow_fetch: bool = True,
    source: str = FETCH_SOURCE_DEFAULT,
    timeout: float = 20.0,
    refresh: bool = False,
    fetch_range_fn=None,
    on_fetch=None,
) -> tuple[pd.DataFrame, dict]:
    """先讀本機窗口；缺資料且 `allow_fetch=True` 時才上網抓，抓好直接用。

    * 本機有資料且完整 → 不連網（`info["fetched"] is False`）。
    * 本機有資料但缺頭／缺尾 → 以 `refresh=True` 重抓一次再重讀（避免快取仍缺）；
      重抓失敗就**回退本機資料**，`info["warning"]` 記一行原因，推論照跑。
    * 本機完全沒有 → `fetch_window()`；`allow_fetch=False` 或抓取失敗則丟
      `FileNotFoundError`，訊息含使用者下一步（檢查代碼／網路，或關閉即時抓取）。
    * `on_fetch` 只在**真的要發網路請求前**呼叫一次（GUI 用它更新「正在抓取…」）。

    `fetch_range_fn` 供測試注入；`refresh` 只作用在「本機完全沒有」那條路徑，
    缺頭／缺尾一律強制重抓。
    """
    code = str(fund or "").strip()
    if not code:
        raise ValueError("請輸入基金代碼（例如 000369）")
    lo, hi = parse_date_range(start, end)
    info = {
        "fetched": False,
        "source_used": None,
        "from_cache": None,
        "requested_window": (f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}"),
        "available_window": None,
        "fund_name": None,
        "refresh": False,
        "cache_path": None,
        "warning": None,
        "local_window": None,
        "need_earlier": False,
        "need_later": False,
    }

    try:
        nav_df = load_window(code, lo, hi, cfg)
    except FileNotFoundError as exc:
        if not allow_fetch:
            raise FileNotFoundError(
                f"找不到基金 {code} 在 {lo:%Y-%m-%d}–{hi:%Y-%m-%d} 的淨值資料，"
                "而且已關閉即時抓取。\n\n"
                "請確認基金代碼是否正確、data/ 內是否已有這個窗口，"
                "或勾選「本機沒有時即時抓取淨值」再試一次。\n\n"
                f"詳細：{exc}"
            ) from exc
        _announce(on_fetch)
        try:
            return fetch_window(
                code,
                lo,
                hi,
                cfg,
                source=source,
                timeout=timeout,
                refresh=refresh,
                fetch_range_fn=fetch_range_fn,
            )
        except FileNotFoundError:
            raise
        except (trend_fetch.FetchError, OSError) as fetch_exc:
            raise FileNotFoundError(
                f"找不到基金 {code} 在 {lo:%Y-%m-%d}–{hi:%Y-%m-%d} 的本機淨值，"
                "即時抓取也失敗。\n\n"
                "請檢查基金代碼與網路連線；若暫時不想上網，"
                "可以取消勾選「本機沒有時即時抓取淨值」，或改用「載入 CSV」。\n\n"
                f"詳細：{type(fetch_exc).__name__}: {fetch_exc}"
            ) from fetch_exc

    info["local_window"] = _iso_window((nav_df.index[0], nav_df.index[-1]))
    need_earlier, need_later = local_window_gap(nav_df, lo, hi)
    info["need_earlier"], info["need_later"] = need_earlier, need_later
    if not allow_fetch or not (need_earlier or need_later):
        return nav_df, info

    _announce(on_fetch)
    try:
        fetched, fetch_info = fetch_window(
            code,
            lo,
            hi,
            cfg,
            source=source,
            timeout=timeout,
            refresh=True,
            fetch_range_fn=fetch_range_fn,
        )
    except FileNotFoundError as fetch_exc:
        info["warning"] = f"本機資料不足，即時抓取失敗：{_short_message(fetch_exc)}"
        return nav_df, info
    except (trend_fetch.FetchError, OSError) as fetch_exc:
        info["warning"] = f"本機資料不足，即時抓取失敗：{_short_message(fetch_exc)}"
        return nav_df, info

    if len(fetched) < len(nav_df):
        info["warning"] = "本機資料不足，即時抓取後仍沒有更完整的資料"
        return nav_df, info
    fetch_info["need_earlier"], fetch_info["need_later"] = need_earlier, need_later
    return fetched, fetch_info


def load_gold_for_window(
    fund: str, start, end, cfg: dict | None = None
) -> tuple[pd.DataFrame | None, str | None]:
    """找該窗口的金標；回 `(dataframe, None)` 或 `(None, 原因)`。

    金標只影響「方向一致率」這個附加資訊，不該讓推論失敗，所以壞檔只回原因。
    """
    try:
        code = str(fund).strip()
        lo, hi = parse_date_range(start, end)
        path = dataio.label_path_for(code, lo, hi, cfg=cfg)
        if not path.is_file():
            return None, None
        return load_labels(path), None
    except Exception as exc:  # noqa: BLE001 - 金標是附加資訊
        return None, f"金標讀取失敗：{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def default_model_path(engine: str, cfg: dict | None = None) -> Path:
    """內建模型的路徑；Stage 2 依 `[training].zscore_mode` 解析，不是固定 slice。"""
    if engine == ENGINE_STAGE2:
        return default_stage2_model_path(cfg)
    if engine == ENGINE_STAGE1:
        return DEFAULT_MODEL_PATHS[ENGINE_STAGE1]
    raise ValueError(f"未知的模型種類：{engine!r}")


def engine_label(engine: str) -> str:
    return ENGINE_LABELS.get(engine, engine)


def _resolve_path(path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def default_ensemble_paths(seeds=ENSEMBLE_SEEDS, mode=None) -> list:
    """官方 Stage 2 各種子的參數檔路徑（ensemble 用）。

    ``mode`` 為 ``None`` 時讀 `[training].zscore_mode`；顯式給
    ``mode="causal"`` 就是硬覆寫（測試與 CLI 的 ``--mode`` 靠這個）。
    """
    resolved = stage2_mode() if mode is None else mode
    return [stage2_model_path(resolved, s) for s in seeds]


def load_ensemble(seeds=ENSEMBLE_SEEDS, mode=None) -> list:
    """載入多個 Stage 2 模型；回傳 ``load_params`` 結果的 list。"""
    loaded = []
    for p in default_ensemble_paths(seeds, mode=mode):
        if not p.is_file():
            raise FileNotFoundError(
                f"找不到模型檔：{p}\n\n請先跑 scripts\\run_stage2.py 產生各種子參數檔。"
            )
        try:
            loaded.append(trend_model.load_params(p))
        except Exception as exc:  # noqa: BLE001 - 讓 GUI 拿到一句能顯示的話
            raise ValueError(f"無法載入 Stage 2 參數檔：{p.name}（{type(exc).__name__}: {exc}）") from exc
    return loaded


def load_engine(engine: str, path=None):
    """載入模型；路徑不存在時丟 `FileNotFoundError`，格式壞掉時丟 `ValueError`。"""
    if engine not in DEFAULT_MODEL_PATHS:
        raise ValueError(f"未知的模型種類：{engine!r}（可用：stage2 / stage1）")
    p = _resolve_path(path or default_model_path(engine))
    if not p.is_file():
        hint = (
            "請先跑 scripts\\run_stage2.py 產生參數檔"
            if engine == ENGINE_STAGE2
            else "請先跑 scripts\\run_stage1.py 產生模型檔"
        )
        raise FileNotFoundError(f"找不到模型檔：{p}\n\n{hint}，或按「瀏覽」改用其他檔案。")

    try:
        if engine == ENGINE_STAGE2:
            return trend_model.load_params(p)
        return trend_stage1.load_model(p)
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001 - 讓 GUI 拿到一句能顯示的話
        kind = "Stage 2 參數檔" if engine == ENGINE_STAGE2 else "Stage 1 模型檔"
        raise ValueError(f"無法載入{kind}：{p.name}（{type(exc).__name__}: {exc}）") from exc


def window_probs(engine: str, models, nav_df: pd.DataFrame, cfg: dict):
    """統一的逐日機率入口；形狀一律驗成 `(T,3)` 與 `(T-1,)`。"""
    if engine == ENGINE_STAGE2:
        if isinstance(models, (list, tuple)):
            # ensemble：各自算完再逐日平均（方向 softmax、邊界 sigmoid 都在機率空間）
            parts = [_stage2_window_probs(m, nav_df, cfg) for m in models]
            dir_probs = np.mean([np.asarray(p[0], dtype=np.float64) for p in parts], axis=0)
            bnd_probs = np.mean([np.asarray(p[1], dtype=np.float64) for p in parts], axis=0)
        else:
            dir_probs, bnd_probs = _stage2_window_probs(models, nav_df, cfg)
    elif engine == ENGINE_STAGE1:
        dir_probs, bnd_probs = _stage1_window_probs(models, nav_df, cfg)
    else:
        raise ValueError(f"未知的模型種類：{engine!r}")

    d = np.asarray(dir_probs, dtype=np.float64)
    b = np.asarray(bnd_probs, dtype=np.float64).reshape(-1)
    total = len(nav_df)
    if d.shape != (total, 3):
        raise ValueError(
            f"模型方向機率形狀應為 ({total}, 3)，實際 {d.shape}"
            "（請確認模型種類與特徵維度相符）"
        )
    expected_b = max(total - 1, 0)
    if b.shape != (expected_b,):
        raise ValueError(f"模型邊界機率長度應為 {expected_b}，實際 {b.shape[0]}")
    return d, b


# --------------------------------------------------------------------------- #
# 推論 / 解碼
# --------------------------------------------------------------------------- #
def _effective_weight(boundary_weight: float, granularity: str) -> float:
    """細分模式至少用 `FINE_DECODE["boundary_weight"]`（使用者調更高時照使用者）。"""
    if granularity == GRANULARITY_FINE:
        return max(float(boundary_weight), float(FINE_DECODE["boundary_weight"]))
    return float(boundary_weight)


def _inference_cfg(
    base_cfg: dict, boundary_weight: float, granularity: str = GRANULARITY_BALANCED
) -> dict:
    """解碼用 cfg：套上這次推論的 `boundary_weight`，`fine` 再覆寫粒度旋鈕。"""
    out = copy.deepcopy(base_cfg)
    out.setdefault("decode", {})["boundary_weight"] = float(boundary_weight)
    if granularity == GRANULARITY_FINE:
        out["decode"]["merge_short_span"] = int(FINE_DECODE["merge_short_span"])
    return out


def _direction_rate(index, segments, gold_df, cfg) -> tuple[float | None, str | None]:
    if gold_df is None:
        return None, None
    try:
        result = evaluate_window(index, segments, gold_df, cfg)
        value = float((result.get("direction") or {}).get("rate"))
        if not math.isfinite(value):
            return None, None
        return value, None
    except Exception as exc:  # noqa: BLE001 - 金標壞檔不擋推論
        return None, f"方向一致率無法計算：{type(exc).__name__}: {exc}"


def _length_warning(n_days: int) -> str | None:
    if n_days < MIN_WARN_DAYS:
        return (
            f"序列只有 {n_days} 個交易日（少於 {MIN_WARN_DAYS} 日），"
            "結果僅供參考。"
        )
    if n_days < FULL_FEATURE_DAYS:
        return (
            f"序列有 {n_days} 個交易日，未滿 {FULL_FEATURE_DAYS} 日；"
            "部分特徵視窗不完整，仍可推論。"
        )
    return None


def _make_summary(
    *,
    segments,
    index,
    engine: str,
    model_name: str,
    boundary_weight: float,
    direction_rate: float | None,
    gold_note: str | None,
    granularity: str = GRANULARITY_BALANCED,
    merge_short_span: int | None = None,
) -> dict:
    counts = Counter(label for _start, _end, label in segments)
    n_days = len(index)
    return {
        "n_segments": len(segments),
        "label_counts": {key: int(counts.get(key, 0)) for key in LABEL_ORDER},
        "n_days": n_days,
        "start": index[0] if n_days else None,
        "end": index[-1] if n_days else None,
        "engine": engine,
        "engine_text": engine_label(engine),
        "model_name": model_name,
        "boundary_weight": float(boundary_weight),
        "granularity": granularity,
        "granularity_text": GRANULARITY_LABELS.get(granularity, granularity),
        "merge_short_span": (
            int(FINE_DECODE["merge_short_span"])
            if granularity == GRANULARITY_FINE
            else (None if merge_short_span is None else int(merge_short_span))
        ),
        "direction_rate": direction_rate,
        "gold_note": gold_note,
        "warning": _length_warning(n_days),
    }


def _finish_result(
    *,
    nav_df: pd.DataFrame,
    segments,
    dir_probs,
    bnd_probs,
    index,
    cfg: dict,
    engine: str,
    model_name: str,
    boundary_weight: float,
    gold_df: pd.DataFrame | None,
    gold_note: str | None,
    granularity: str = GRANULARITY_BALANCED,
    merge_short_span: int | None = None,
) -> dict:
    rate, rate_note = _direction_rate(index, segments, gold_df, cfg)
    summary = _make_summary(
        segments=segments,
        index=index,
        engine=engine,
        model_name=model_name,
        boundary_weight=boundary_weight,
        direction_rate=rate,
        gold_note=rate_note or gold_note,
        granularity=granularity,
        merge_short_span=merge_short_span,
    )
    return {
        "nav_df": nav_df,
        "index": index,
        "dir_probs": np.asarray(dir_probs, dtype=np.float64),
        "bnd_probs": np.asarray(bnd_probs, dtype=np.float64).reshape(-1),
        "segments": list(segments),
        "cfg": copy.deepcopy(cfg),
        "engine": engine,
        "model_name": model_name,
        "boundary_weight": float(boundary_weight),
        "granularity": granularity,
        "gold_df": gold_df,
        "summary": summary,
    }


def _fuse_with_fitseg(
    frame: pd.DataFrame, segments: list[tuple], cfg: dict, engine: str
) -> list[tuple]:
    """`[fitseg] enabled=true` 時用擬合切點擴充 CNN 切點並重新標籤（Stage 2 專用）。

    預設關閉：不讀 config 的呼叫端與既有 GUI 批次流程結果完全不變。
    Stage 1 不支援（沒有邊界頭，融合只會用單一機率序列，無意義）。
    """
    if engine != ENGINE_STAGE2:
        return segments
    if not dataio.cfg_get(cfg, "fitseg", "enabled", default=False):
        return segments
    fit_cfg = {
        key: value
        for key in ("min_len", "penalty", "min_move", "fuse_min_gap")
        if (value := dataio.cfg_get(cfg, "fitseg", key)) is not None
    }
    if "log_nav" in frame.columns:
        values = frame["log_nav"].to_numpy(dtype=float)
    else:
        values = np.log(frame["nav"].to_numpy(dtype=float))
    return trend_fitseg.decode_fused(values, frame.index, segments, fit_cfg)


def predict_with_model(
    nav_df: pd.DataFrame,
    engine: str,
    models,
    cfg: dict,
    *,
    boundary_weight=None,
    gold_df: pd.DataFrame | None = None,
    model_name: str | None = None,
    gold_note: str | None = None,
    granularity: str = GRANULARITY_BALANCED,
) -> dict:
    """用已載入的模型跑完整推論＋解碼；測試可直接注入假模型。"""
    if engine not in DEFAULT_MODEL_PATHS:
        raise ValueError(f"未知的模型種類：{engine!r}")
    frame = normalize_nav_dataframe(nav_df)
    if frame.empty:
        raise ValueError("沒有可推論的交易日")

    granularity = validate_granularity(granularity)
    weight = validate_boundary_weight(
        default_boundary_weight(cfg) if boundary_weight is None else boundary_weight
    )
    weight = _effective_weight(weight, granularity)
    dir_probs, bnd_probs = window_probs(engine, models, frame, cfg)
    decode_cfg = _inference_cfg(cfg, weight, granularity)
    segments = decode_segments(
        dir_probs, frame.index, decode_cfg, boundary_probs=bnd_probs
    )
    segments = _fuse_with_fitseg(frame, segments, cfg, engine)
    return _finish_result(
        nav_df=frame,
        segments=segments,
        dir_probs=dir_probs,
        bnd_probs=bnd_probs,
        index=frame.index,
        cfg=cfg,
        engine=engine,
        model_name=model_name or engine_label(engine),
        boundary_weight=weight,
        gold_df=gold_df,
        gold_note=gold_note,
        granularity=granularity,
        merge_short_span=(decode_cfg.get("decode") or {}).get("merge_short_span"),
    )


def infer(
    nav_df: pd.DataFrame,
    engine: str,
    model_path,
    cfg: dict,
    *,
    boundary_weight=None,
    gold_df: pd.DataFrame | None = None,
    gold_note: str | None = None,
    ensemble: bool = False,
    granularity: str = GRANULARITY_BALANCED,
) -> dict:
    """載入模型後推論；GUI 背景執行緒用的就是這一個入口。

    ``ensemble=True`` 時忽略 ``model_path``，改載入官方 3 個種子並平均機率
    （Stage 2 專用；Stage 1 沒有多種子）。``granularity="fine"`` 會把解碼切成
    細分模式（不併短段、邊界權重至少 0.08），段數更多、短趨勢更敏感。
    ``cfg [fitseg] enabled=true`` 時與擬合切點融合（研究旋鈕，預設關）。
    """
    if ensemble:
        if engine != ENGINE_STAGE2:
            raise ValueError("ensemble 目前只支援 Stage 2（Stage 1 GBDT 只有單一模型）")
        models = load_ensemble(mode=stage2_mode(cfg))
        name = "ensemble(seed0+seed1+seed2)"
        p = None
    else:
        models = load_engine(engine, model_path)
        p = _resolve_path(model_path or default_model_path(engine))
        name = p.name
    return predict_with_model(
        nav_df,
        engine,
        models,
        cfg,
        boundary_weight=boundary_weight,
        gold_df=gold_df,
        model_name=name,
        gold_note=gold_note,
        granularity=granularity,
    )


def redecode(
    result: dict,
    boundary_weight,
    cfg: dict | None = None,
    granularity: str = GRANULARITY_BALANCED,
) -> dict:
    """同一份已算好的機率重新解碼（不重讀資料、不重跑模型）。"""
    granularity = validate_granularity(granularity)
    weight = _effective_weight(validate_boundary_weight(boundary_weight), granularity)
    base_cfg = cfg if cfg is not None else result.get("cfg") or dataio.load_config()
    decode_cfg = _inference_cfg(base_cfg, weight, granularity)
    segments = decode_segments(
        result["dir_probs"],
        result["index"],
        decode_cfg,
        boundary_probs=result["bnd_probs"],
    )
    return _finish_result(
        nav_df=result["nav_df"],
        segments=segments,
        dir_probs=result["dir_probs"],
        bnd_probs=result["bnd_probs"],
        index=result["index"],
        cfg=base_cfg,
        engine=result["engine"],
        model_name=result["model_name"],
        boundary_weight=weight,
        gold_df=result.get("gold_df"),
        gold_note=(result.get("summary") or {}).get("gold_note"),
        granularity=granularity,
        merge_short_span=(decode_cfg.get("decode") or {}).get("merge_short_span"),
    )


# --------------------------------------------------------------------------- #
# 顯示用
# --------------------------------------------------------------------------- #
def segment_rows(segments, index) -> list[dict]:
    """段清單 → Treeview 列的資料（中文標籤、交易日數）。"""
    idx = pd.DatetimeIndex(index)
    pos = {pd.Timestamp(ts): i for i, ts in enumerate(idx)}
    rows: list[dict] = []
    for number, (start, end, label) in enumerate(segments, start=1):
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        a = pos.get(start_ts, int(idx.searchsorted(start_ts, side="left")))
        b = pos.get(end_ts, int(idx.searchsorted(end_ts, side="right")) - 1)
        days = max(b - a + 1, 0)
        rows.append(
            {
                "no": number,
                "start": f"{start_ts:%Y-%m-%d}",
                "end": f"{end_ts:%Y-%m-%d}",
                "label_key": label,
                "label": LABEL_TEXT.get(label, label),
                "days": days,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# 匯出（CSV / JSON / PNG）
# --------------------------------------------------------------------------- #
#: `export_result()` 接受的輸出種類；PNG 需由呼叫端傳 figure，見 `export_png()`。
EXPORT_KINDS = ("segments", "daily", "json", "png")
_EXPORT_EXT = {"segments": ".csv", "daily": ".csv", "json": ".json", "png": ".png"}
_WINDOW_RE = re.compile(r"^(?P<fund>[^_]+)_\d{8}_\d{8}$")


def _require_key(result, key: str):
    """取 result 的欄位；缺欄位時丟 `ValueError`（不是 KeyError），且不寫入 result。"""
    if not isinstance(result, dict):
        raise ValueError(f"推論結果必須是 dict（收到 {type(result).__name__}）")
    value = result.get(key)
    if value is None:
        raise ValueError(f"推論結果缺少 {key!r}，無法匯出")
    return value


def _result_index(result) -> pd.DatetimeIndex:
    index = _require_key(result, "index")
    idx = pd.DatetimeIndex(index)
    if len(idx) == 0:
        raise ValueError("推論結果的 index 是空的，無法匯出")
    return idx


def _result_array(result, key: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(_require_key(result, key), dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"推論結果的 {key!r} 形狀應為 {shape}，實際 {arr.shape}")
    return arr


def _fund_from_result(result, index) -> str:
    """基金代碼：summary.fund → result.fund → result.window → nav_df.attrs。"""
    summary = result.get("summary") or {}
    for value in (summary.get("fund"), result.get("fund")):
        code = str(value).strip() if value is not None else ""
        if code:
            return code

    window = str(result.get("window") or "").strip()
    match = _WINDOW_RE.match(window)
    if match:
        return match.group("fund")

    nav_df = result.get("nav_df")
    attrs = getattr(nav_df, "attrs", None) or {}
    code = str(attrs.get("fund") or attrs.get("code") or "").strip()
    if code:
        return code

    raise ValueError(
        "推論結果缺少基金代碼，無法產生匯出檔名"
        "（請在 summary['fund'] / result['fund'] / result['window'] 提供）"
    )


def _window_bounds(result, index) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """`(基金代碼, 起日, 迄日)`；summary 沒給日期時用 index 的首尾交易日。"""
    summary = result.get("summary") or {}
    fund = _fund_from_result(result, index)
    start = summary.get("start")
    end = summary.get("end")
    start_ts = (
        pd.Timestamp(index[0]).normalize()
        if start is None
        else parse_date(start)
    )
    end_ts = (
        pd.Timestamp(index[-1]).normalize()
        if end is None
        else parse_date(end)
    )
    return fund, start_ts, end_ts


def _segment_positions(segments, index) -> list[tuple[int, int, str]]:
    """段清單 → `(起始位置, 結束位置, label)`；位置以 index 為準（含頭含尾）。"""
    pos = {pd.Timestamp(ts): i for i, ts in enumerate(index)}
    out: list[tuple[int, int, str]] = []
    last = len(index) - 1
    for start, end, label in segments:
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        a = pos.get(start_ts)
        if a is None:
            a = int(index.searchsorted(start_ts, side="left"))
        b = pos.get(end_ts)
        if b is None:
            b = int(index.searchsorted(end_ts, side="right")) - 1
        out.append((min(max(a, 0), last), min(max(b, 0), last), str(label)))
    return out


def _jsonable(value):
    """把 Timestamp / numpy 純量 / NaN 轉成 `json.dumps()` 吃得下的形狀。"""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        out = float(value)
        return None if not math.isfinite(out) else out
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (int,)):
        return int(value)
    return str(value)


def _optional_float(value) -> float | None:
    out = float(value)
    return None if not math.isfinite(out) else out


def result_export_folder(result, base_dir=None) -> Path:
    """每次推論的自動匯出資料夾：``<base>/<fund>_<startYYYY-MM-DD>_<endYYYY-MM-DD>/``。

    基金或股票代碼取自結果（summary.fund → result.fund → window／attrs），
    起迄日取自 summary，缺日期時用 index 首尾交易日。預設 base 是專案根的
    ``outputs/``；只計算路徑，真正寫檔時才建立資料夾。代碼中的 Windows
    檔名非法字元會換成 ``_``，避免造出無法開啟的資料夾。
    """
    index = _result_index(result)
    fund, start, end = _window_bounds(result, index)
    code = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(fund)).strip(" .") or "window"
    base = PROJECT_ROOT / "outputs" if base_dir is None else _resolve_path(base_dir)
    return base / f"{code}_{start:%Y-%m-%d}_{end:%Y-%m-%d}"


def suggest_export_path(result, kind: str, out_dir=None) -> Path:
    """建議匯出檔名：`<fund>_<startYYYYMMDD>_<endYYYYMMDD>_predict.<ext>`。

    預設目錄是 ``outputs/``（不存在就建立）；同名檔已存在時依序加 ``_1``、
    ``_2``…，因此**不會覆寫**既有檔案。`kind` 只接受 `EXPORT_KINDS`。
    """
    if kind not in EXPORT_KINDS:
        raise ValueError(f"未知的匯出種類：{kind!r}（可用 {list(EXPORT_KINDS)}）")
    index = _result_index(result)
    fund, start, end = _window_bounds(result, index)
    base_dir = PROJECT_ROOT / "outputs" if out_dir is None else _resolve_path(out_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{fund}_{start:%Y%m%d}_{end:%Y%m%d}_predict"
    ext = _EXPORT_EXT[kind]
    path = base_dir / f"{stem}{ext}"
    counter = 0
    while path.exists():
        counter += 1
        path = base_dir / f"{stem}_{counter}{ext}"
    return path


def segments_dataframe(result) -> pd.DataFrame:
    """一點一段的表格；欄位固定為 `segment_id, fund, start_date, end_date,
    label, span_days, direction_share, mean_boundary_prob`。

    定義（測試固定住這幾條）：

    * `span_days`：段內 index 位置數，含頭含尾（交易日數，不是日曆天）。
    * `direction_share`：段內逐日 `argmax(dir_probs)` 等於該段 label 的比例，
      不是「段內平均機率」。
    * `mean_boundary_prob`：段結束邊（end 與下一交易日之間）的 `bnd_probs`；
      最後一段（end 就是 index 最後一天）沒有下一交易日，填 ``NaN``。
    """
    index = _result_index(result)
    segments = _require_key(result, "segments")
    dir_probs = _result_array(result, "dir_probs", (len(index), 3))
    bnd_probs = _result_array(result, "bnd_probs", (max(len(index) - 1, 0),))
    fund, _start, _end = _window_bounds(result, index)

    daily_labels = np.argmax(dir_probs, axis=1) if len(index) else np.zeros(0, dtype=int)
    last = len(index) - 1
    rows: list[dict] = []
    for number, (a, b, label) in enumerate(
        _segment_positions(list(segments), index), start=1
    ):
        span = max(b - a + 1, 0)
        share = float("nan")
        if label in LABEL_ORDER and span > 0:
            share = float((daily_labels[a : b + 1] == LABEL_ORDER.index(label)).mean())
        mean_bnd = float("nan") if b >= last else float(bnd_probs[b])
        rows.append(
            {
                "segment_id": number,
                "fund": fund,
                "start_date": f"{pd.Timestamp(index[a]):%Y-%m-%d}",
                "end_date": f"{pd.Timestamp(index[b]):%Y-%m-%d}",
                "label": label,
                "span_days": span,
                "direction_share": share,
                "mean_boundary_prob": mean_bnd,
            }
        )

    columns = [
        "segment_id",
        "fund",
        "start_date",
        "end_date",
        "label",
        "span_days",
        "direction_share",
        "mean_boundary_prob",
    ]
    return pd.DataFrame(rows, columns=columns)


def daily_dataframe(result, include_probs: bool = True) -> pd.DataFrame:
    """一日一列的表格：`date, nav, log_nav, label, p_up, p_down, p_range, p_boundary`。

    `label` 由 `segments` 展開；沒被任何段覆蓋的日子留 ``None``。
    `p_boundary` 是「當日與下一交易日的邊界機率」，最後一日沒有下一交易日 → ``NaN``
    （與 `bnd_probs` 的索引 b = 「b 與 b+1 之間」一致）。
    ``include_probs=False`` 時只留 `date, nav, log_nav, label`。
    """
    index = _result_index(result)
    nav_df = _require_key(result, "nav_df")
    if not isinstance(nav_df, pd.DataFrame):
        raise ValueError(f"推論結果的 nav_df 必須是 DataFrame（收到 {type(nav_df).__name__}）")
    for column in ("nav", "log_nav"):
        if column not in nav_df.columns:
            raise ValueError(f"推論結果的 nav_df 缺少 {column!r} 欄")

    dir_probs = _result_array(result, "dir_probs", (len(index), 3))
    bnd_probs = _result_array(result, "bnd_probs", (max(len(index) - 1, 0),))
    segments = _require_key(result, "segments")

    aligned = nav_df.reindex(index)
    last = len(index) - 1
    labels: list[str | None] = [None] * len(index)
    for a, b, label in _segment_positions(list(segments), index):
        for position in range(a, b + 1):
            labels[position] = label

    data = {
        "date": [f"{pd.Timestamp(ts):%Y-%m-%d}" for ts in index],
        "nav": aligned["nav"].to_numpy(dtype=float, copy=True),
        "log_nav": aligned["log_nav"].to_numpy(dtype=float, copy=True),
        "label": labels,
    }
    if include_probs:
        boundary = np.full(len(index), np.nan, dtype=float)
        if last > 0:
            boundary[:last] = bnd_probs
        data["p_up"] = dir_probs[:, 0].copy()
        data["p_down"] = dir_probs[:, 1].copy()
        data["p_range"] = dir_probs[:, 2].copy()
        data["p_boundary"] = boundary
    return pd.DataFrame(data)


class ExportCancelled(Exception):
    """匯出被使用者取消；已寫出的部分檔案會留在 `partial` 裡誠實回報。"""


def _check_cancel(cancel) -> None:
    """`cancel` 是 `threading.Event`（或任何有 `is_set()` 的物件）；None＝不可取消。"""
    if cancel is not None and cancel.is_set():
        raise ExportCancelled("使用者取消匯出")


def write_csv_cancellable(df: pd.DataFrame, path, cancel=None, chunk_rows: int = 1) -> Path:
    """寫 CSV，但每列之間檢查取消事件。

    取消是**逐列**檢查（預設 `chunk_rows=1`），所以大檔（逐日資料數千列）按取消
    會在一列以內停下來；`cancel=None` 時走原本 `DataFrame.to_csv()` 的同一條路徑。
    被取消時留下已寫出的部分檔案、丟 `ExportCancelled`，由呼叫端決定怎麼回報。
    """
    target = _resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if cancel is None:
        df.to_csv(target, index=False, encoding="utf-8-sig")
        return target

    _check_cancel(cancel)
    step = max(1, int(chunk_rows))
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        if df.empty:
            df.to_csv(handle, index=False)
            return target
        for start in range(0, len(df), step):
            _check_cancel(cancel)
            df.iloc[start : start + step].to_csv(
                handle, index=False, header=(start == 0)
            )
            handle.flush()
    return target


def export_result(
    result,
    out_dir=None,
    kinds=("segments", "daily", "json"),
    include_daily_probs: bool = True,
    daily_path=None,
    cancel=None,
) -> dict:
    """把推論結果寫成檔案，回 ``{"written": [Path, ...], "skipped": [...]}``。

    * `kinds`：`"segments"`（CSV）、`"daily"`（CSV）、`"json"`、`"png"`；PNG 需要
      figure，`export_result()` 不寫圖，會列進 ``skipped``（請改用 `export_png()`）。
    * `daily_path`：指定逐日 CSV 的目的路徑（給 CLI 的 `--out-daily` 用）；
      相對路徑以專案根目錄為基準。
    * 檔名一律經 `suggest_export_path()`，既有檔案不會被覆蓋。
    * `cancel`：`threading.Event`；CSV 逐列檢查，被取消時**不再丟例外**，而是回
      ``"cancelled": True``、``"cancelled_at": kind`` 與 ``"partial": [...]``（已經
      寫了一部分的檔案，內容不完整）。呼叫端要照這個結果誠實回報。
    """
    if isinstance(kinds, str):
        kinds = (kinds,)
    kinds = tuple(kinds)
    unknown = [kind for kind in kinds if kind not in EXPORT_KINDS]
    if unknown:
        raise ValueError(
            f"未知的匯出種類：{unknown!r}（可用 {list(EXPORT_KINDS)}）"
        )
    index = _result_index(result)

    written: list[Path] = []
    skipped: list[str] = []
    partial: list[Path] = []
    cancelled_at: str | None = None
    for kind in kinds:
        try:
            _check_cancel(cancel)
        except ExportCancelled:
            cancelled_at = kind
            break
        if kind == "segments":
            path = suggest_export_path(result, "segments", out_dir)
            try:
                write_csv_cancellable(segments_dataframe(result), path, cancel)
            except ExportCancelled:
                partial.append(path)
                cancelled_at = kind
                break
            written.append(path)
        elif kind == "daily":
            if daily_path is None:
                path = suggest_export_path(result, "daily", out_dir)
            else:
                path = _resolve_path(daily_path)
                path.parent.mkdir(parents=True, exist_ok=True)
            frame = daily_dataframe(result, include_probs=include_daily_probs)
            try:
                write_csv_cancellable(frame, path, cancel)
            except ExportCancelled:
                partial.append(path)
                cancelled_at = kind
                break
            written.append(path)
        elif kind == "json":
            path = suggest_export_path(result, "json", out_dir)
            doc = _export_document(result, index)
            path.write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            try:
                _check_cancel(cancel)
            except ExportCancelled:
                partial.append(path)
                cancelled_at = kind
                break
            written.append(path)
        else:  # png
            skipped.append(
                "png：export_result() 不寫圖，請把 matplotlib figure 交給 export_png()"
            )
    return {
        "written": written,
        "skipped": skipped,
        "partial": partial,
        "cancelled": cancelled_at is not None,
        "cancelled_at": cancelled_at,
    }


def _export_document(result, index: pd.DatetimeIndex) -> dict:
    """JSON 文件的內容（summary 內的 Timestamp 會轉成 ISO 字串）。"""
    fund, start, end = _window_bounds(result, index)
    cfg = result.get("cfg")
    scale = (cfg.get("scale") if isinstance(cfg, dict) else None) or {}
    table = segments_dataframe(result)
    segments = [
        {
            "segment_id": int(row["segment_id"]),
            "start_date": str(row["start_date"]),
            "end_date": str(row["end_date"]),
            "label": str(row["label"]),
            "span_days": int(row["span_days"]),
            "direction_share": _optional_float(row["direction_share"]),
            "mean_boundary_prob": _optional_float(row["mean_boundary_prob"]),
        }
        for row in table.to_dict("records")
    ]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "engine": result.get("engine"),
            "model_name": result.get("model_name"),
            "boundary_weight": _jsonable(result.get("boundary_weight")),
            "scale": _jsonable(scale),
        },
        "window": {
            "fund": fund,
            "start": f"{start:%Y-%m-%d}",
            "end": f"{end:%Y-%m-%d}",
            "n_days": int(len(index)),
        },
        "summary": _jsonable(result.get("summary") or {}),
        "segments": segments,
    }


def export_png(figure, path, cancel=None) -> bool:
    """把 matplotlib figure 存成 PNG（dpi=150）；沒有 figure 時回 ``False``。

    檔案政策沿著既有 CSV 的習慣：父目錄不存在就建立，回傳是否真的寫了檔。
    `cancel` 在繪圖前後各檢查一次——`savefig()` 本身不可中斷，但取消後不會把
    這次的圖算成成功（丟 `ExportCancelled`）。
    """
    if figure is None or not hasattr(figure, "savefig"):
        return False
    _check_cancel(cancel)
    target = _resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=150)
    _check_cancel(cancel)
    return True
