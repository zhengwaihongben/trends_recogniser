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
from trendseg import model as trend_model  # noqa: E402
from trendseg import stage1 as trend_stage1  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import evaluate_window  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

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
    "normalize_nav_dataframe",
    "read_nav_csv",
    "load_window",
    "load_engine",
    "window_probs",
    "predict_with_model",
    "infer",
    "redecode",
    "segment_rows",
    "EXPORT_KINDS",
    "suggest_export_path",
    "segments_dataframe",
    "daily_dataframe",
    "export_result",
    "export_png",
    "load_gold_for_window",
    "default_model_path",
    "engine_label",
]

ENGINE_STAGE2 = "stage2"
ENGINE_STAGE1 = "stage1"
ENGINE_LABELS = {
    ENGINE_STAGE2: "Stage 2 神經網路（預設）",
    ENGINE_STAGE1: "Stage 1 GBDT",
}
DEFAULT_MODEL_PATHS = {
    ENGINE_STAGE2: PROJECT_ROOT / "artifacts" / "stage2_slice_seed0_params.npz",
    ENGINE_STAGE1: PROJECT_ROOT / "artifacts" / "stage1_model.pkl",
}

#: 與 `decode.LABEL_ORDER` / 標注器相同的三色；GUI 的圖例與表格都用這組。
LABEL_ORDER = ("up", "down", "range")
LABEL_TEXT = {"up": "上漲", "down": "下跌", "range": "盤整"}
LABEL_COLORS = {"up": "#b53d4c", "down": "#257445", "range": "#7f8c8d"}

MIN_WARN_DAYS = 20
FULL_FEATURE_DAYS = 60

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
    """`cfg["decode"]["boundary_weight"]`；缺鍵或壞值時回 config 目前的預設 0.15。"""
    try:
        value = float(((cfg or {}).get("decode") or {}).get("boundary_weight", 0.15))
    except (TypeError, ValueError, AttributeError):
        return 0.15
    return value if math.isfinite(value) else 0.15


def validate_boundary_weight(value) -> float:
    """邊界權重必須是 0.0–1.0 的有限數；GUI 與測試共用同一條規則。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"boundary_weight 必須是 0.0–1.0 的數字（收到 {value!r}）") from None
    if not math.isfinite(out) or not 0.0 <= out <= 1.0:
        raise ValueError(f"boundary_weight 必須介於 0.0–1.0（收到 {out:g}）")
    return out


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
def default_model_path(engine: str) -> Path:
    if engine not in DEFAULT_MODEL_PATHS:
        raise ValueError(f"未知的模型種類：{engine!r}")
    return DEFAULT_MODEL_PATHS[engine]


def engine_label(engine: str) -> str:
    return ENGINE_LABELS.get(engine, engine)


def _resolve_path(path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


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
def _inference_cfg(base_cfg: dict, boundary_weight: float) -> dict:
    out = copy.deepcopy(base_cfg)
    out.setdefault("decode", {})["boundary_weight"] = float(boundary_weight)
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
        "gold_df": gold_df,
        "summary": summary,
    }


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
) -> dict:
    """用已載入的模型跑完整推論＋解碼；測試可直接注入假模型。"""
    if engine not in DEFAULT_MODEL_PATHS:
        raise ValueError(f"未知的模型種類：{engine!r}")
    frame = normalize_nav_dataframe(nav_df)
    if frame.empty:
        raise ValueError("沒有可推論的交易日")

    weight = validate_boundary_weight(
        default_boundary_weight(cfg) if boundary_weight is None else boundary_weight
    )
    dir_probs, bnd_probs = window_probs(engine, models, frame, cfg)
    decode_cfg = _inference_cfg(cfg, weight)
    segments = decode_segments(
        dir_probs, frame.index, decode_cfg, boundary_probs=bnd_probs
    )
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
) -> dict:
    """載入模型後推論；GUI 背景執行緒用的就是這一個入口。"""
    models = load_engine(engine, model_path)
    p = _resolve_path(model_path or default_model_path(engine))
    return predict_with_model(
        nav_df,
        engine,
        models,
        cfg,
        boundary_weight=boundary_weight,
        gold_df=gold_df,
        model_name=p.name,
        gold_note=gold_note,
    )


def redecode(result: dict, boundary_weight, cfg: dict | None = None) -> dict:
    """同一份已算好的機率重新解碼（不重讀資料、不重跑模型）。"""
    weight = validate_boundary_weight(boundary_weight)
    base_cfg = cfg if cfg is not None else result.get("cfg") or dataio.load_config()
    decode_cfg = _inference_cfg(base_cfg, weight)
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


def export_result(
    result,
    out_dir=None,
    kinds=("segments", "daily", "json"),
    include_daily_probs: bool = True,
    daily_path=None,
) -> dict:
    """把推論結果寫成檔案，回 ``{"written": [Path, ...], "skipped": [...]}``。

    * `kinds`：`"segments"`（CSV）、`"daily"`（CSV）、`"json"`、`"png"`；PNG 需要
      figure，`export_result()` 不寫圖，會列進 ``skipped``（請改用 `export_png()`）。
    * `daily_path`：指定逐日 CSV 的目的路徑（給 CLI 的 `--out-daily` 用）；
      相對路徑以專案根目錄為基準。
    * 檔名一律經 `suggest_export_path()`，既有檔案不會被覆蓋。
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
    for kind in kinds:
        if kind == "segments":
            path = suggest_export_path(result, "segments", out_dir)
            segments_dataframe(result).to_csv(path, index=False, encoding="utf-8-sig")
            written.append(path)
        elif kind == "daily":
            if daily_path is None:
                path = suggest_export_path(result, "daily", out_dir)
            else:
                path = _resolve_path(daily_path)
                path.parent.mkdir(parents=True, exist_ok=True)
            daily_dataframe(result, include_probs=include_daily_probs).to_csv(
                path, index=False, encoding="utf-8-sig"
            )
            written.append(path)
        elif kind == "json":
            path = suggest_export_path(result, "json", out_dir)
            doc = _export_document(result, index)
            path.write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            written.append(path)
        else:  # png
            skipped.append(
                "png：export_result() 不寫圖，請把 matplotlib figure 交給 export_png()"
            )
    return {"written": written, "skipped": skipped}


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


def export_png(figure, path) -> bool:
    """把 matplotlib figure 存成 PNG（dpi=150）；沒有 figure 時回 ``False``。

    檔案政策沿著既有 CSV 的習慣：父目錄不存在就建立，回傳是否真的寫了檔。
    """
    if figure is None or not hasattr(figure, "savefig"):
        return False
    target = _resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=150)
    return True
