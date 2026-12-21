"""訓練資料組裝：標注 + 淨值 → 逐日陣列、切窗、npz、LOFO 切分。

本模組只做「資料」，不含任何模型、損失函式或訓練迴圈。

三個核心概念
------------
逐日 3 分類
    每一天屬於 up(0) / down(1) / range(2)；沒有標注覆蓋的日子是 -1。
    段標注 CSV 每列是一段（**含頭含尾**），`day_label_array()` 展開成逐日標籤。

方向 loss 遮罩（mask）
    `direction_mask()` 決定「這一天的方向標籤算不算 loss」。三個條件都要成立：
      (a) 有標籤（>= 0）；
      (b) 所屬段長 >= ``min_len``（同標籤連續天數；短段多半是雜訊）；
      (c) 離任何段邊界 > ``band_days`` 天。
    邊界的定義是「位置 b 表示第 b 天與第 b+1 天的標籤不同，且兩天都有標籤」；
    距離取 ``min(|t - b|, |t - (b+1)|)``。窗口首日不會被當成邊界（-1 與標籤的
    交界本來就由 (a) 排掉）。``min_len`` 來自 ``[scale.<scale>].min_len``，
    ``band_days`` 來自 ``[labeling].ignore_band_days``。
    短段、以及邊界前後各 ``band_days`` 天，都不計入方向 loss。

逐樣本標準化
    `features()` 用「傳進來的整段窗口」自己的均值／標準差做欄位標準化；
    `build_dataset()` 再對每個訓練樣本（W 天）重新標準化一次。模型看到的
    每個樣本都是零均值、單位變異數，跨基金、跨年代的淨值水平差異不會被
    當成訊號。

不得使用未來資訊
    所有滾動統計都只往左看（pandas ``.rolling`` 預設語意）；視窗內的標準化
    統計量屬於「該樣本自己」，訓練時不跨越樣本邊界。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataio as dio
from .dataio import cfg_get
from .fileio import atomic_write_bytes
from .labeling import load_labels, to_daily

__all__ = [
    "LABEL_ORDER",
    "FEATURE_NAMES",
    "FEATURE_NAMES_AMP",
    "FEATURE_NAMES_EXT",
    "FEATURE_NAMES_EXT2",
    "window_slices",
    "features",
    "causal_zscore",
    "zscore_settings",
    "day_label_array",
    "boundary_target",
    "boundary_mask",
    "direction_mask",
    "build_window",
    "build_dataset",
    "save_dataset",
    "load_dataset",
    "lofo_folds",
]

#: 逐日標籤的整數順序；必須與 `trendseg.eval.decode` 一致（0=up 1=down 2=range）。
LABEL_ORDER = ("up", "down", "range")
_LABEL_CODE = {name: i for i, name in enumerate(LABEL_ORDER)}

#: `features()` 的欄位順序。全部只用「當日及以前」的資料即可算出。
FEATURE_NAMES = (
    "log_nav_z",  # 整窗去均值／標準化後的 log 淨值（趨勢形狀）
    "ret_z",      # 日對數報酬
    "ret5_z",     # 5 日累積對數報酬
    "std20",      # 日報酬 20 日滾動標準差（波動）
    "std60",      # 日報酬 60 日滾動標準差（波動）
    "ma20_gap",   # log(nav / MA20)：離 20 日均線多遠
    "ma60_gap",   # log(nav / MA60)：離 60 日均線多遠
    "dd60",       # log 淨值距 60 日高點（<= 0 的回撤深度）
)

#: 振幅／位置擴充欄位（實驗用；順序接在 `FEATURE_NAMES` 之後，所以前 8 欄不變）。
#: 由 `[features].names`（或 `--feature-set ext`）選用；預設仍只用 `FEATURE_NAMES`。
FEATURE_NAMES_EXT = FEATURE_NAMES + (
    "dist_hi20",  # log(nav / 20 日高)：離 20 日高點多遠（<= 0）
    "dist_lo20",  # log(nav / 20 日低)：離 20 日低點多遠（>= 0）
    "amp20",      # 20 日（log 高 - log 低）：近期擺幅
    "dd120",      # log 淨值距 120 日高點：長回撤深度
)

#: 最小擴充：只加「近期擺幅」一欄（實驗用；`--feature-set amp`）。
#: 第二階擴充：中長期動能／擺幅／位置（實驗用；前 12 欄不變）。
FEATURE_NAMES_EXT2 = FEATURE_NAMES_EXT + (
    "ret10",        # 10 日累積對數報酬
    "ret20",        # 20 日累積對數報酬
    "dist_hi60",    # 距 60 日高點
    "dist_lo60",    # 距 60 日低點
    "amp60",        # 60 日擺幅
    "ma20_slope",   # 20 日均線 10 日變化（log）
    "ma60_slope",   # 60 日均線 10 日變化（log）
    "range_pos60",  # 60 日區間位置（0–1）
)

#: 最小擴充：只加「近期擺幅」一欄（實驗用；`--feature-set amp`）。
FEATURE_NAMES_AMP = FEATURE_NAMES + ("amp20",)

#: `[scale.<scale>].min_len` 的保底值（config 缺鍵時使用）。
_DEFAULT_MIN_LEN = {"main": 10, "sub": 5}
#: `[labeling].ignore_band_days` 的保底值。
_DEFAULT_BAND_DAYS = 3

#: `[training].zscore_mode` 的合法值；預設 `"slice"`（維持既有行為）。
_ZSCORE_MODES = ("slice", "causal")
_DEFAULT_ZSCORE_MODE = "slice"
#: `[training].causal_lookback` 的保底值（= 一個訓練窗的長度）。
_DEFAULT_CAUSAL_LOOKBACK = 250
#: `[model].short_boost_max_days` 的保底值（「中短段」的交易日數上限，兩端含）。
_DEFAULT_SHORT_BOOST_MAX_DAYS = 15
#: `[model].short_boost_weight` 的保底值（中短段每日方向 loss 的倍率）。
_DEFAULT_SHORT_BOOST_WEIGHT = 1.5

_NPZ_KEYS = (
    "X",
    "y_dir",
    "y_bnd",
    "mask",
    "bnd_mask",
    "dir_weight",
    "fund",
    "window_key",
    "start_pos",
)


# --------------------------------------------------------------------------- #
# 參數
# --------------------------------------------------------------------------- #
def _min_len(cfg: dict | None, scale: str) -> int:
    """段長下限：``[scale.<scale>].min_len``（缺鍵用保底值）。"""
    return int(
        cfg_get(cfg, "scale", scale, "min_len", default=_DEFAULT_MIN_LEN.get(scale, 10))
    )


def _band_days(cfg: dict | None) -> int:
    """邊界忽略帶半徑：``[labeling].ignore_band_days``（缺鍵用 3）。"""
    return int(cfg_get(cfg, "labeling", "ignore_band_days", default=_DEFAULT_BAND_DAYS))


def short_boost_settings(cfg: dict | None) -> tuple[int, float]:
    """讀 `[model].short_boost_max_days` 與 `[model].short_boost_weight`。

    Returns
    -------
    tuple[int, float]
        ``(max_days, weight)``。關閉時一律回 ``(0, 1.0)``：``max_days <= 0``
        （0 = 關閉）或 ``weight <= 1.0``（1.0 等於沒放大）都視同關閉。
    """
    max_days = int(
        cfg_get(
            cfg,
            "model",
            "short_boost_max_days",
            default=_DEFAULT_SHORT_BOOST_MAX_DAYS,
        )
    )
    weight = float(
        cfg_get(cfg, "model", "short_boost_weight", default=_DEFAULT_SHORT_BOOST_WEIGHT)
    )
    if max_days <= 0 or weight <= 1.0:
        return 0, 1.0
    return max_days, weight


def short_segment_weight(day_labels, max_days: int, weight: float) -> np.ndarray:
    """逐日方向 loss 權重：段長（兩端含）``<= max_days`` 的標注段設成 ``weight``。

    「段」的切法與 `direction_mask()` 完全一致：同標籤連續天，被 ``-1``
    （未標注）打斷就分段；``-1`` 本身永遠不計入任何段。關閉
    （``max_days <= 0`` 或 ``weight <= 1.0``）時回全 1.0，與未啟用時逐位相同。

    Parameters
    ----------
    day_labels
        逐日方向標籤（`day_label_array()` 的輸出），``-1`` 代表未標注。
    max_days
        段長上限（交易日數，兩端含）。
    weight
        中短段的每日倍率。

    Returns
    -------
    np.ndarray
        ``(T,)`` float32；預設全 1.0。
    """
    labels = np.asarray(day_labels).reshape(-1)
    out = np.ones(labels.shape[0], dtype=np.float32)
    if max_days <= 0 or weight <= 1.0:
        return out
    boost = np.float32(weight)
    n = labels.shape[0]
    i = 0
    while i < n:
        if labels[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        if (j - i + 1) <= max_days:
            out[i : j + 1] = boost
        i = j + 1
    return out


def dir_weight_mode(cfg: dict | None) -> str:
    """逐日方向 loss 的加權模式：``[model].dir_weight_mode``。

    ``"boost"``（預設）＝現行行為：短段逐日倍率（`short_boost_settings`）。
    ``"segment"``＝段級監督：每段總權重相同（段內每日 ``1/L``，再整體縮放
    使已標注日的平均權重仍為 1.0）。長段不再因為天數多而主導方向 loss，
    等於用「一段一票」取代「一天一票」。
    """
    mode = str(cfg_get(cfg, "model", "dir_weight_mode", default="boost")).strip().lower()
    if mode not in ("boost", "segment"):
        raise ValueError(
            f"[model].dir_weight_mode 只能是 'boost' 或 'segment'，收到 {mode!r}"
        )
    return mode


def segment_equal_weight(day_labels) -> np.ndarray:
    """段級監督權重：每段貢獻相同總權重，形狀 ``(T,)``、dtype float32。

    「段」的切法與 `direction_mask()` 一致（同標籤連續天，``-1`` 打斷）。
    第 i 段長 L 的每一天得 ``scale / L``，其中 ``scale = n_labeled / n_segments``，
    使已標注日的平均權重為 1.0，總 loss 量級與全 1.0 相近。``-1`` 日回 1.0
    （反正被 ``mask`` 擋掉）。
    """
    labels = np.asarray(day_labels).reshape(-1)
    out = np.ones(labels.shape[0], dtype=np.float32)
    n = labels.shape[0]
    segs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if labels[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        segs.append((i, j + 1))
        i = j + 1
    if not segs:
        return out
    n_labeled = sum(b - a for a, b in segs)
    scale = float(n_labeled) / float(len(segs))
    for a, b in segs:
        out[a:b] = np.float32(scale / float(b - a))
    return out


def zscore_settings(cfg: dict | None) -> tuple[str, int]:
    """讀 `[training].zscore_mode` 與 `[training].causal_lookback`（含合法性檢查）。

    Returns
    -------
    tuple[str, int]
        ``(mode, lookback)``；``mode`` 只會是 ``"slice"`` 或 ``"causal"``。
        ``lookback`` 一律轉成 ``int``，用於 `causal_zscore()` 的回看長度。

    Raises
    ------
    ValueError
        模式不在 `_ZSCORE_MODES` 內，或 ``causal_lookback <= 0``。
    """
    mode = str(
        cfg_get(cfg, "training", "zscore_mode", default=_DEFAULT_ZSCORE_MODE)
    ).strip().lower()
    if mode not in _ZSCORE_MODES:
        raise ValueError(
            f"[training].zscore_mode 只能是 {'/'.join(_ZSCORE_MODES)}"
            f"（收到 {mode!r}）"
        )
    lookback = int(
        cfg_get(
            cfg, "training", "causal_lookback", default=_DEFAULT_CAUSAL_LOOKBACK
        )
    )
    if lookback <= 0:
        raise ValueError(f"[training].causal_lookback 必須 > 0（收到 {lookback!r}）")
    return mode, lookback


def _window_key(fund: str, start, end) -> str:
    """窗口鍵：``<code>_<起YYYYMMDD>_<迄YYYYMMDD>``（不含副檔名）。"""
    return Path(dio.label_filename(fund, start, end)).stem


# --------------------------------------------------------------------------- #
# 切窗
# --------------------------------------------------------------------------- #
def window_slices(n_days: int, window: int, stride: int) -> list[tuple[int, int]]:
    """把 ``n_days`` 天切成 ``[start, end)`` 的滑動窗。

    最後一個窗允許與前一個重疊，但**不會**超出 ``n_days``；也不額外把
    尾端對齊到 ``n_days``（尾端樣本由 ``stride`` 決定，避免同一份資料被
    重複採樣兩次）。

    Parameters
    ----------
    n_days
        可用交易日數。
    window
        每個樣本的天數（W）；必須 > 0。
    stride
        相鄰樣本起點的間隔（S）；必須 > 0。

    Returns
    -------
    list[tuple[int, int]]
        ``n_days < window`` 時回 ``[]``；``n_days == window`` 時回
        ``[(0, window)]``。
    """
    n, w, s = int(n_days), int(window), int(stride)
    if w <= 0:
        raise ValueError(f"window 必須 > 0（收到 {window!r}）")
    if s <= 0:
        raise ValueError(f"stride 必須 > 0（收到 {stride!r}）")
    if n < w:
        return []
    return [(a, a + w) for a in range(0, n - w + 1, s)]


# --------------------------------------------------------------------------- #
# 特徵
# --------------------------------------------------------------------------- #

def _feature_names(cfg: dict | None) -> tuple[str, ...]:
    """`[features].names` 指定的欄位（缺鍵＝`FEATURE_NAMES`）。"""
    raw = cfg_get(cfg, "features", "names", default=None)
    if not raw:
        return FEATURE_NAMES
    names = tuple(str(x) for x in raw)
    unknown = [n for n in names if n not in FEATURE_NAMES_EXT2]
    if unknown:
        raise ValueError(f"[features].names 含未知欄位：{unknown}")
    return names


def features(nav_df: pd.DataFrame, names=None) -> np.ndarray:
    """由一個窗口的淨值算特徵矩陣，形狀 ``(T, len(FEATURE_NAMES))``、dtype float32。

    欄位由 ``names`` 指定（預設 `FEATURE_NAMES`；順序即回傳欄位順序）。
    歷史不足（60 日滾動窗需要 60 筆）造成的 NaN
    **一律填 0.0**；輸出保証沒有 NaN、也沒有 inf。整段窗口的每一欄都會用
    該窗自己的均值／標準差標準化（標準差 < 1e-9 時除以 1.0，即常數欄位
    變成 0）。

    Parameters
    ----------
    nav_df
        `dataio.load_window_nav()` 的回傳格式：index=交易日遞增，
        columns 至少含 ``nav``（可選 ``log_nav``），且 ``nav > 0``。
    """
    nav = pd.Series(np.asarray(nav_df["nav"], dtype=float), index=nav_df.index)
    if "log_nav" in nav_df.columns:
        lnav = pd.Series(np.asarray(nav_df["log_nav"], dtype=float), index=nav.index)
    else:
        lnav = pd.Series(np.log(nav.to_numpy()), index=nav.index)
    lnav = lnav.replace([np.inf, -np.inf], np.nan)

    # 日對數報酬：首日沒有前一日，補 0；其他缺值（不該出現）也比照 0。
    r = lnav.diff()
    if len(r):
        r.iloc[0] = 0.0
    r = r.fillna(0.0)

    ma20 = nav.rolling(20, min_periods=20).mean()
    ma60 = nav.rolling(60, min_periods=60).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        gap20 = lnav - np.log(ma20)
        gap60 = lnav - np.log(ma60)

    hi20 = lnav.rolling(20, min_periods=20).max()
    lo20 = lnav.rolling(20, min_periods=20).min()
    hi120 = lnav.rolling(120, min_periods=120).max()
    hi60 = lnav.rolling(60, min_periods=60).max()
    lo60 = lnav.rolling(60, min_periods=60).min()
    with np.errstate(divide="ignore", invalid="ignore"):
        ma20_slope = np.log(ma20) - np.log(ma20.shift(10))
        ma60_slope = np.log(ma60) - np.log(ma60.shift(10))
    amp60 = hi60 - lo60
    range_pos60 = (lnav - lo60) / amp60.where(amp60 > 1e-12, np.nan)

    raw = {
        "log_nav_z": lnav,
        "ret_z": r,
        "ret5_z": r.rolling(5, min_periods=5).sum(),
        "std20": r.rolling(20, min_periods=20).std(ddof=0),
        "std60": r.rolling(60, min_periods=60).std(ddof=0),
        "ma20_gap": gap20,
        "ma60_gap": gap60,
        "dd60": lnav - lnav.rolling(60, min_periods=60).max(),
        "dist_hi20": lnav - hi20,
        "dist_lo20": lnav - lo20,
        "amp20": hi20 - lo20,
        "dd120": lnav - hi120,
        "ret10": r.rolling(10, min_periods=10).sum(),
        "ret20": r.rolling(20, min_periods=20).sum(),
        "dist_hi60": lnav - hi60,
        "dist_lo60": lnav - lo60,
        "amp60": amp60,
        "ma20_slope": ma20_slope,
        "ma60_slope": ma60_slope,
        "range_pos60": range_pos60,
    }

    cols: list[np.ndarray] = []
    selected = tuple(FEATURE_NAMES if names is None else names)
    for name in selected:
        v = np.asarray(raw[name], dtype=float)
        finite = np.isfinite(v)
        if finite.any():
            mu = float(v[finite].mean())
            sd = float(v[finite].std())
        else:
            mu, sd = 0.0, 0.0
        if not np.isfinite(sd) or sd < 1e-9:
            sd = 1.0
        v = (v - mu) / sd
        v[~np.isfinite(v)] = 0.0
        cols.append(v.astype(np.float32))
    if not cols:  # pragma: no cover - FEATURE_NAMES 永遠非空
        return np.zeros((len(nav), 0), dtype=np.float32)
    return np.stack(cols, axis=1).astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
# 因果標準化
# --------------------------------------------------------------------------- #
def causal_zscore(x, lookback: int = 250) -> np.ndarray:
    """逐列因果標準化：第 t 列只用 ``x[max(0, t-L+1) : t+1]`` 的統計量。

    這是 `features()`／`build_dataset()` 那個「用整片自己的 mean/std」的對照組：
    統計量只看當日與之前 ``L-1`` 天，**絕不看 t 之後**，所以不會有 look-ahead。

    Parameters
    ----------
    x
        形狀 ``(T, F)`` 的數值陣列（float32 / float64）。非有限值（NaN/inf）
        不參與均值／標準差計算，標準化後一律填 0.0。
    lookback
        回看長度 L；一律用 ``int()`` 轉整數，必須 > 0。``L > T`` 就等於
        expanding（第 t 列用 ``x[0:t+1]``）。

    Returns
    -------
    np.ndarray
        同形狀陣列，dtype 跟輸入的浮點 dtype 一致（輸入不是浮點時回 float64）。
        每一欄都用窗內的母體標準差（``ddof=0``，與 ``ndarray.std()`` 相同）；
        標準差 < 1e-9 或非有限值時除以 1.0（該欄變 0）。``T == 0`` 回同形狀
        的空陣列。
    """
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"causal_zscore 需要 (T, F) 二維陣列（收到形狀 {arr.shape}）")
    lb = int(lookback)
    if lb <= 0:
        raise ValueError(f"causal_zscore 的 lookback 必須 > 0（收到 {lookback!r}）")

    out_dtype = (
        arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.dtype(np.float64)
    )
    vals = np.asarray(arr, dtype=np.float64)
    n = int(vals.shape[0])
    out = np.zeros(vals.shape, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - lb + 1)
        seg = vals[lo : t + 1]
        finite = np.isfinite(seg)
        counts = finite.sum(axis=0)
        safe = np.where(finite, seg, 0.0)
        mu = np.where(counts > 0, safe.sum(axis=0) / np.maximum(counts, 1), 0.0)
        dev = np.where(finite, safe - mu, 0.0)
        var = (dev * dev).sum(axis=0) / np.maximum(counts, 1)
        sd = np.sqrt(np.maximum(var, 0.0))
        sd = np.where(np.isfinite(sd) & (sd >= 1e-9), sd, 1.0)
        row = (vals[t] - mu) / sd
        out[t] = np.where(np.isfinite(row), row, 0.0)
    return out.astype(out_dtype, copy=False)


# --------------------------------------------------------------------------- #
# 逐日標籤與目標
# --------------------------------------------------------------------------- #
def day_label_array(nav_index, labels_df: pd.DataFrame, scale: str = "main") -> np.ndarray:
    """段標注 → 逐日標籤，形狀 ``(T,)``、dtype int64，值 0/1/2，未覆蓋為 -1。

    語意與 `labeling.to_daily()` 相同：每列一段、**含頭含尾**；段的日期以
    ``nav_index`` 對齊，超出 index 的部分（例如標注延伸到 NAV 之後）直接
    忽略，不會拋錯。``scale`` 用來只取某個尺度的段。
    """
    daily = to_daily(nav_index, labels_df, scale=scale)
    out = np.full(len(daily), -1, dtype=np.int64)
    for i, value in enumerate(daily.to_numpy(dtype=object)):
        if isinstance(value, str):
            code = _LABEL_CODE.get(value.strip())
            if code is not None:
                out[i] = code
    return out


def boundary_target(day_labels: np.ndarray) -> np.ndarray:
    """逐日標籤 → 邊界目標，形狀 ``(max(T-1, 0),)``、dtype float32。

    位置 t 代表「第 t 天與第 t+1 天之間」：兩天標籤不同且都 >= 0 時為
    1.0，否則 0.0。任一天是 -1（未覆蓋）就不算邊界——不能拿「沒有標注」
    當成「趨勢轉折」。
    """
    y = np.asarray(day_labels, dtype=np.int64).ravel()
    if y.shape[0] < 2:
        return np.zeros(0, dtype=np.float32)
    change = (y[:-1] != y[1:]) & (y[:-1] >= 0) & (y[1:] >= 0)
    return change.astype(np.float32)


def boundary_mask(day_labels: np.ndarray) -> np.ndarray:
    """逐日標籤 → 邊界 loss 的有效 edge 遮罩，形狀 ``(max(T-1, 0),)``、float32。

    位置 t 代表「第 t 天與第 t+1 天之間」：兩天都有標籤（``>= 0``）時為
    1.0，否則 0.0。

    **刻意不繼承 :func:`direction_mask` 的忽略帶／最短段限制**。那些是
    「這一天的方向標籤可不可信」的規則；真正的段邊界恰好落在忽略帶內，
    若拿方向遮罩當邊界 loss 的有效性，所有正例都會被濾掉，邊界頭只學到
    「永遠不是邊界」。2026-12-09 就是這樣壞掉的：bnd loss 用
    ``pair_mask = 0.5*(mask[t]+mask[t+1]) > 0``，而每個真邊界兩側的日子
    都在忽略帶內（mask=0）→ 正例全滅，test AUC 0.466、機率塌到 2e-4。
    """
    y = np.asarray(day_labels, dtype=np.int64).ravel()
    if y.shape[0] < 2:
        return np.zeros(0, dtype=np.float32)
    ok = (y[:-1] >= 0) & (y[1:] >= 0)
    return ok.astype(np.float32)


def direction_mask(day_labels: np.ndarray, min_len: int, band_days: int) -> np.ndarray:
    """逐日方向 loss 遮罩，形狀 ``(T,)``、dtype float32（1.0 可信／0.0 不計 loss）。

    1.0 的條件（全部要滿足）：

    (a) 該天有標籤（>= 0）；
    (b) 該天所屬段的長度 >= ``min_len``。段＝同標籤的連續天數，只算 >= 0
        的連續段；被 -1 打斷就各自成段。``min_len <= 1`` 等於不限制。
    (c) 與任何段邊界的距離 > ``band_days``。邊界 b 表示第 b 天與第 b+1 天
        標籤不同（且兩天都有標籤），距離取 ``min(|t-b|, |t-(b+1)|)``；
        ``band_days`` <= 0 等於不設忽略帶。

    也就是：短段、以及邊界前後各 ``band_days`` 天，都不算 loss。
    """
    y = np.asarray(day_labels, dtype=np.int64).ravel()
    n = int(y.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    ml = max(int(min_len), 1)
    band = max(int(band_days), 0)

    mask = np.ones(n, dtype=np.float32)
    mask[y < 0] = 0.0

    # (b) 段長：只掃 >= 0 的連續同標籤段。
    i = 0
    while i < n:
        if y[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and y[j + 1] == y[i]:
            j += 1
        if (j - i + 1) < ml:
            mask[i : j + 1] = 0.0
        i = j + 1

    # (c) 邊界帶：位置 b 的距離場是「到 b 或到 b+1」取小，所以
    # [b - band, b + 1 + band] 全部歸零。
    bounds = np.flatnonzero((y[:-1] != y[1:]) & (y[:-1] >= 0) & (y[1:] >= 0))
    for b in bounds:
        lo = max(0, int(b) - band)
        hi = min(n, int(b) + band + 2)
        mask[lo:hi] = 0.0

    return mask


# --------------------------------------------------------------------------- #
# 單一窗口
# --------------------------------------------------------------------------- #
def build_window(
    fund: str, start, end, cfg: dict | None = None, scale: str = "main"
) -> dict:
    """讀一個窗口的淨值 + 標注，回傳整窗的訓練素材（**不切窗**）。

    Parameters
    ----------
    fund, start, end
        窗口；``start`` / ``end`` 接受 ``date`` / ``'YYYY-MM-DD'`` /
        ``'YYYYMMDD'``。淨值走 `dataio.load_window_nav()`（精確窗口檔 →
        歸檔 → 快取裁切），讀不到會丟 `FileNotFoundError`。
    cfg
        config dict；``None`` 代表沿用 `dataio` 的預設載入行為。
    scale
        只取這個尺度的標注段（預設 ``"main"``）。

    Returns
    -------
    dict
        ``fund`` (str)、``window`` (str，``<code>_<起>_<迄>``)、
        ``index`` (DatetimeIndex)、``X`` ``(T, F)`` float32、
        ``y_dir`` ``(T,)`` int64、``y_bnd`` ``(T-1,)`` float32、
        ``mask`` ``(T,)`` float32、``dir_weight`` ``(T,)`` float32（逐日方向
        loss 倍率：段長 <= ``[model].short_boost_max_days`` 的標注段設成
        ``[model].short_boost_weight``，關閉時全 1.0），以及 ``truncated``：
        標注段有超出 NAV index 的部分（資料被截斷）時為 True。
    """
    code = str(fund).strip()
    nav_df = dio.load_window_nav(code, start, end, cfg=cfg)
    index = pd.DatetimeIndex(nav_df.index)
    labels_df = load_labels(dio.label_path_for(code, start, end, cfg=cfg))

    y_dir = day_label_array(index, labels_df, scale=scale)

    truncated = False
    if len(index):
        sub = (
            labels_df[labels_df["scale"] == scale]
            if "scale" in labels_df.columns
            else labels_df
        )
        for _, rec in sub.iterrows():
            s, e = rec.get("start_date"), rec.get("end_date")
            if pd.isna(s) or pd.isna(e):
                continue
            if pd.Timestamp(s) < index[0] or pd.Timestamp(e) > index[-1]:
                truncated = True
                break

    boost_max_days, boost_weight = short_boost_settings(cfg)
    if dir_weight_mode(cfg) == "segment":
        dir_weight = segment_equal_weight(y_dir)
    else:
        dir_weight = short_segment_weight(y_dir, boost_max_days, boost_weight)

    return {
        "fund": code,
        "window": _window_key(code, start, end),
        "index": index,
        "X": features(nav_df, names=_feature_names(cfg)),
        "y_dir": y_dir,
        "y_bnd": boundary_target(y_dir),
        "bnd_mask": boundary_mask(y_dir),
        "dir_weight": dir_weight,
        "mask": direction_mask(y_dir, _min_len(cfg, scale), _band_days(cfg)),
        "truncated": bool(truncated),
    }


# --------------------------------------------------------------------------- #
# 整個資料集
# --------------------------------------------------------------------------- #
def build_dataset(
    windows=None,
    cfg: dict | None = None,
    window: int | None = None,
    stride: int | None = None,
    scale: str = "main",
) -> dict:
    """把所有（或指定的）標注窗口切成訓練樣本 batch。

    一次只持有一個窗口的 DataFrame：載入 → 算整窗特徵 → 切窗 → 只留切片，
    然後就丟掉那個窗口。

    Parameters
    ----------
    windows
        `dataio.RawEntry` 這類物件（需有 ``.fund`` / ``.start`` / ``.end``）。
        ``None`` 代表 ``dataio.list_label_entries()`` 的全部已標注窗口。
    cfg
        config dict；``None`` 代表現在讀 config.toml。
    window, stride
        覆寫 ``[training].window`` / ``[training].stride``。
    scale
        標注尺度（預設 ``"main"``）。

    標準化模式由 ``[training].zscore_mode`` 決定：

    - ``"slice"``（預設）：每片用自己的 mean/std（既有行為，含輕微 look-ahead，
      因為統計量看到切片後段）。
    - ``"causal"``：切片前先對整個窗口算 `causal_zscore(feats, causal_lookback)`，
      再照同樣的切窗取片段；每列統計量只看當日與之前 ``causal_lookback - 1`` 天。

    Returns
    -------
    dict
        ``X`` ``(N, W, F)`` float32、``y_dir`` ``(N, W)`` int64、
        ``y_bnd`` ``(N, W-1)`` float32、``mask`` ``(N, W)`` float32、
        ``fund`` ``(N,)`` ``<U8``、``window_key`` ``(N,)`` ``<U64``、
        ``start_pos`` ``(N,)`` int64（該樣本在窗口內的起始索引），
        以及 ``meta``：

        - ``funds``：排序後的基金代碼（list[str]）
        - ``n_windows``：真正產出樣本的窗口數
        - ``skipped``：被跳過的窗口鍵（淨值／標注讀不到，或天數不足一個 W）
        - ``truncated``：標注超出 NAV index 而被截斷的窗口鍵
        - ``window`` / ``stride`` / ``features``
        - ``zscore_mode`` / ``causal_lookback``：這次用的標準化模式與回看長度

        ``"slice"`` 模式下每個樣本都用它自己的 W 天統計量重新標準化；
        ``"causal"`` 模式下 X 直接是整窗因果標準化後的切片。
    """
    if cfg is None:
        cfg = dio.load_config()
    w = int(window if window is not None else cfg_get(cfg, "training", "window", default=250))
    s = int(stride if stride is not None else cfg_get(cfg, "training", "stride", default=20))
    if w <= 0:
        raise ValueError(f"window 必須 > 0（收到 {window!r}）")
    if s <= 0:
        raise ValueError(f"stride 必須 > 0（收到 {stride!r}）")
    zscore_mode, causal_lookback = zscore_settings(cfg)

    entries = list(windows) if windows is not None else dio.list_label_entries(cfg)

    xs: list[np.ndarray] = []
    y_dirs: list[np.ndarray] = []
    y_bnds: list[np.ndarray] = []
    bnd_masks: list[np.ndarray] = []
    dir_weights: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    funds: list[str] = []
    keys: list[str] = []
    starts: list[int] = []
    skipped: list[str] = []
    truncated: list[str] = []
    n_windows = 0

    for entry in entries:
        key = _window_key(entry.fund, entry.start, entry.end)
        try:
            win = build_window(entry.fund, entry.start, entry.end, cfg=cfg, scale=scale)
        except FileNotFoundError:
            skipped.append(key)
            continue

        if win["truncated"]:
            truncated.append(key)

        slices = window_slices(len(win["index"]), w, s)
        if not slices:
            skipped.append(key)  # 天數不足一個 W
            continue
        n_windows += 1

        x_win = win["X"]
        if zscore_mode == "causal":
            # 先整窗因果標準化，再切片；切片本身不再重算統計量。
            x_win = causal_zscore(x_win, causal_lookback)
        y_dir = win["y_dir"]
        y_bnd = win["y_bnd"]
        bnd_mask = win["bnd_mask"]
        mask = win["mask"]
        fund_code = win["fund"]

        for a, b in slices:
            if zscore_mode == "causal":
                xs.append(np.ascontiguousarray(x_win[a:b], dtype=np.float32))
            else:
                sl = np.asarray(x_win[a:b], dtype=np.float64)
                mu = sl.mean(axis=0)
                sd = sl.std(axis=0)
                sd = np.where(np.isfinite(sd) & (sd >= 1e-9), sd, 1.0)
                sl = (sl - mu) / sd
                xs.append(sl.astype(np.float32))
            y_dirs.append(np.ascontiguousarray(y_dir[a:b]))
            y_bnds.append(np.ascontiguousarray(y_bnd[a : b - 1]))
            bnd_masks.append(np.ascontiguousarray(bnd_mask[a : b - 1]))
            masks.append(np.ascontiguousarray(mask[a:b]))
            dir_weights.append(np.ascontiguousarray(win["dir_weight"][a:b]))
            funds.append(fund_code)
            keys.append(key)
            starts.append(int(a))

    n = len(xs)
    f = len(_feature_names(cfg))
    ds = {
        "X": (
            np.stack(xs).astype(np.float32, copy=False)
            if n
            else np.zeros((0, w, f), dtype=np.float32)
        ),
        "y_dir": (
            np.stack(y_dirs).astype(np.int64, copy=False)
            if n
            else np.zeros((0, w), dtype=np.int64)
        ),
        "y_bnd": (
            np.stack(y_bnds).astype(np.float32, copy=False)
            if n
            else np.zeros((0, max(w - 1, 0)), dtype=np.float32)
        ),
        "bnd_mask": (
            np.stack(bnd_masks).astype(np.float32, copy=False)
            if n
            else np.zeros((0, max(w - 1, 0)), dtype=np.float32)
        ),
        "mask": (
            np.stack(masks).astype(np.float32, copy=False)
            if n
            else np.zeros((0, w), dtype=np.float32)
        ),
        "dir_weight": (
            np.stack(dir_weights).astype(np.float32, copy=False)
            if n
            else np.zeros((0, w), dtype=np.float32)
        ),
        "fund": np.asarray(funds, dtype="<U8"),
        "window_key": np.asarray(keys, dtype="<U64"),
        "start_pos": np.asarray(starts, dtype=np.int64),
    }
    ds["meta"] = {
        "funds": sorted(set(funds)),
        "n_windows": int(n_windows),
        "skipped": list(skipped),
        "truncated": list(truncated),
        "window": w,
        "stride": s,
        "features": list(_feature_names(cfg)),
        "zscore_mode": zscore_mode,
        # review #11：預設 ``slice`` 用整段窗口自己的均值／標準差 → **非因果**
        # （用到未來資料）。artifacts 都是 slice 訓練的，翻掉會作廢，所以保留
        # 預設但把「這件事」明寫進 meta，讓任何下游結果都帶著這個標記。
        "causal": zscore_mode == "causal",
        "causal_lookback": int(causal_lookback),
    }
    return ds


# --------------------------------------------------------------------------- #
# 存讀
# --------------------------------------------------------------------------- #
def save_dataset(ds: dict, path) -> Path:
    """把 `build_dataset()` 的結果存成壓縮 npz（meta 以 JSON 字串存）。

    副檔名不是 ``.npz`` 時會自動補上（numpy 本來也會補，這裡先補是為了讓
    回傳的路徑就是實際寫出的路徑）。回傳實際寫入的 `Path`。

    review #13：先寫到同目錄暫存檔再 ``os.replace``（`fileio.atomic_write_bytes`），
    中途失敗不會留下半個 npz 蓋掉上一份好的資料集。**磁碟格式不變**。
    """
    p = Path(path)
    if p.suffix.lower() != ".npz":
        p = Path(str(p) + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: ds[k] for k in _NPZ_KEYS if k in ds}
    payload["meta_json"] = json.dumps(ds.get("meta", {}), ensure_ascii=False)
    buf = io.BytesIO()
    np.savez_compressed(buf, **payload)
    return atomic_write_bytes(p, buf.getvalue())


def load_dataset(path) -> dict:
    """讀回 `save_dataset()` 寫出的 npz：陣列原樣、meta 還原成 dict。

    字串陣列（``fund`` / ``window_key``）的 dtype 保持存檔時的樣子
    （``<U8`` / ``<U64``），不會被轉成 object。
    """
    p = Path(path)
    if not p.exists() and p.suffix.lower() != ".npz":
        alt = Path(str(p) + ".npz")
        if alt.exists():
            p = alt
    with np.load(p, allow_pickle=False) as z:
        out = {k: z[k] for k in _NPZ_KEYS if k in z.files}
        out["meta"] = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
    return out


# --------------------------------------------------------------------------- #
# Leave-one-fund-out
# --------------------------------------------------------------------------- #
def lofo_folds(fund_codes, k: int | None = None) -> list[dict]:
    """Leave-one-fund-out 切分：每檔基金輪流當驗證集。

    Parameters
    ----------
    fund_codes
        ``(N,)`` 每個樣本所屬基金（字串或字串陣列）。
    k
        只取前 ``k`` 折（基金的字母序）；``None`` 代表全部。

    Returns
    -------
    list[dict]
        每折 ``{"val_fund": str, "train_idx": ndarray, "val_idx": ndarray}``。
        每檔基金最多出現一次；某檔樣本數為 0 就不列（正常情況下不會發生）。
        ``train_idx`` 與 ``val_idx`` 互斥且聯集為全部樣本。
    """
    codes = np.asarray(fund_codes).astype(str).ravel()
    folds: list[dict] = []
    for fund in sorted(set(codes.tolist())):
        val_idx = np.flatnonzero(codes == fund).astype(np.int64)
        if val_idx.size == 0:
            continue
        train_idx = np.flatnonzero(codes != fund).astype(np.int64)
        folds.append({"val_fund": fund, "train_idx": train_idx, "val_idx": val_idx})
    if k is not None:
        folds = folds[: max(int(k), 0)]
    return folds
