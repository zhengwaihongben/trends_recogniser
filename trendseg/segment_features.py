# -*- coding: utf-8 -*-
"""段級形狀特徵（方案 A 段分類器輸入）。

一個候選區間 ``[s, e)`` 只用 ``log_nav[s:e]`` 的資料：
- 路徑以固定 ``K`` 點等距重採樣（``y - y_s``，保留淨方向/振幅）；
- 一組可解釋統計特徵（長度、總報酬、波動、斜率/R²/t、回撤/反彈、極值、自相關）。

特徵版本寫入 ``feature_version``，訓練與推論共用 `interval_features()`。
"""
from __future__ import annotations

import numpy as np

from .dataio import cfg_get

FEATURE_VERSION = "shape_v1"

STAT_NAMES: tuple[str, ...] = (
    "length",
    "total_return",
    "mean_return",
    "std_return",
    "skew_return",
    "up_ratio",
    "slope",
    "slope_t",
    "r2",
    "max_drawdown",
    "drawdown_pos",
    "max_runup",
    "runup_pos",
    "max_gain",
    "max_loss",
    "autocorr1",
    "log_length",
)


def n_path_points(cfg: dict | None) -> int:
    """從 ``[segment_model].n_path_points`` 讀點數（預設 32，至少 2）。"""
    try:
        value = int(cfg_get(cfg, "segment_model", "n_path_points", default=32))
    except (TypeError, ValueError):
        value = 32
    return max(value, 2)


def feature_names(cfg: dict | None = None) -> tuple[str, ...]:
    """回傳完整特徵名稱（長度 = 特徵維度）。"""
    k = n_path_points(cfg)
    path = tuple(f"path_{i:02d}" for i in range(k))
    return path + STAT_NAMES


def n_features(cfg: dict | None = None) -> int:
    return len(feature_names(cfg))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 0.0
    da = a - float(a.mean())
    db = b - float(b.mean())
    denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    if not np.isfinite(denom) or denom <= 1e-15:
        return 0.0
    val = float(np.dot(da, db) / denom)
    return val if np.isfinite(val) else 0.0


def interval_features(
    log_nav, start: int, end: int, cfg: dict | None = None
) -> np.ndarray:
    """抽取 ``[start, end)`` 區間特徵（1D float64，長度 = `n_features()`）。

    只用區間內資料；L=1 或全常數時回傳有限值（無 NaN/Inf）。
    """
    nav = np.asarray(log_nav, dtype=np.float64).ravel()
    s = int(start)
    e = int(end)
    if s < 0 or e > nav.size or e <= s:
        raise ValueError(f"區間不合法：start={start}, end={end}, n={nav.size}")
    y = nav[s:e]
    L = int(y.size)
    k = n_path_points(cfg)

    rel = y - y[0]
    if L == 1:
        path = np.zeros(k, dtype=np.float64)
    else:
        xp = np.linspace(0.0, L - 1.0, k)
        path = np.interp(xp, np.arange(L, dtype=np.float64), rel)

    returns = np.diff(y) if L > 1 else np.empty(0, dtype=np.float64)
    total_return = float(rel[-1])
    if returns.size:
        mean_r = float(returns.mean())
        std_r = float(returns.std(ddof=0))
        up_ratio = float(np.mean(returns > 0.0))
        max_gain = float(returns.max())
        max_loss = float(returns.min())
    else:
        mean_r = std_r = up_ratio = max_gain = max_loss = 0.0
    if returns.size >= 3 and std_r > 1e-12:
        z = (returns - mean_r) / std_r
        skew = float(np.mean(z ** 3))
        skew = skew if np.isfinite(skew) else 0.0
    else:
        skew = 0.0

    x = np.arange(L, dtype=np.float64)
    if L > 1:
        xm = x - x.mean()
        x_var = float(np.dot(xm, xm))
        if x_var > 1e-15:
            ym = y - y.mean()
            slope = float(np.dot(xm, ym) / x_var)
            intercept = float(y.mean() - slope * x.mean())
            fitted = slope * x + intercept
            ss_res = float(np.sum((y - fitted) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0
            if ss_res > 1e-15 and L > 2:
                se = float(np.sqrt((ss_res / (L - 2)) / x_var))
                slope_t = slope / se if se > 1e-15 else 0.0
                if not np.isfinite(slope_t):
                    slope_t = 0.0
            else:
                slope_t = 0.0
        else:
            slope = slope_t = r2 = 0.0
    else:
        slope = slope_t = r2 = 0.0

    running_max = np.maximum.accumulate(y)
    dd = running_max - y
    max_dd = float(dd.max()) if L else 0.0
    dd_pos = float(np.argmax(dd) / (L - 1)) if L > 1 else 0.0
    running_min = np.minimum.accumulate(y)
    ru = y - running_min
    max_ru = float(ru.max()) if L else 0.0
    ru_pos = float(np.argmax(ru) / (L - 1)) if L > 1 else 0.0

    autocorr = _safe_corr(returns[:-1], returns[1:]) if returns.size >= 3 else 0.0

    stats = np.array(
        [
            float(L),
            total_return,
            mean_r,
            std_r,
            skew,
            up_ratio,
            slope,
            slope_t,
            r2,
            max_dd,
            dd_pos,
            max_ru,
            ru_pos,
            max_gain,
            max_loss,
            autocorr,
            float(np.log(max(L, 1))),
        ],
        dtype=np.float64,
    )
    out = np.concatenate([path, stats])
    # 清掉任何非有限值（理論上不該有；保護訓練/推論）
    out = np.where(np.isfinite(out), out, 0.0)
    return out


def intervals_matrix(log_nav, intervals, cfg: dict | None = None) -> np.ndarray:
    """批次抽特徵：``intervals`` 為 ``[(s, e), ...]``，回傳 (n, F) float64。"""
    rows = [interval_features(log_nav, s, e, cfg) for s, e in intervals]
    if not rows:
        return np.zeros((0, n_features(cfg)), dtype=np.float64)
    return np.vstack(rows).astype(np.float64)
