# -*- coding: utf-8 -*-
"""以「線性擬合殘差」為段成本的趨勢分段器（研究用，A 方案的落地版）。

為什麼要這個模組
----------------
`trendseg/decode.py` 的 DP 成本只有兩項：逐日方向機率與邊界機率。它不知道
「一段趨勢在價格上長什麼樣」，所以模型可以標出一段 up，但那段裡其實有明顯
的回檔。本模組把所有可能的 `[i, j]` 區間用「log 淨值對時間做線性回歸的殘差
平方和（SSE）」當成本，做全域 DP：

    cost(i..j) = SSE(log NAV[i..j] 對 t 回歸)

段標籤由回歸斜率乘上段長（＝段內總位移）對門檻 `min_move` 判定；相鄰同標籤
的段會合併（`decode_segments()` 也保證相鄰標籤不同，這裡對齊同一個契約）。

三個對外入口
------------
* :func:`fit_positions` — 只回切點位置（給融合用）。
* :func:`decode_fit` — 完整分段（含標籤），可直接跟 `evaluate_window` 接。
* :func:`decode_fused` — 把 `decode_segments()` 的切點與本模組的切點融合，
  再依融合後段落的擬合斜率重新標籤。

參數走 `cfg["fitseg"]`，預設見 `DEFAULTS`；沒這段也能用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULTS",
    "fit_positions",
    "fit_segments",
    "decode_fit",
    "decode_fused",
    "fuse_positions",
]

DEFAULTS = {
    "min_len": 5,       # up/down 段最短交易日數（與 scale.main.min_len 對齊）
    "penalty": 0.001,   # 每多一段的懲罰（dev 掃描選出；見 docs/）
    "min_move": 0.02,   # 段內總位移 >= 此值才算 up/down（log 空間，≈2%）
    "fuse_min_gap": 2,  # 融合時「距既有切點 <= 此值視為同一個切點」
}

_EPS = 1e-12
_LABELS = ("up", "down", "range")


def _cfg(overrides: dict | None = None) -> dict:
    out = dict(DEFAULTS)
    if overrides:
        for key, value in overrides.items():
            if key in out:
                out[key] = value
    return out


def _as_values(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _prefix(y: np.ndarray) -> tuple[np.ndarray, ...]:
    """回 `(S0, S1, S2, Sy, Sty, S2y, Syy)`，leading 0 方便算區間和。"""
    total = y.size
    t = np.arange(total, dtype=np.float64)
    ones = np.ones(total, dtype=np.float64)

    def _cum(a):
        return np.concatenate(([0.0], np.cumsum(a)))

    return (
        _cum(ones),
        _cum(t),
        _cum(t * t),
        _cum(y),
        _cum(t * y),
        _cum(t * t * y),
        _cum(y * y),
    )


def _seg_stats(pfx, i, j):
    """回 `(sxx, sxy, syy)`；`i`/`j` 可為陣列。"""
    _s0, s1, s2, _sy_unused, sty, _s2y, syy = pfx
    sy = pfx[3]
    n = (j - i + 1).astype(np.float64)
    d1 = s1[j + 1] - s1[i]
    d2 = s2[j + 1] - s2[i]
    dy = sy[j + 1] - sy[i]
    dty = sty[j + 1] - sty[i]
    dyy = syy[j + 1] - syy[i]
    sxx = d2 - d1 * d1 / n
    sxy = dty - d1 * dy / n
    syy_c = dyy - dy * dy / n
    return sxx, sxy, syy_c


def _resid_cost(pfx, i, j) -> np.ndarray:
    """段 `i..j` 的擬合殘差平方和（SSE，**不除以段長**）。

    除以段長會讓成本與長度無關，DP 就退化成「段越少越好」（實測 penalty
    0.0005 時整窗只剩 2 段）。用 SSE 才會讓「越長、越偏離直線」越貴。
    """
    sxx, sxy, syy = _seg_stats(pfx, i, j)
    with np.errstate(divide="ignore", invalid="ignore"):
        sse = syy - np.where(sxx > _EPS, sxy * sxy / sxx, 0.0)
    return np.maximum(sse, 0.0)


def _slope(pfx, i: int, j: int) -> float:
    sxx, sxy, _ = _seg_stats(pfx, np.asarray(i), np.asarray(j))
    if float(sxx) <= _EPS:
        return 0.0
    return float(sxy / sxx)


def _label_of(pfx, i: int, j: int, min_move: float) -> int:
    move = _slope(pfx, i, j) * float(j - i)
    if move >= min_move:
        return 0  # up
    if move <= -min_move:
        return 1  # down
    return 2  # range


def _solve(pfx, total: int, min_len: int, penalty: float) -> list[tuple[int, int]]:
    """`[i, j]` 全區間 DP；回 `(i, j)` 清單（由前往後、鋪滿 [0, T)）。"""
    inf = float("inf")
    best = np.full(total + 1, inf, dtype=np.float64)
    best[0] = 0.0
    prev = np.full(total + 1, -1, dtype=np.int64)
    for j in range(min_len, total + 1):
        starts = np.arange(0, j - min_len + 1, dtype=np.int64)
        cost = best[starts] + _resid_cost(pfx, starts, np.full(starts.size, j - 1))
        k = int(np.argmin(cost))
        best[j] = float(cost[k]) + penalty
        prev[j] = int(starts[k])
    spans: list[tuple[int, int]] = []
    j = total
    while j > 0:
        i = int(prev[j])
        if i < 0:
            raise RuntimeError("fitseg DP 回溯失敗：找不到上一段的起點")
        spans.append((i, j - 1))
        j = i
    spans.reverse()
    return spans


def _merge_same(pfx, spans, min_move: float) -> list[tuple[int, int]]:
    """合併相鄰同標籤的段（`decode_segments()` 也保證相鄰標籤不同）。

    review #15：舊版最多跑 4 輪，長段合併後新相鄰面可能還是同標籤（4 輪不夠
    就留下相鄰同標籤）。改成跑到沒有變化為止（單調收斂，最多 len(spans) 輪）。
    """
    out = list(spans)
    while True:
        merged: list[tuple[int, int]] = []
        for span in out:
            if (
                merged
                and merged[-1][1] + 1 == span[0]
                and _label_of(pfx, *merged[-1], min_move) == _label_of(pfx, *span, min_move)
            ):
                merged[-1] = (merged[-1][0], span[1])
            else:
                merged.append(span)
        if merged == out:
            return out
        out = merged


def _repair_min_len(spans, min_len: int) -> list[tuple[int, int]]:
    """把短於 ``min_len`` 的段併進較短的鄰居（review #15）。

    ``_solve`` 本身保證 ``min_len``，但 ``decode_fused`` 的融合切點是 CNN 切點
    ∪ 擬合切點，融合後兩者可能相距很近，切出 1-2 天的碎段。這裡反覆把「最短
    且 < min_len 的段」併進相鄰較短的一段，直到沒有碎段或只剩一段。
    """
    out = list(spans)
    min_len = max(1, int(min_len))
    while len(out) > 1:
        short = [(j - i + 1, k) for k, (i, j) in enumerate(out) if j - i + 1 < min_len]
        if not short:
            break
        _length, k = min(short)
        if k == 0:
            other = 1
        elif k == len(out) - 1:
            other = k - 1
        else:
            left_len = out[k - 1][1] - out[k - 1][0]
            right_len = out[k + 1][1] - out[k + 1][0]
            other = k - 1 if left_len <= right_len else k + 1
        a, b = min(k, other), max(k, other)
        out[a : b + 1] = [(out[a][0], out[b][1])]
    return out


def _spans_fit(values, cfg: dict | None):
    params = _cfg(cfg)
    y = _as_values(values)
    total = y.size
    min_len = max(1, int(params["min_len"]))
    if total < min_len:
        return None, y, total, params, []
    pfx = _prefix(y)
    spans = _merge_same(pfx, _solve(pfx, total, min_len, float(params["penalty"])), float(params["min_move"]))
    return pfx, y, total, params, spans


def fit_positions(values, cfg: dict | None = None) -> list[int]:
    """只回內部切點位置（不含 0，也不含 T）。"""
    pfx, _y, _total, _params, spans = _spans_fit(values, cfg)
    if not spans:
        return []
    return [i for i, _ in spans][1:]


def _emit(pfx, spans, idx, min_move: float) -> list[tuple]:
    return [
        (pd.Timestamp(idx[i]), pd.Timestamp(idx[j]), _LABELS[_label_of(pfx, i, j, min_move)])
        for i, j in spans
    ]


def fit_segments(values, index, cfg: dict | None = None) -> list[tuple]:
    """完整分段：`[(Timestamp, Timestamp, label), …]`，鋪滿整個 index。"""
    idx = pd.DatetimeIndex(index)
    y = _as_values(values)
    if y.size != len(idx):
        raise ValueError(f"values 長度 {y.size} 與 index 長度 {len(idx)} 不一致")
    if y.size == 0:
        return []
    pfx, _y, _total, params, spans = _spans_fit(y, cfg)
    if not spans:  # 太短的窗口：整段一個標籤
        pfx = _prefix(y)
        spans = [(0, y.size - 1)]
        params = _cfg(cfg)
    return _emit(pfx, spans, idx, float(params["min_move"]))


def fuse_positions(positions, extra_positions, total: int, min_gap: int = 2) -> list[int]:
    """把 `extra_positions` 中「離 `positions` 都超過 `min_gap`」的點加入。"""
    base = sorted({int(p) for p in positions if 0 < int(p) < total})
    out = list(base)
    for p in sorted({int(p) for p in extra_positions if 0 < int(p) < total}):
        if not any(abs(p - q) <= min_gap for q in out):  # 對「已接受」的點也驗，避免叢集
            out.append(p)
    return sorted(out)


def decode_fused(values, index, cnn_segments, cfg: dict | None = None) -> list[tuple]:
    """融合 `decode_segments()` 的切點與擬合切點，回重新標籤後的段。

    切點 = CNN 切點 ∪ {擬合切點中離任何 CNN 切點 > `fuse_min_gap` 者}；
    標籤一律由融合後段落的擬合斜率決定（CNN 只提供切點位置）。
    """
    params = _cfg(cfg)
    y = _as_values(values)
    idx = pd.DatetimeIndex(index)
    total = y.size
    if total != len(idx):
        raise ValueError(f"values 長度 {total} 與 index 長度 {len(idx)} 不一致")
    if total == 0:
        return []
    pfx = _prefix(y)
    base_positions = []
    for seg in cnn_segments or []:
        pos = int(idx.searchsorted(pd.Timestamp(seg[0]), side="left"))
        if 0 < pos < total:
            base_positions.append(pos)
    merged = fuse_positions(base_positions, fit_positions(y, cfg), total, int(params["fuse_min_gap"]))
    bounds = [0] + merged + [total]
    spans = [(bounds[k], bounds[k + 1] - 1) for k in range(len(bounds) - 1)]
    # review #15：融合切點可能切出 1-2 天的碎段 → 先用 `[scale.main].min_len`
    # 修復，再合併同標籤（合併只會讓段變長，不會破壞 min_len）。
    spans = _repair_min_len(spans, int(params["min_len"]))
    spans = _merge_same(pfx, spans, float(params["min_move"]))
    return _emit(pfx, spans, idx, float(params["min_move"]))


def decode_fit(values, index, cfg: dict | None = None) -> list[tuple]:
    """`fit_segments` 的別名，語意上與 `decode_segments` 對稱。"""
    return fit_segments(values, index, cfg)
