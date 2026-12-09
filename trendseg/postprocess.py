"""趨勢段的後處理：邊界微調、長段補切、機率校正與自適應權重（純函式，無 I/O）。

`decode.py` 的 DP 是全域最優，但它的「最優」只相對於自己那個目標函式：
boundary 項被平滑掉之後，切點常偏 2–8 個交易日；長段則因為換段要付代價
（或 range 沒有下限、模型信心不足）而整段不切。這裡提供四個可獨立開啟的
後處理步驟，全部只動「已經合法的段清單」：

``refine_boundaries``
    對每個內部切點，在 `±band` 交易日內找 `boundary_probs` 的峰值，把切點
    移過去（仍須滿足段長與相鄰標籤不同的規則）。修「切點偏移」。
``split_long_segments``
    對長段在 `boundary_probs` 的區域極大處補一刀，兩半標籤由
    `direction_probs` 在該段的平均決定。修「該切沒切」。
``merge_short_segments``
    把交易日數小於 `min_span` 的短段併入較長的鄰段（標籤取吸收方）。修「多切」：
    邊界頭修好後仍會吐出 1–5 日的 range 碎片，它們幾乎都是噪聲，但每個碎片
    都在 F1 上算一次假邊界。
``calibrate_boundary_probs``
    對邊界機率做 temperature scaling（logit / T 後再 sigmoid）。T>1 較平滑、
    T<1 較尖。只做單調變換，排序不變。
``adaptive_boundary_weight``
    在 grid 上逐一解碼，選「段數最接近目標段密度」的 boundary_weight。

座標約定（與 `decode.py` / `eval.py` 一致）
-------------------------------------------
* 一切以**交易日位置**（`index` 的 0..T-1）計算，不用日曆天。
* `boundary_probs` 長度是 `T-1`：索引 `b` 代表「第 b 天與第 b+1 天之間」，
  也就是**新段的起點是 `b+1`**。
* `segments` 是 `[(start, end, label), …]`，`label` 只能是 `up`/`down`/`range`，
  含頭含尾；本模組輸出仍保證相鄰段標籤不同、日期連續（鋪滿輸入涵蓋的範圍）。

所有函式遇到空的 / 單段的輸入都回合理值，不拋錯；唯一會拋 `ValueError` 的是
**明顯的長度不符**（`boundary_probs` 不是 `T-1`、`direction_probs` 不是 `T` 列）
與未知標籤——那兩種是呼叫端的錯，靜默吃掉只會讓分數莫名變差。
"""

from __future__ import annotations

import copy
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .dataio import cfg_get
from .decode import (
    IDX_DOWN,
    IDX_RANGE,
    IDX_UP,
    LABEL_ORDER,
    _boundary_weight,
    _coerce_probs,
    _min_len,
    decode_segments,
    labels_from_segments,
)
from .eval import boundary_positions, match_boundaries

__all__ = [
    "DEFAULT_ADAPTIVE_GRID",
    "refine_boundaries",
    "split_long_segments",
    "calibrate_boundary_probs",
    "adaptive_boundary_weight",
    "segment_iou",
    "boundary_error_stats",
    "decode_with_postprocess",
]

# --------------------------------------------------------------------------- #
# 預設值（config.toml 沒有的鍵一律走這裡；[decode] 段有同名鍵時以 config 為準）
# --------------------------------------------------------------------------- #
_DEFAULT_REFINE_BAND = 3
_DEFAULT_SPLIT_MIN_SPAN = 60
_DEFAULT_SPLIT_PROB_QUANTILE = 0.90
#: adaptive_boundary_weight 的目標段密度（每 100 個交易日幾段）。
#: 以 2026-12-09 的 train 切分實測：102 窗 / 51,631 交易日 / 2,236 段 = 4.331。
#: （任務規格曾舉例 6.0；實測值明顯較低，這裡採實測值，可由 config 覆寫。）
_DEFAULT_PRIOR_SEGMENTS_PER_100 = 4.33
#: adaptive 的 boundary_weight 掃描格點（0.05..0.50）。
DEFAULT_ADAPTIVE_GRID = tuple(round(0.05 * k, 2) for k in range(1, 11))

#: sigmoid / logit 的夾擠範圍：0 與 1 會讓 log 變 -inf，先夾掉。
_PROB_EPS = 1e-6

_VALID_LABELS = (IDX_UP, IDX_DOWN, IDX_RANGE)


# --------------------------------------------------------------------------- #
# 設定
# --------------------------------------------------------------------------- #
def _refine_band(cfg: dict | None) -> int:
    """切點微調的半徑（`[decode].refine_band`，預設 3 交易日；至少 0）。"""
    try:
        value = int(
            cfg_get(cfg, "decode", "refine_band", default=_DEFAULT_REFINE_BAND)
        )
    except (TypeError, ValueError):
        value = _DEFAULT_REFINE_BAND
    return max(0, value)


def _split_min_span(cfg: dict | None) -> int:
    """補切的最小段長門檻（`[decode].split_min_span`，預設 60）。"""
    try:
        value = int(
            cfg_get(cfg, "decode", "split_min_span", default=_DEFAULT_SPLIT_MIN_SPAN)
        )
    except (TypeError, ValueError):
        value = _DEFAULT_SPLIT_MIN_SPAN
    return max(1, value)


def _split_prob_quantile(cfg: dict | None) -> float:
    """補切的分位數門檻（`[decode].split_prob_quantile`，預設 0.90）。"""
    try:
        value = float(
            cfg_get(
                cfg,
                "decode",
                "split_prob_quantile",
                default=_DEFAULT_SPLIT_PROB_QUANTILE,
            )
        )
    except (TypeError, ValueError):
        value = _DEFAULT_SPLIT_PROB_QUANTILE
    if not np.isfinite(value):
        value = _DEFAULT_SPLIT_PROB_QUANTILE
    return float(min(max(value, 0.0), 1.0))


def _prior_density(cfg: dict | None) -> float:
    """自適應段密度（`[decode].prior_segments_per_100`，預設 4.33 段/100 日）。"""
    try:
        value = float(
            cfg_get(
                cfg,
                "decode",
                "prior_segments_per_100",
                default=_DEFAULT_PRIOR_SEGMENTS_PER_100,
            )
        )
    except (TypeError, ValueError):
        value = _DEFAULT_PRIOR_SEGMENTS_PER_100
    if not np.isfinite(value):
        value = _DEFAULT_PRIOR_SEGMENTS_PER_100
    return max(float(value), 0.0)


def _grid(cfg: dict | None) -> tuple[float, ...]:
    """adaptive 的掃描格點（`[decode].adaptive_grid` 可覆寫，預設 0.05..0.50）。"""
    raw = cfg_get(cfg, "decode", "adaptive_grid", default=None)
    if isinstance(raw, (list, tuple)) and raw:
        try:
            vals = tuple(float(v) for v in raw if float(v) > 0.0)
        except (TypeError, ValueError):
            vals = ()
        if vals:
            return vals
    return DEFAULT_ADAPTIVE_GRID


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _as_index(index) -> pd.DatetimeIndex:
    """轉成 `DatetimeIndex`（已是同型別就不複製）。"""
    return index if isinstance(index, pd.DatetimeIndex) else pd.DatetimeIndex(index)


def _coerce_bnd(boundary_probs, total: int):
    """把 boundary_probs 整理成 `(T-1,) float64`；None 原樣回 None。

    長度不符丟 `ValueError`（這是呼叫端接錯線，靜默補值會讓切點全錯）。
    """
    if boundary_probs is None:
        return None
    arr = np.asarray(boundary_probs, dtype=np.float64).reshape(-1)
    if total > 0 and arr.size != total - 1:
        raise ValueError(
            f"boundary_probs 長度應為 T-1={total - 1}，實際 {arr.size}"
        )
    arr = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0)


def _runs_from_segments(segments, idx: pd.DatetimeIndex) -> list[list[int]]:
    """段清單 → 位置區間 `[[lo, hi, label_idx], …]`（RLE，含無標籤的洞）。

    對齊規則完全沿用 `decode.labels_from_segments`（起點取第一個 >= 該日、
    迄點取最後一個 <= 該日），所以後處理看到的位置與解碼/評估是同一套。
    洞（沒有任何段覆蓋的日子）會變成一條 `label_idx = 3` 的區間，後續步驟
    不碰它；相鄰同標籤自動併成一條。
    """
    labels = np.asarray(labels_from_segments(segments, idx), dtype=np.int64)
    if labels.size == 0:
        return []
    runs: list[list[int]] = []
    start = 0
    for pos in range(1, labels.size):
        if int(labels[pos]) != int(labels[pos - 1]):
            runs.append([start, pos - 1, int(labels[pos - 1])])
            start = pos
    runs.append([start, labels.size - 1, int(labels[-1])])
    return runs


def _segments_from_runs(
    runs: Iterable[Sequence[int]], idx: pd.DatetimeIndex
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """位置區間 → 段清單；`label_idx == 3` 的洞直接略過（保持原本的空隙）。"""
    out: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for lo, hi, lab in runs:
        if int(lab) not in _VALID_LABELS:
            continue
        out.append((pd.Timestamp(idx[int(lo)]), pd.Timestamp(idx[int(hi)]), LABEL_ORDER[int(lab)]))
    return out


def _dirp(direction_probs, total: int) -> np.ndarray:
    """方向機率 → `(T, 3) float64`；沿用 `decode._coerce_probs`（含欄位名支援）。"""
    arr = np.asarray(_coerce_probs(direction_probs, total), dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- #
# 1. 切點微調
# --------------------------------------------------------------------------- #
def _refine_runs(
    runs: list[list[int]], bp: np.ndarray, total: int, min_len: int, band: int
) -> tuple[list[list[int]], int]:
    """`refine_boundaries` 的位置版；回 `(runs, 實際移動的切點數)`。

    由左到右逐個內部切點處理，每次移動都即時寫回 `runs`，所以右邊的切點
    看到的是「左邊已經搬好」的段長——不會出現兩個切點各自合法、合起來卻
    把中間那段壓到 < min_len 的情況。
    """
    moved = 0
    if len(runs) < 2:
        return runs, 0
    for k in range(len(runs) - 1):
        left, right = runs[k], runs[k + 1]
        # 洞（label 3）旁邊沒有「切點」可言
        if int(left[2]) not in _VALID_LABELS or int(right[2]) not in _VALID_LABELS:
            continue
        if int(right[0]) != int(left[1]) + 1:  # 中間有洞
            continue
        cur = int(right[0])  # 目前的新段起點
        min_left = 1 if int(left[2]) == IDX_RANGE else min_len
        min_right = 1 if int(right[2]) == IDX_RANGE else min_len
        # 新起點 s 的可行範圍：左段夠長、右段夠長、在 ±band 內、b=s-1 落在 [0, T-2]
        lo = max(int(left[0]) + min_left, cur - band, 1)
        hi = min(int(right[1]) - min_right + 1, cur + band, total - 1)
        if lo > hi:
            continue  # 一動就違法：保持原樣
        b_lo, b_hi = lo - 1, hi - 1
        window = bp[b_lo : b_hi + 1]
        if window.size == 0:
            continue
        peak = float(window.max())
        cands = np.flatnonzero(window >= peak - 1e-12)
        # 同分時挑最靠近原切點的（避免無意義的搬家）
        dist = np.abs((cands + b_lo) - (cur - 1))
        pick = int(cands[int(np.argmin(dist))])
        new_start = b_lo + pick + 1
        if new_start == cur:
            continue
        runs[k] = [int(left[0]), new_start - 1, int(left[2])]
        runs[k + 1] = [new_start, int(right[1]), int(right[2])]
        moved += 1
    return runs, moved


def refine_boundaries(
    segments,
    index,
    boundary_probs,
    cfg: dict | None = None,
    band: int | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """把每個內部切點移到 `±band` 交易日內 boundary_probs 的峰值位置。

    對每個內部切點（段 k 與段 k+1 的接縫，位置 `s = 段 k+1 的起點`）：
    在 `s ± band` 之內、且**不破壞合法性**的新起點裡，挑 `boundary_probs`
    最大的那個；索引 `b` 代表「b 與 b+1 之間」，所以新起點是 `b+1`。
    同分時挑最靠近原切點的。

    「合法」= 每段 ≥ 1 日、up/down 段 ≥ `[scale.main].min_len`、相鄰段標籤
    不同、日期連續。逐個切點由左到右處理，任一移動若會讓某段非法就維持原樣
    （不拋錯，也不偷偷縮短段長）。

    Parameters
    ----------
    segments
        `[(start, end, label), …]`，通常是 `decode_segments()` 的輸出。
    index
        該窗口的交易日 `DatetimeIndex`。
    boundary_probs
        `(T-1,)` 的「這裡是切點」機率；`None` 或不足 2 段時原樣回傳。
    cfg
        config dict；`band` 走 `[decode].refine_band`（預設 3），段長走
        `[scale.main].min_len`（預設 10）。
    band
        覆寫 `[decode].refine_band`（`None`＝照 config）。

    Returns
    -------
    list[tuple[Timestamp, Timestamp, str]]
        新的段清單；沒有移動時等於輸入（但已依 index 正規化）。
    """
    idx = _as_index(index)
    total = len(idx)
    segs = list(segments or [])
    bp = _coerce_bnd(boundary_probs, total)
    if total == 0 or bp is None or len(segs) < 2:
        return segs
    runs = _runs_from_segments(segs, idx)
    if len(runs) < 2:
        return _segments_from_runs(runs, idx)
    radius = _refine_band(cfg) if band is None else max(0, int(band))
    out, _moved = _refine_runs(runs, bp, total, _min_len(cfg), radius)
    return _segments_from_runs(out, idx)


# --------------------------------------------------------------------------- #
# 2. 長段補切
# --------------------------------------------------------------------------- #
def _split_runs(
    runs: list[list[int]],
    dirp: np.ndarray,
    bp: np.ndarray,
    min_len: int,
    min_span: int,
    quantile: float,
) -> tuple[list[list[int]], int]:
    """`split_long_segments` 的位置版；回 `(runs, 實際補切數)`（每段最多一刀）。"""
    if not runs:
        return runs, 0
    threshold = float(np.quantile(bp, quantile)) if bp.size else 1.0
    margin = max(1, int(min_len))
    out: list[list[int]] = []
    n_split = 0
    for k, (lo, hi, lab) in enumerate(runs):
        lo, hi, lab = int(lo), int(hi), int(lab)
        span = hi - lo + 1
        if lab not in _VALID_LABELS or span <= min_span:
            out.append([lo, hi, lab])
            continue
        # 新段起點 s 的候選 ↔ b = s-1；兩半都至少 margin 日
        b_lo, b_hi = lo + margin - 1, hi - margin
        if b_lo > b_hi:
            out.append([lo, hi, lab])
            continue
        window = bp[b_lo : b_hi + 1]
        peak_rel = int(np.argmax(window))
        if float(window[peak_rel]) < threshold:
            out.append([lo, hi, lab])
            continue
        cut = b_lo + peak_rel  # boundary 索引；右半從 cut+1 開始
        left_lab = int(np.argmax(dirp[lo : cut + 1].mean(axis=0)))
        right_lab = int(np.argmax(dirp[cut + 1 : hi + 1].mean(axis=0)))
        if left_lab == right_lab:
            out.append([lo, hi, lab])
            continue
        if out and out[-1][1] + 1 == lo and int(out[-1][2]) == left_lab:
            out.append([lo, hi, lab])  # 左半會和前一塊同標籤 → 這刀不能切
            continue
        if k + 1 < len(runs) and int(runs[k + 1][0]) == hi + 1 and int(runs[k + 1][2]) == right_lab:
            out.append([lo, hi, lab])  # 右半會和後一塊同標籤 → 這刀不能切
            continue
        out.append([lo, cut, left_lab])
        out.append([cut + 1, hi, right_lab])
        n_split += 1
    return out, n_split


def split_long_segments(
    segments,
    index,
    direction_probs,
    boundary_probs,
    cfg: dict | None = None,
    min_span: int | None = None,
    prob_quantile: float | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """對過長的段，在 boundary_probs 的區域極大處補一刀。

    只處理長度 **> min_span** 的段（`[decode].split_min_span`，預設 60）。
    切點候選避開兩端 `max(1, min_len)` 個交易日；候選中取
    `boundary_probs` 最大的邊，且該值必須 ≥ 整個窗口 boundary_probs 的
    `prob_quantile` 分位數（預設 0.90）。兩半的標籤各自用
    `direction_probs` 在該範圍的平均取 argmax。

    放棄條件（維持原樣）：兩半同標籤、左半與前一塊同標籤、右半與後一塊
    同標籤（都會製造「相鄰同標籤」的非法段）、或找不到夠高的切點。
    每段一次只補一刀。

    Parameters
    ----------
    segments, index
        同 `refine_boundaries`。
    direction_probs
        `(T, 3)` 或 DataFrame；用來決定兩半的標籤。`None` 時原樣回傳。
    boundary_probs
        `(T-1,)` 切點機率；`None` 時原樣回傳（沒有依據就不亂切）。
    cfg
        config dict；`min_span` / `prob_quantile` 可由參數覆寫。
    min_span, prob_quantile
        覆寫 `[decode].split_min_span` / `[decode].split_prob_quantile`。

    Returns
    -------
    list[tuple[Timestamp, Timestamp, str]]
    """
    idx = _as_index(index)
    total = len(idx)
    segs = list(segments or [])
    bp = _coerce_bnd(boundary_probs, total)
    if total == 0 or bp is None or not segs or direction_probs is None:
        return segs
    runs = _runs_from_segments(segs, idx)
    if not runs:
        return segs
    dirp = _dirp(direction_probs, total)
    min_len = _min_len(cfg)
    span_limit = _split_min_span(cfg) if min_span is None else max(1, int(min_span))
    q = _split_prob_quantile(cfg) if prob_quantile is None else float(prob_quantile)
    q = float(min(max(q, 0.0), 1.0))
    out, _n = _split_runs(runs, dirp, bp, min_len, span_limit, q)
    return _segments_from_runs(out, idx)


# --------------------------------------------------------------------------- #
# 3. 邊界機率校正
# --------------------------------------------------------------------------- #
def _sigmoid(z: np.ndarray) -> np.ndarray:
    """數值穩定的 sigmoid（避免 exp 溢位警告）。"""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def calibrate_boundary_probs(boundary_probs, temperature) -> np.ndarray:
    """邊界機率的 temperature scaling：`p' = sigmoid(logit(clip(p)) / T)`。

    T > 1 → 往 0.5 壓（較平滑、DP 的 boundary 項更弱）；T < 1 → 往兩端拉
    （較尖、切點更果斷）。這是**嚴格單調**變換，所以排序與局部極大位置不變，
    只改變 DP 裡 boundary 項與方向項的相對強度。`T=1` 等於原值（但仍會夾到
    `[1e-6, 1-1e-6]`，回傳的是新陣列）。

    Parameters
    ----------
    boundary_probs
        `(T-1,)`（或任意形狀，會被攤平）。
    temperature
        `None` → 只做夾擠（等於 T=1）；必須是 > 0 的有限數，否則 `ValueError`。

    Returns
    -------
    np.ndarray
        `float64`，與輸入同長度、值域在 `(0, 1)`。
    """
    arr = np.asarray(boundary_probs, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr.astype(np.float64)
    arr = np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0)
    p = np.clip(arr, _PROB_EPS, 1.0 - _PROB_EPS)
    if temperature is None:
        return p
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature 必須是 > 0 的有限數，收到 {temperature!r}")
    logit = np.log(p) - np.log1p(-p)
    return _sigmoid(logit / t)


# --------------------------------------------------------------------------- #
# 4. 自適應 boundary weight
# --------------------------------------------------------------------------- #
def adaptive_boundary_weight(
    direction_probs,
    boundary_probs,
    index,
    cfg: dict | None = None,
    *,
    target_segments_per_100: float | None = None,
    grid=None,
) -> tuple[float, list[tuple[pd.Timestamp, pd.Timestamp, str]]]:
    """掃 boundary_weight 的格點，選「段數最接近目標段密度」的那個。

    目標段數 = `target_segments_per_100 × T / 100`。`target_segments_per_100`
    沒給就用 `[decode].prior_segments_per_100`（預設 4.33，實測 train gold
    密度）。每個格點都真的跑一次 `decode_segments`（含 boundary 項），不是
    用段數公式猜。同分（距離相同）時挑較小的 bw——比較保守，不會為了湊段數
    硬加切點。

    Parameters
    ----------
    direction_probs, boundary_probs, index
        同 `decode_segments`；`boundary_probs` 會先經 `_coerce_bnd` 驗長度。
    cfg
        config dict；讀 `[scale.main].min_len`、`[decode].switch_penalty`、
        `[decode].range_stay_bonus`，以及上面兩個後處理鍵。
    target_segments_per_100
        覆寫目標密度（段／100 交易日）。
    grid
        覆寫掃描格點（可迭代的 float）；預設 `DEFAULT_ADAPTIVE_GRID`。

    Returns
    -------
    (float, list[segment])
        `(最佳 boundary_weight, 該權重下解出的段)`；`T=0` 時回
        `(config 的 boundary_weight, [])`。
    """
    idx = _as_index(index)
    total = len(idx)
    base_bw = float(_boundary_weight(cfg))
    if total == 0:
        return base_bw, []
    bp = _coerce_bnd(boundary_probs, total)
    density = (
        _prior_density(cfg)
        if target_segments_per_100 is None
        else max(0.0, float(target_segments_per_100))
    )
    target = density * total / 100.0
    candidates = tuple(float(g) for g in grid) if grid is not None else _grid(cfg)

    best_key: tuple[float, float] | None = None
    best_bw = base_bw
    best_segs: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for bw in candidates:
        if not np.isfinite(bw) or bw < 0.0:
            continue
        cfg_bw = copy.deepcopy(cfg or {})
        cfg_bw.setdefault("decode", {})["boundary_weight"] = float(bw)
        segs = decode_segments(direction_probs, idx, cfg_bw, bp)
        key = (round(abs(len(segs) - target), 9), float(bw))
        if best_key is None or key < best_key:
            best_key, best_bw, best_segs = key, float(bw), segs
    if best_key is None:  # grid 全部無效：退回 config 的值
        return base_bw, decode_segments(direction_probs, idx, cfg, bp)
    return best_bw, best_segs


# --------------------------------------------------------------------------- #
# 5. 段級 IoU
# --------------------------------------------------------------------------- #
def segment_iou(pred_segments, gold_segments, index) -> float:
    """逐標籤的逐日 IoU 平均（up / down / range 三類）。

    定義：把兩邊的段各自展開成逐日標籤，對每個標籤 c::

        IoU_c = |{pred == c} ∩ {gold == c}| / |{pred == c} ∪ {gold == c}|

    然後對「聯集非空」的標籤取算術平均。聯集為空的標籤（兩邊都沒有這一類）
    不列入平均——把它算成 1.0 會讓「全 range 的金標 vs 全 range 的預測」這種
    平凡情形虛高；三個標籤的聯集都空（`T=0` 或兩邊都沒有段）時回 `0.0`。

    與邊界 F1 互補：F1 只看切點在不在容差內，IoU 看**整段區間重疊多少**，
    對「切點差 2 天」與「整段漏切」給出不同的懲罰。

    Parameters
    ----------
    pred_segments, gold_segments
        段清單（可為空）。
    index
        該窗口交易日 `DatetimeIndex`。

    Returns
    -------
    float
        `0.0`–`1.0`。
    """
    idx = _as_index(index)
    total = len(idx)
    if total == 0:
        return 0.0
    pred = np.asarray(labels_from_segments(pred_segments or [], idx), dtype=np.int64)
    gold = np.asarray(labels_from_segments(gold_segments or [], idx), dtype=np.int64)
    scores: list[float] = []
    for code in _VALID_LABELS:
        p = pred == code
        g = gold == code
        union = int(np.sum(p | g))
        if union == 0:
            continue
        scores.append(float(np.sum(p & g)) / float(union))
    return float(np.mean(scores)) if scores else 0.0


# --------------------------------------------------------------------------- #
# 6. 邊界誤差統計
# --------------------------------------------------------------------------- #
def boundary_error_stats(
    pred_segments, gold_segments, index, tol_days: int = 5
) -> dict:
    """配對後的邊界距離統計（正 = 預測偏晚）。

    用 `eval.match_boundaries` 做一對一貪婪配對（`|pred - gold| <= tol_days`
    才算命中），把命中對的距離拿來算中位數 / 平均 / p90 / 帶號中位數。
    沒命中的邊界不進距離統計（那是 P/R 的事），所以 `n_matched` 一定要跟
    `median_abs_days` 一起看。

    Parameters
    ----------
    pred_segments, gold_segments
        段清單。
    index
        該窗口交易日 `DatetimeIndex`。
    tol_days
        配對容差（交易日位置），預設 5。

    Returns
    -------
    dict
        `n_matched` / `n_pred` / `n_gold` / `tol_days` /
        `median_abs_days` / `mean_abs_days` / `p90_abs_days` / `signed_median`。
        沒有任何配對時四個統計量都是 `None`（不是 0——「沒有樣本」與
        「誤差 0」是不同的事）。
    """
    idx = _as_index(index)
    tol = max(int(tol_days), 0)
    pred_pos = boundary_positions(pred_segments or [], idx) if len(idx) else np.array([], dtype=np.int64)
    gold_pos = boundary_positions(gold_segments or [], idx) if len(idx) else np.array([], dtype=np.int64)
    matches = match_boundaries(pred_pos, gold_pos, tol)
    dists = np.asarray([int(m["dist"]) for m in matches], dtype=np.float64)
    signed = np.asarray(
        [int(m["pred"]) - int(m["gold"]) for m in matches], dtype=np.float64
    )
    out: dict = {
        "n_matched": int(len(matches)),
        "n_pred": int(len(pred_pos)),
        "n_gold": int(len(gold_pos)),
        "tol_days": tol,
    }
    if dists.size:
        out["median_abs_days"] = float(np.median(dists))
        out["mean_abs_days"] = float(np.mean(dists))
        out["p90_abs_days"] = float(np.percentile(dists, 90))
        out["signed_median"] = float(np.median(signed))
    else:
        out["median_abs_days"] = None
        out["mean_abs_days"] = None
        out["p90_abs_days"] = None
        out["signed_median"] = None
    return out


def merge_short_segments(
    segments, index, min_span: int = 5
) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """把短於 ``min_span`` 個交易日的段併入較長的鄰段。

    做法：重複挑出目前最短的違規段，與左右鄰段中較長者合併，標籤取吸收方；
    直到沒有違規段或只剩一段，最後再把相鄰同標籤的段併成一條。

    「相鄰標籤不同」不能只靠「標籤取吸收方」維持：短段若夾在**兩個同標籤**
    的鄰段之間（例如 up–range(3 日)–up），併入右邊 up 之後左邊仍是一個 up，
    會出現兩個相鄰同標籤的段。2026-12-09 把 `min_len` 由 10 放寬到 5、
    `merge_short_span=5` 開始真的頻繁觸發後，這條路徑在假模型測試裡被抓到
    （見 `tests/test_postprocess.py` 的相鄰合併案例）；修法是最後做一次
    「相鄰同標籤合併」，段的日期仍連續鋪滿輸入。

    Parameters
    ----------
    segments
        `[(start, end, label), …]`，含頭含尾、依時間排序。
    index
        交易日的 `DatetimeIndex`（段長以位置數計算）。
    min_span
        最短交易日數；`<=1` 等於不做事。

    Returns
    -------
    list[tuple[pd.Timestamp, pd.Timestamp, str]]
        新的段清單（不改動輸入）。空輸入或單段輸入原樣回傳。
    """
    segs = [(pd.Timestamp(s), pd.Timestamp(e), str(lab)) for s, e, lab in (segments or [])]
    limit = int(min_span)
    if limit <= 1 or len(segs) <= 1:
        return segs
    idx = _as_index(index)
    if len(idx) == 0:
        return segs

    def _span(start, end) -> int:
        p0 = int(idx.searchsorted(start))
        p1 = int(idx.searchsorted(end, side="right"))
        return p1 - p0

    while len(segs) > 1:
        spans = [_span(s, e) for s, e, _ in segs]
        bad = [i for i, n in enumerate(spans) if n < limit]
        if not bad:
            break
        i = min(bad, key=lambda k: spans[k])
        neigh = [c for c in (i - 1, i + 1) if 0 <= c < len(segs)]
        j = max(neigh, key=lambda c: spans[c])
        lo, hi = min(i, j), max(i, j)
        segs[lo : hi + 1] = [(segs[lo][0], segs[hi][1], segs[j][2])]

    # 相鄰同標籤合併：短段夾在兩個同標籤鄰段之間時，上面只會併掉一邊。
    merged: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    for seg in segs:
        if merged and merged[-1][2] == seg[2]:
            merged[-1] = (merged[-1][0], seg[1], seg[2])
        else:
            merged.append(seg)
    return merged


# --------------------------------------------------------------------------- #
# 7. 串接
# --------------------------------------------------------------------------- #
def decode_with_postprocess(
    direction_probs,
    index,
    cfg: dict | None = None,
    boundary_probs=None,
    *,
    refine: bool = True,
    split: bool = True,
    adaptive: bool = False,
    temperature: float | None = None,
) -> dict:
    """完整流程：校正 → 解碼 → 微調 → 補切（adaptive 時對整條鏈掃 bw）。

    Parameters
    ----------
    direction_probs, index, cfg, boundary_probs
        同 `decode_segments`。
    refine
        是否跑 `refine_boundaries`（半徑 `[decode].refine_band`）。
    split
        是否跑 `split_long_segments`（`[decode].split_min_span` /
        `[decode].split_prob_quantile`）。
    adaptive
        `True` 時在 `DEFAULT_ADAPTIVE_GRID`（或 `[decode].adaptive_grid`）上
        掃 boundary_weight，**每個格點都跑完整的 refine+split 鏈**，選最終
        段數最接近 `[decode].prior_segments_per_100 × T / 100` 的；`False`
        時用 `[decode].boundary_weight`。
    temperature
        給了就先用 `calibrate_boundary_probs` 校正 boundary_probs（`None`＝
        不校正）。沒有 boundary_probs 時忽略並在 `notes` 說明。

    Returns
    -------
    dict
        `{"segments", "boundary_weight", "calibration_temperature",
        "n_refined", "n_split", "notes"}`。
        `n_refined` 是實際被搬動的切點數、`n_split` 是實際補的刀數（不是
        「嘗試次數」）；`notes` 是給人看的中文說明清單。
    """
    idx = _as_index(index)
    total = len(idx)
    base_bw = float(_boundary_weight(cfg))
    notes: list[str] = []
    if total == 0:
        return {
            "segments": [],
            "boundary_weight": base_bw,
            "calibration_temperature": None if temperature is None else float(temperature),
            "n_refined": 0,
            "n_split": 0,
            "notes": ["index 為空：沒有可解碼的交易日"],
        }

    bp = _coerce_bnd(boundary_probs, total)
    applied_temp: float | None = None
    if temperature is not None:
        if bp is None:
            notes.append("指定了 temperature 但沒有 boundary_probs，略過校正")
        else:
            bp = calibrate_boundary_probs(bp, float(temperature))
            applied_temp = float(temperature)
            notes.append(f"boundary_probs 以 temperature={applied_temp:g} 校正")

    min_len = _min_len(cfg)
    band = _refine_band(cfg)
    min_span = _split_min_span(cfg)
    quantile = _split_prob_quantile(cfg)

    def _chain(bw: float):
        cfg_bw = copy.deepcopy(cfg or {})
        cfg_bw.setdefault("decode", {})["boundary_weight"] = float(bw)
        segs = decode_segments(direction_probs, idx, cfg_bw, bp)
        n_ref = 0
        n_spl = 0
        if refine:
            runs = _runs_from_segments(segs, idx)
            if len(runs) >= 2 and bp is not None:
                runs, n_ref = _refine_runs(runs, bp, total, min_len, band)
                segs = _segments_from_runs(runs, idx)
        if split:
            runs = _runs_from_segments(segs, idx)
            if runs and bp is not None:
                dirp = _dirp(direction_probs, total)
                runs, n_spl = _split_runs(runs, dirp, bp, min_len, min_span, quantile)
                segs = _segments_from_runs(runs, idx)
        return segs, n_ref, n_spl

    if adaptive:
        density = _prior_density(cfg)
        target = density * total / 100.0
        grid = _grid(cfg)
        best_key: tuple[float, float] | None = None
        bw_used = base_bw
        segs: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
        n_ref = n_spl = 0
        for bw in grid:
            cand_segs, cand_ref, cand_spl = _chain(float(bw))
            key = (round(abs(len(cand_segs) - target), 9), float(bw))
            if best_key is None or key < best_key:
                best_key = key
                bw_used = float(bw)
                segs, n_ref, n_spl = cand_segs, cand_ref, cand_spl
        if best_key is None:
            notes.append("adaptive grid 全部無效，改用 config 的 boundary_weight")
            bw_used = base_bw
            segs, n_ref, n_spl = _chain(bw_used)
        notes.append(
            f"adaptive：掃 {len(grid)} 個 bw、目標段數 {target:.2f}"
            f"（密度 {density:.2f}/100 日）→ bw={bw_used:.2f}、實際 {len(segs)} 段"
        )
    else:
        bw_used = base_bw
        segs, n_ref, n_spl = _chain(bw_used)

    if refine:
        notes.append(f"refine：band={band}、移動 {n_ref} 個切點")
    if split:
        notes.append(
            f"split：min_span={min_span}、quantile={quantile:.2f}、補 {n_spl} 刀"
        )
    return {
        "segments": segs,
        "boundary_weight": float(bw_used),
        "calibration_temperature": applied_temp,
        "n_refined": int(n_ref),
        "n_split": int(n_spl),
        "notes": notes,
    }
