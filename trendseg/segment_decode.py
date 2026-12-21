# -*- coding: utf-8 -*-
"""股票方案 A：混合 DP 拼段解碼（段分類器 + 邊界頭 + 長度/段數先驗 + refine）。

獨立於統一 `decode.py`；所有參數讀 `[stock_decode]`、`[scale.main]`、`[segment_model]`。
"""
from __future__ import annotations

import numpy as np

from . import segment_features as SF
from .dataio import cfg_get

DIR_LABELS = ("up", "down", "range")
MIN_LEN_DEFAULT = 5


def _min_len(cfg: dict | None) -> int:
    main_scale = cfg_get(cfg, "scale", "main", default={})
    if isinstance(main_scale, dict):
        return max(int(main_scale.get("min_len", MIN_LEN_DEFAULT)), 1)
    return MIN_LEN_DEFAULT


def _get(cfg: dict | None, key: str, default):
    value = cfg_get(cfg, "stock_decode", key, default=default)
    return default if value is None else value


def normalize_boundary_probs(boundary_probs, cfg: dict | None = None) -> np.ndarray:
    """依 `[stock_decode].boundary_norm` 轉換邊界機率（none / percentile）。"""
    arr = np.clip(np.asarray(boundary_probs, dtype=np.float64).ravel(), 0.0, 1.0)
    mode = str(_get(cfg, "boundary_norm", "percentile")).strip().lower()
    if mode in ("", "none", "off", "raw"):
        return arr
    if mode != "percentile":
        raise ValueError(f"[stock_decode].boundary_norm 只接受 none/percentile，收到 {mode!r}")
    low = float(_get(cfg, "boundary_norm_low", 70))
    high = float(_get(cfg, "boundary_norm_high", 95))
    min_span = float(_get(cfg, "boundary_norm_min_span", 0.001))
    if not (0.0 <= low < high <= 100.0):
        raise ValueError(f"boundary_norm_low/high 必須 0 <= low < high <= 100，收到 {low}/{high}")
    if arr.size == 0:
        return arr.copy()
    q_lo, q_hi = np.percentile(arr, [low, high])
    span = float(q_hi - q_lo)
    if not np.isfinite(span) or span <= 0.0 or span < min_span:
        return np.zeros_like(arr)
    return np.clip((arr - q_lo) / span, 0.0, 1.0)


def _zigzag_positions(log_nav, threshold: float) -> set[int]:
    """反轉擺動（rev(threshold)）樞紐位置；threshold 為 log 淨值變動幅度。"""
    x = np.asarray(log_nav, dtype=np.float64).ravel()
    n = int(x.size)
    if n < 3 or threshold <= 0.0:
        return set()
    pivots: set[int] = set()
    ext_idx = 0
    ext_val = float(x[0])
    direction = 0
    for i in range(1, n):
        v = float(x[i])
        if direction == 0:
            if v - ext_val >= threshold:
                direction, ext_idx, ext_val = 1, i, v
            elif ext_val - v >= threshold:
                direction, ext_idx, ext_val = -1, i, v
        elif direction == 1:
            if v > ext_val:
                ext_idx, ext_val = i, v
            elif ext_val - v >= threshold:
                if 0 < ext_idx < n - 1:
                    pivots.add(ext_idx)
                direction, ext_idx, ext_val = -1, i, v
        else:
            if v < ext_val:
                ext_idx, ext_val = i, v
            elif v - ext_val >= threshold:
                if 0 < ext_idx < n - 1:
                    pivots.add(ext_idx)
                direction, ext_idx, ext_val = 1, i, v
    return pivots


def _extrema_positions(log_nav, window: int) -> set[int]:
    """±window 視窗內的局部極值位置（端點除外）。"""
    x = np.asarray(log_nav, dtype=np.float64).ravel()
    n = int(x.size)
    w = int(window)
    if w < 1 or n < 2 * w + 1:
        return set()
    out: set[int] = set()
    for i in range(w, n - w):
        seg = x[i - w : i + w + 1]
        if x[i] == seg.max() or x[i] == seg.min():
            out.add(i)
    return out


def candidate_positions(
    boundary_raw,
    n_days: int,
    cfg: dict | None = None,
    extra_positions=None,
    log_nav=None,
) -> list[int]:
    """由邊界頭原始機率挑候選切點（含 0 與 T，排序）；extra_positions 可併入其他模型切點。

    `[stock_decode]` 的 `candidate_zigzag_threshold`、`candidate_extrema_window` 可額外
    併入規則候選位置（預設 0 = 關閉，需提供 log_nav）。
    """
    T = int(n_days)
    if T <= 1:
        return [0, T]
    scores = np.clip(np.asarray(boundary_raw, dtype=np.float64).ravel(), 0.0, 1.0)
    if scores.size < T - 1:
        scores = np.pad(scores, (0, (T - 1) - scores.size), mode="edge")
    elif scores.size > T - 1:
        scores = scores[: T - 1]
    top_k = max(int(_get(cfg, "candidate_top_k", 120)), 2)
    use_local_max = bool(_get(cfg, "candidate_local_max", True))
    quantile = float(_get(cfg, "candidate_quantile", 0.80))
    threshold = float(np.quantile(scores, np.clip(quantile, 0.0, 1.0))) if scores.size else 0.0
    mask = scores >= threshold
    if use_local_max:
        left = np.concatenate(([True], scores[1:] >= scores[:-1]))
        right = np.concatenate((scores[:-1] >= scores[1:], [True]))
        # 單調遞增邊界也保留端點：>= 兩側至少一側可並列；採「不小於左且不小於右」
        mask = mask & left & right
        if not np.any(mask):
            mask = scores >= threshold
    idx = np.flatnonzero(mask)
    if idx.size > top_k:
        order = np.argsort(-scores[idx], kind="stable")[:top_k]
        idx = idx[order]
    positions = {0, T}
    for i in idx:
        pos = int(i) + 1
        if 0 < pos < T:
            positions.add(pos)
    for pos in extra_positions or []:
        p = int(pos)
        if 0 < p < T:
            positions.add(p)
    if log_nav is not None:
        zigzag_threshold = float(_get(cfg, "candidate_zigzag_threshold", 0.0))
        if zigzag_threshold > 0.0:
            positions.update(_zigzag_positions(log_nav, zigzag_threshold))
        extrema_window = int(_get(cfg, "candidate_extrema_window", 0))
        if extrema_window > 0:
            positions.update(_extrema_positions(log_nav, extrema_window))
    return sorted(positions)


def _length_prior_log(length_prior, length: int, ci: int) -> float:
    if length_prior is None:
        return 0.0
    arr = length_prior
    if arr.ndim != 2 or ci >= arr.shape[1]:
        return 0.0
    idx = min(max(int(length), 0), arr.shape[0] - 1)
    return float(arr[idx, ci])


def _cut_bonus(cut_pos: int, T: int, bnorm: np.ndarray | None, weight: float) -> float:
    if bnorm is None or weight == 0.0 or cut_pos >= T or cut_pos <= 0:
        return 0.0
    i = cut_pos - 1
    if 0 <= i < bnorm.size:
        return float(weight) * float(bnorm[i])
    return 0.0


def refine_cuts(
    segments: list[tuple[int, int, str]],
    boundary_raw,
    boundary_norm,
    cfg: dict | None = None,
) -> list[tuple[int, int, str]]:
    """把內部切點移到 ±band 內邊界分數最大的位置；維持合法性。"""
    band = int(_get(cfg, "refine_band", 4))
    weight = float(_get(cfg, "boundary_weight", 0.1))
    if band <= 0 or weight == 0.0 or len(segments) < 2:
        return list(segments)
    mode = str(_get(cfg, "refine_score", "raw")).strip().lower()
    raw = np.clip(np.asarray(boundary_raw, dtype=np.float64).ravel(), 0.0, 1.0)
    norm = np.asarray(boundary_norm, dtype=np.float64).ravel()
    score = norm if mode == "norm" else raw
    if score.size == 0:
        return list(segments)
    min_len = _min_len(cfg)
    range_min_len = max(int(_get(cfg, "range_min_len", 1)), 1)

    def min_for(label: str) -> int:
        return min_len if label in ("up", "down") else range_min_len

    segs = [list(t) for t in segments]  # [s, e, label]
    for k in range(1, len(segs)):
        left = segs[k - 1]
        right = segs[k]
        cut = int(right[0])
        if cut <= 0 or cut >= (segs[-1][1]):
            continue
        lo = max(int(left[0]) + min_for(left[2]), cut - band, 1)
        hi = min(int(right[1]) - min_for(right[2]), cut + band, int(segs[-1][1]) - 1)
        if lo > hi:
            continue
        best_pos = cut
        best_val = -np.inf
        for pos in range(lo, hi + 1):
            idx = pos - 1
            val = float(score[idx]) if 0 <= idx < score.size else 0.0
            if val > best_val or (val == best_val and abs(pos - cut) < abs(best_pos - cut)):
                best_val = val
                best_pos = pos
        if best_pos != cut:
            left[1] = best_pos
            right[0] = best_pos
    # 合併（理論上不會相鄰同標籤；保守起見）
    out: list[tuple[int, int, str]] = []
    for s, e, lab in segs:
        if e <= s:
            continue
        if out and out[-1][1] == s and out[-1][2] == lab:
            out[-1] = (out[-1][0], e, lab)
        else:
            out.append((int(s), int(e), str(lab)))
    return out


def _merge_short_positions(
    segments: list[tuple[int, int, str]], min_span: int
) -> list[tuple[int, int, str]]:
    """把交易日數 < ``min_span`` 的段併入較長鄰段（位置版，輸出仍鋪滿且連續）。

    與 ``trendseg.postprocess.merge_short_segments`` 同策略：重複挑最短違規段、
    併入左右較長鄰段（標籤取吸收方），最後合併相鄰同標籤。
    """
    limit = int(min_span)
    segs = [(int(s), int(e), str(lab)) for s, e, lab in (segments or []) if int(e) > int(s)]
    if limit <= 1 or len(segs) <= 1:
        return segs
    while len(segs) > 1:
        spans = [e - s for s, e, _ in segs]
        bad = [i for i, n in enumerate(spans) if n < limit]
        if not bad:
            break
        i = min(bad, key=lambda k: (spans[k], k))
        neigh = [c for c in (i - 1, i + 1) if 0 <= c < len(segs)]
        j = max(neigh, key=lambda c: (spans[c], -abs(c - i)))
        lo, hi = min(i, j), max(i, j)
        segs[lo : hi + 1] = [(segs[lo][0], segs[hi][1], segs[j][2])]
    out: list[tuple[int, int, str]] = []
    for s, e, lab in segs:
        if out and out[-1][1] == s and out[-1][2] == lab:
            out[-1] = (out[-1][0], e, lab)
        else:
            out.append((s, e, lab))
    return out


def decode_segments(
    log_nav,
    classifier,
    *,
    n_days: int,
    boundary_raw=None,
    cfg: dict | None = None,
    direction_probs=None,
    extra_positions=None,
) -> dict:
    """混合 DP 解碼一個窗。

    Parameters
    ----------
    log_nav : 1D log(NAV) 序列（長度 T）
    classifier : 段分類器（需有 predict_proba(X) → (n,4)）
    n_days : 視窗交易日數 T
    boundary_raw : 長度 T-1 的原始邊界機率（None → 忽略邊界項）
    direction_probs : (T,3) 的逐日方向機率（可選，λ_dir 用）
    """
    T = int(n_days)
    if T <= 0:
        return {"segments": [], "score": 0.0, "candidates": []}
    if len(log_nav) < T:
        raise ValueError("log_nav 長度小於 n_days")
    min_len = _min_len(cfg)
    range_min_len = max(int(_get(cfg, "range_min_len", 1)), 1)
    max_len = int(_get(cfg, "max_segment_len", 0))
    lam_b = float(_get(cfg, "boundary_weight", 0.1)) if boundary_raw is not None else 0.0
    lam_len = float(_get(cfg, "length_prior_weight", 1.0))
    beta_seg = float(_get(cfg, "segment_penalty", 0.0))
    lam_dir = float(_get(cfg, "direction_weight", 0.0))
    score_scale = str(_get(cfg, "class_score_scale", "none")).strip().lower()
    class_bias = np.array(
        [
            float(_get(cfg, "class_bias_up", 0.0)),
            float(_get(cfg, "class_bias_down", 0.0)),
            float(_get(cfg, "class_bias_range", 0.0)),
        ],
        dtype=np.float64,
    )
    alpha_seg_prior = float(_get(cfg, "segment_prior_weight", 0.0))
    prior_density = float(_get(cfg, "prior_segments_per_100", 9.52))
    bnorm = normalize_boundary_probs(boundary_raw, cfg) if boundary_raw is not None else None
    prior_cut = 0.0
    if alpha_seg_prior > 0.0:
        mu = max(prior_density * T / 100.0, 1e-6)
        prior_cut = float(alpha_seg_prior) * float(np.log((T + 1.0) / mu))

    positions = (
        candidate_positions(
            boundary_raw, T, cfg, extra_positions=extra_positions, log_nav=log_nav
        )
        if boundary_raw is not None
        else list(range(T + 1))
    )
    if boundary_raw is None:
        # 沒有邊界頭時退化成所有日皆可切（O(T²) 只在小 T 實用）
        positions = list(range(T + 1))
    M = len(positions)
    pos_arr = np.asarray(positions, dtype=np.int64)

    # 預先算所有候選區間特徵與分類器機率
    pairs: list[tuple[int, int]] = []
    pair_index: dict[tuple[int, int], int] = {}
    for i in range(M - 1):
        for j in range(i + 1, M):
            L = int(pos_arr[j] - pos_arr[i])
            if L <= 0:
                continue
            if max_len > 0 and L > max_len:
                continue
            if L < min(min_len, range_min_len):
                continue
            pairs.append((i, j))
            pair_index[(i, j)] = len(pairs) - 1
    if pairs:
        X = SF.intervals_matrix(log_nav, [(int(pos_arr[i]), int(pos_arr[j])) for i, j in pairs], cfg)
        if SF.dense_context_enabled(cfg):
            if direction_probs is None or boundary_raw is None:
                raise ValueError("dense_context 需要 direction_probs 與 boundary_raw")
            ctx = SF.dense_context_features(
                direction_probs,
                bnorm,
                [(int(pos_arr[i]), int(pos_arr[j])) for i, j in pairs],
                T,
            )
            X = np.concatenate([X, ctx], axis=1)
        proba = np.asarray(classifier.predict_proba(X), dtype=np.float64)
        proba = np.clip(proba, 1e-12, 1.0)
    else:
        proba = np.zeros((0, 4), dtype=np.float64)

    # 逐日方向累積和（若啟用）
    cum_dir = None
    if lam_dir != 0.0 and direction_probs is not None:
        dp = np.clip(np.asarray(direction_probs, dtype=np.float64), 1e-12, 1.0)
        if dp.shape[0] >= T and dp.shape[1] >= 3:
            logp = np.log(dp[:T, :3])
            cum_dir = np.zeros((T + 1, 3), dtype=np.float64)
            cum_dir[1:] = np.cumsum(logp, axis=0)

    length_prior = getattr(classifier, "length_prior", None)
    if length_prior is None:
        length_prior = getattr(getattr(classifier, "classifiers", [None])[0], "length_prior", None)

    def state_score(i: int, j: int, ci: int) -> float:
        idx = pair_index.get((i, j))
        if idx is None:
            return -np.inf
        s = int(pos_arr[i])
        e = int(pos_arr[j])
        L = e - s
        if ci in (0, 1) and L < min_len:
            return -np.inf
        if ci == 2 and L < range_min_len:
            return -np.inf
        p = float(proba[idx, ci])
        if not np.isfinite(p) or p <= 0:
            return -np.inf
        sc = float(np.log(p))
        if score_scale == "length":
            sc *= float(L)
            sc += float(class_bias[ci]) * float(L)
        else:
            sc += float(class_bias[ci])
        if lam_len != 0.0:
            sc += lam_len * _length_prior_log(length_prior, L, ci)
        sc -= beta_seg
        if cum_dir is not None:
            dir_term = float((cum_dir[e, ci] - cum_dir[s, ci]) / max(L, 1))
            if score_scale == "length":
                dir_term *= float(L)
            sc += lam_dir * dir_term
        return sc

    # DP：state (i, last_class) → 最大分數；last_class=3 只在 (0, 3) 起始
    NEG = -np.inf
    dp = np.full((M, 4), NEG, dtype=np.float64)
    back = np.full((M, 4, 2), -1, dtype=np.int64)
    dp[0, 3] = 0.0
    for i in range(M - 1):
        for cprev in range(4):
            base = dp[i, cprev]
            if not np.isfinite(base):
                continue
            for j in range(i + 1, M):
                cut_bonus = _cut_bonus(int(pos_arr[j]), T, bnorm, lam_b)
                if j < M - 1:
                    cut_bonus -= prior_cut
                for ci in range(3):
                    if cprev < 3 and ci == cprev:
                        continue
                    sc = state_score(i, j, ci)
                    if not np.isfinite(sc):
                        continue
                    cand = base + sc + cut_bonus
                    if cand > dp[j, ci]:
                        dp[j, ci] = cand
                        back[j, ci] = (i, cprev)
    end_scores = dp[M - 1, :3]
    if not np.any(np.isfinite(end_scores)):
        # 退路：整窗單段（若合法）
        fallback = []
        for ci in range(3):
            if state_score(0, M - 1, ci) > NEG:
                fallback.append(state_score(0, M - 1, ci))
        if not fallback:
            # 最後手段：單一 range（覆蓋整窗）
            return {
                "segments": [(0, T, "range")],
                "score": float("-inf"),
                "candidates": positions,
            }
        ci = int(np.argmax(fallback))
        return {
            "segments": [(0, T, DIR_LABELS[ci])],
            "score": float(fallback[ci]),
            "candidates": positions,
        }
    end_ci = int(np.argmax(end_scores))
    path: list[tuple[int, int, str]] = []
    j = M - 1
    ci = end_ci
    while j > 0:
        i, cprev = int(back[j, ci, 0]), int(back[j, ci, 1])
        path.append((int(pos_arr[i]), int(pos_arr[j]), DIR_LABELS[ci]))
        j, ci = i, cprev
        if j < 0:
            break
    path.reverse()
    segments = [(int(s), int(e), lab) for s, e, lab in path]
    if boundary_raw is not None and lam_b != 0.0:
        segments = refine_cuts(segments, boundary_raw, bnorm, cfg)
    merge_span = int(_get(cfg, "merge_short_span", 0))
    if merge_span > 1:
        segments = _merge_short_positions(segments, merge_span)
    return {
        "segments": segments,
        "score": float(end_scores[end_ci]),
        "candidates": positions,
    }


def segments_to_labels(result_segments, index):
    """位置段 ``[(s,e,label)]`` → eval 的日期段清單。"""
    idx = index
    return [
        (idx[int(s)], idx[int(e) - 1], str(lab))
        for s, e, lab in result_segments
        if int(e) > int(s)
    ]
