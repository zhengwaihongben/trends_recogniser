# -*- coding: utf-8 -*-
"""段級分類器訓練資料生成（正樣本 + mixed 硬負樣本 + 可選段內子區間增強）。

- 只用指定 split（預設 train / dev；test 不生成）。
- 正樣本：GT 主段完整區間（類別 up/down/range）；可選段內子區間（50–100% 段長）。
- 負樣本 mixed：跨過至少一個 GT 邊界的區間（涵蓋 ≥2 段）；數量 = ratio × 正樣本數。
"""
from __future__ import annotations

import numpy as np

from . import segment_features as SF
from . import stock_common as SC
from .dataio import cfg_get
from .labeling import load_labels


def _window_data(cfg, entry) -> dict:
    nav_df, idx, log_nav = SC.load_window_parts(cfg, entry)
    labels = load_labels(entry.path)
    positions = SC.gt_positions(labels, idx)
    return {
        "key": f"{entry.fund}_{entry.start:%Y%m%d}_{entry.end:%Y%m%d}",
        "fund": entry.fund,
        "log_nav": log_nav,
        "n": int(len(idx)),
        "positions": positions,
    }


def _subinterval(rng, s: int, e: int, ci: int, min_len: int) -> tuple[int, int] | None:
    L = e - s
    if L <= 1:
        return None
    ratio = rng.uniform(0.5, 1.0)
    sub_len = int(round(L * ratio))
    if ci == 0 or ci == 1:
        sub_len = max(sub_len, min_len)
    else:
        sub_len = max(sub_len, 1)
    sub_len = min(sub_len, L)
    if sub_len >= L:
        sub_len = max(L - 1, 1)
    if sub_len <= 0:
        return None
    if ci in (0, 1) and sub_len < min_len:
        return None
    offset = int(rng.integers(0, L - sub_len + 1))
    return s + offset, s + offset + sub_len


def build_split_samples(
    cfg: dict,
    windows: list[dict],
    *,
    seed: int = 0,
    include_subintervals: bool | None = None,
    negative_ratio: float | None = None,
) -> dict:
    """由窗口資料生成該 split 的段樣本。"""
    if include_subintervals is None:
        include_subintervals = bool(
            cfg_get(cfg, "segment_model", "include_subintervals", default=True)
        )
    if negative_ratio is None:
        negative_ratio = float(
            cfg_get(cfg, "segment_model", "negative_ratio", default=1.0)
        )
    n_sub = int(cfg_get(cfg, "segment_model", "subintervals_per_segment", default=2))
    main_scale = cfg_get(cfg, "scale", "main", default={})
    min_len = int(main_scale.get("min_len", 5)) if isinstance(main_scale, dict) else 5
    label_min_len = int(cfg_get(cfg, "labeling", "min_len", default=min_len))
    min_len = max(min_len, label_min_len)
    rng = np.random.default_rng(int(seed))

    intervals: list[tuple[dict, int, int, int, str]] = []
    lengths_by_class: list[list[int]] = [[], [], []]
    all_lengths: list[int] = []
    internal_cuts: list[tuple[int, int]] = []  # (window index, cut position)

    for wi, w in enumerate(windows):
        positions = w["positions"]
        for s, e, ci in positions:
            if e <= s:
                continue
            lengths_by_class[ci].append(int(e - s))
            all_lengths.append(int(e - s))
            intervals.append((w, s, e, ci, "full"))
            if include_subintervals and n_sub > 0:
                for _ in range(n_sub):
                    sub = _subinterval(rng, s, e, ci, min_len)
                    if sub is not None:
                        ss, ee = sub
                        intervals.append((w, ss, ee, ci, "sub"))
            if s > 0:
                internal_cuts.append((wi, s))

    pos_count = len(intervals)
    target_neg = int(round(float(negative_ratio) * pos_count))
    if target_neg > 0:
        if not all_lengths or not internal_cuts:
            target_neg = 0
        else:
            all_lengths_arr = np.asarray(all_lengths, dtype=np.int64)
            for _ in range(target_neg):
                for _attempt in range(50):
                    wi, cut = internal_cuts[int(rng.integers(0, len(internal_cuts)))]
                    w = windows[wi]
                    T = w["n"]
                    L = int(rng.choice(all_lengths_arr))
                    L = min(L, T)
                    if L < 2:
                        continue
                    a_min = max(1, L - (T - cut))
                    a_max = min(L - 1, cut)
                    if a_min > a_max:
                        continue
                    a = int(rng.integers(a_min, a_max + 1))
                    s = cut - a
                    e = s + L
                    if s < 0 or e > T or not (s < cut < e):
                        continue
                    intervals.append((w, s, e, 3, "mixed"))
                    break

    if not intervals:
        return {
            "X": np.zeros((0, SF.n_features(cfg)), dtype=np.float64),
            "y": np.zeros(0, dtype=np.int64),
            "length": np.zeros(0, dtype=np.int64),
            "fund": np.array([], dtype=str),
            "window": np.array([], dtype=str),
            "start": np.zeros(0, dtype=np.int64),
            "end": np.zeros(0, dtype=np.int64),
            "sample_type": np.array([], dtype=str),
            "gt_lengths_by_class": lengths_by_class,
        }

    rows = []
    y = np.empty(len(intervals), dtype=np.int64)
    lengths = np.empty(len(intervals), dtype=np.int64)
    funds = []
    windows_keys = []
    starts = np.empty(len(intervals), dtype=np.int64)
    ends = np.empty(len(intervals), dtype=np.int64)
    types = []
    for i, (w, s, e, ci, kind) in enumerate(intervals):
        rows.append(SF.interval_features(w["log_nav"], s, e, cfg))
        y[i] = ci
        lengths[i] = e - s
        funds.append(w["fund"])
        windows_keys.append(w["key"])
        starts[i] = s
        ends[i] = e
        types.append(kind)
    return {
        "X": np.vstack(rows).astype(np.float64),
        "y": y,
        "length": lengths,
        "fund": np.asarray(funds),
        "window": np.asarray(windows_keys),
        "start": starts,
        "end": ends,
        "sample_type": np.asarray(types),
        "gt_lengths_by_class": lengths_by_class,
    }


def build_segment_dataset(
    cfg: dict,
    entries_by_split: dict[str, list],
    *,
    splits=("train", "dev"),
    seed: int | None = None,
) -> dict:
    """對多個 split 生成資料；``entries_by_split`` 為 split→RawEntry 清單。"""
    if seed is None:
        seed = int(cfg_get(cfg, "stock_split", "seed", default=20261218))
    out: dict[str, dict] = {}
    for si, split in enumerate(splits):
        windows = [_window_data(cfg, entry) for entry in entries_by_split.get(split, [])]
        out[split] = build_split_samples(cfg, windows, seed=int(seed) + 1000 * (si + 1))
    return out
