# -*- coding: utf-8 -*-
"""段級形狀分類器（HistGradientBoosting）＋溫度校準＋長度先驗。"""
from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

from . import segment_features as SF
from .dataio import cfg_get

CLASSES: tuple[str, ...] = ("up", "down", "range", "mixed")  # 0..3
N_CLASSES = len(CLASSES)
DIR_CLASSES = ("up", "down", "range")


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - arr.max(axis=1, keepdims=True)
    exp = np.exp(arr)
    return exp / exp.sum(axis=1, keepdims=True)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """對機率做溫度縮放：``softmax(log(p) / T)``（clip 避免 log(0)）。"""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    t = max(float(temperature), 1e-6)
    return _softmax_rows(np.log(p) / t)


def multiclass_logloss(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    yy = np.asarray(y, dtype=np.int64)
    idx = np.arange(len(yy))
    return float(-np.mean(np.log(p[idx, yy])))


def fit_temperature(
    probs: np.ndarray, y: np.ndarray, *, lo: float = 0.1, hi: float = 8.0, steps: int = 120
) -> float:
    """在驗證/校準樣本上以最小 NLL 擬合溫度（1D 網格＋逐步細化）。"""
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[0] != yy.size:
        return 1.0
    log_p = np.log(np.clip(p, 1e-12, 1.0))

    def nll(t: float) -> float:
        # softmax(log_p / t)[idx, yy]
        z = log_p / max(t, 1e-6)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(-np.mean(z[np.arange(len(yy)), yy] - lse))

    grid = np.geomspace(lo, hi, steps)
    vals = [nll(float(t)) for t in grid]
    best = float(grid[int(np.argmin(vals))])
    lo_g, hi_g = float(best / 1.15), float(best * 1.15)
    for _ in range(3):
        sub = np.linspace(max(lo_g, 1e-3), min(hi_g, 20.0), 25)
        vals = [nll(float(t)) for t in sub]
        best = float(sub[int(np.argmin(vals))])
        lo_g, hi_g = float(best / 1.05), float(best * 1.05)
    return float(max(best, 1e-3))


def fit_length_prior(
    lengths_by_class, *, sigma: float = 4.0, max_len: int | None = None
) -> np.ndarray:
    """train GT 段長分佈 → 每類別 log 長度先驗。

    ``lengths_by_class``：長度 3 的序列（up/down/range 各自的段長列表）。
    回傳形狀 ``(max_len + 1, 3)`` 的 log 機率（第 0 列未使用）。
    以高斯核（``sigma`` 日）平滑；每類別正規化；下限 1e-9。
    """
    lists = [np.asarray(v, dtype=np.float64).ravel() for v in lengths_by_class]
    all_vals = np.concatenate(lists) if lists and any(v.size for v in lists) else np.array([1.0])
    natural_max = int(np.max(all_vals)) if all_vals.size else 1
    if max_len is None:
        max_len = max(natural_max, 1)
    max_len = int(max(max_len, natural_max, 1))
    grid = np.arange(1, max_len + 1, dtype=np.float64)
    sigma = max(float(sigma), 1e-3)
    out = np.zeros((max_len + 1, 3), dtype=np.float64)
    floor = 1e-9
    for ci, vals in enumerate(lists[:3]):
        vals = np.clip(vals, 1.0, float(max_len))
        if vals.size:
            # 高斯核平滑：對每個整數長度點累加 exp(-0.5*((L - l)/sigma)^2)
            diff = grid[:, None] - vals[None, :]
            dens = np.exp(-0.5 * (diff / sigma) ** 2).sum(axis=1)
        else:
            dens = np.ones_like(grid)
        total = float(dens.sum())
        if total <= 0.0 or not np.isfinite(total):
            dens = np.ones_like(grid)
            total = float(dens.sum())
        prob = dens / total
        out[1:, ci] = np.log(np.maximum(prob, floor))
        out[0, ci] = np.log(floor)
    return out


def _as_int_class_order(model_classes) -> np.ndarray:
    arr = np.asarray(model_classes)
    try:
        return arr.astype(np.int64)
    except (TypeError, ValueError):
        mapping = {name: i for i, name in enumerate(CLASSES)}
        return np.array([mapping.get(str(c), -1) for c in arr], dtype=np.int64)


class IntervalClassifier:
    """段分類器封裝：fit / predict_proba / 校準 / 儲存。"""

    def __init__(
        self,
        model=None,
        *,
        feature_version: str = SF.FEATURE_VERSION,
        temperature: float = 1.0,
        temperature_fitted: bool = False,
        length_prior: np.ndarray | None = None,
        metadata: dict | None = None,
    ):
        self.model = model
        self.feature_version = feature_version
        self.temperature = float(temperature)
        self.temperature_fitted = bool(temperature_fitted)
        self.length_prior = (
            None if length_prior is None else np.asarray(length_prior, dtype=np.float64)
        )
        self.metadata = dict(metadata or {})

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        cfg: dict | None = None,
        *,
        seed: int = 0,
        sample_weight: np.ndarray | None = None,
    ) -> "IntervalClassifier":
        from sklearn.ensemble import HistGradientBoostingClassifier

        params = {
            "max_iter": int(cfg_get(cfg, "segment_model", "max_iter", default=250)),
            "learning_rate": float(
                cfg_get(cfg, "segment_model", "learning_rate", default=0.06)
            ),
            "max_leaf_nodes": int(
                cfg_get(cfg, "segment_model", "max_leaf_nodes", default=31)
            ),
            "min_samples_leaf": int(
                cfg_get(cfg, "segment_model", "min_samples_leaf", default=20)
            ),
            "l2_regularization": float(
                cfg_get(cfg, "segment_model", "l2_regularization", default=1.0)
            ),
            "early_stopping": False,
            "random_state": int(seed),
        }
        model = HistGradientBoostingClassifier(**params)
        model.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), sample_weight=sample_weight)
        return cls(model=model, feature_version=SF.FEATURE_VERSION, temperature=1.0)

    def raw_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.model is None:
            raise RuntimeError("IntervalClassifier 尚未 fit/載入模型")
        probs = np.asarray(self.model.predict_proba(X), dtype=np.float64)
        model_classes = _as_int_class_order(getattr(self.model, "classes_", range(probs.shape[1])))
        out = np.zeros((X.shape[0], N_CLASSES), dtype=np.float64)
        for col, ci in enumerate(model_classes):
            if 0 <= int(ci) < N_CLASSES:
                out[:, int(ci)] = probs[:, col]
        # 若訓練時缺某些類別，補極小機率並正規化
        sums = out.sum(axis=1, keepdims=True)
        missing = (sums[:, 0] <= 0.0)
        if np.any(missing):
            out[missing] = 1.0 / N_CLASSES
            sums = out.sum(axis=1, keepdims=True)
        return out / sums

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.raw_proba(X)
        if abs(self.temperature - 1.0) < 1e-12:
            return raw
        return apply_temperature(raw, self.temperature)

    def predict_dir_proba(self, X: np.ndarray) -> np.ndarray:
        """up/down/range 三類條件機率（把 mixed 質量排除後重新正規化）。"""
        p = self.predict_proba(X)[:, :3]
        s = p.sum(axis=1, keepdims=True)
        s = np.where(s > 1e-12, s, 1.0)
        return p / s

    def set_temperature(self, temperature: float) -> None:
        self.temperature = float(max(temperature, 1e-6))
        self.temperature_fitted = True

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        try:
            with open(tmp, "wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        return target

    @staticmethod
    def load(path: str | Path) -> "IntervalClassifier":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, IntervalClassifier):
            raise TypeError(f"{path} 不是 IntervalClassifier 物件")
        return obj


class EnsembleSegmentClassifier:
    """多種子段分類器平均（soft voting；長度先驗取平均 log 後正規化）。"""

    def __init__(self, classifiers: list[IntervalClassifier]):
        if not classifiers:
            raise ValueError("需要至少一個分類器")
        self.classifiers = list(classifiers)
        priors = [c.length_prior for c in self.classifiers if c.length_prior is not None]
        if priors:
            n = min(p.shape[0] for p in priors)
            avg = np.mean([p[:n] for p in priors], axis=0)
            self.length_prior = avg
        else:
            self.length_prior = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = [c.predict_proba(X) for c in self.classifiers]
        out = np.mean(probs, axis=0)
        s = out.sum(axis=1, keepdims=True)
        s = np.where(s > 0, s, 1.0)
        return out / s

    def predict_dir_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)[:, :3]
        s = p.sum(axis=1, keepdims=True)
        s = np.where(s > 1e-12, s, 1.0)
        return p / s


def load_ensemble(paths) -> EnsembleSegmentClassifier:
    return EnsembleSegmentClassifier([IntervalClassifier.load(p) for p in paths])
