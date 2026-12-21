#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""訓練股票段級分類器（方案 A）：HistGradientBoosting + 溫度校準 + 段長 prior。

使用前需要 `TRENDSEG_ALLOW_TRAIN=1` 與 `--i-know-this-trains`。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from trendseg import segment_features as SF  # noqa: E402
from trendseg import segment_model as SM  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg.dataio import cfg_get  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402

import os  # noqa: E402

CLASSES = SM.CLASSES


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train stock segment classifier")
    p.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    p.add_argument("--data", default=str(ROOT / "data/stock/.cache/segment_dataset_v2.npz"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(ROOT / "artifacts/stock"))
    p.add_argument("--results", default=str(ROOT / "docs/stock_segment_results.json"))
    p.add_argument("--i-know-this-trains", action="store_true")
    return p.parse_args(argv)


def _class_metrics(probs: np.ndarray, y: np.ndarray, n_classes: int = 4) -> dict:
    pred = probs.argmax(axis=1)
    out = {"accuracy": float(np.mean(pred == y)) if len(y) else float("nan")}
    out["logloss"] = SM.multiclass_logloss(probs, y) if len(y) else float("nan")
    f1s = []
    for ci in range(n_classes):
        tp = int(np.sum((pred == ci) & (y == ci)))
        fp = int(np.sum((pred == ci) & (y != ci)))
        fn = int(np.sum((pred != ci) & (y == ci)))
        p = tp / (tp + fp) if (tp + fp) else float("nan")
        r = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else float("nan")
        f1s.append(f1)
        out[str(ci)] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "support": int(np.sum(y == ci)),
        }
    out["macro_f1"] = float(np.nanmean(f1s)) if np.any(np.isfinite(f1s)) else float("nan")
    # 混淆矩陣
    out["confusion"] = [
        [int(np.sum((pred == i) & (y == j))) for j in range(n_classes)] for i in range(n_classes)
    ]
    return out


def _ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(y))
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf < hi if i < bins - 1 else conf <= hi)
        if not np.any(m):
            continue
        ece += float(np.sum(m)) / total * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def _auc_mixed(probs: np.ndarray, y: np.ndarray) -> float:
    pos = probs[:, 3]
    is_pos = y == 3
    n_pos = int(is_pos.sum())
    n_neg = int((~is_pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(pos, kind="mergesort")
    ranks = np.empty(len(pos), dtype=np.float64)
    sorted_pos = pos[order]
    # 平均秩處理 ties
    i = 0
    while i < len(sorted_pos):
        j = i + 1
        while j < len(sorted_pos) and sorted_pos[j] == sorted_pos[i]:
            j += 1
        rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = rank
        i = j
    return float((ranks[is_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _load_npz(path: Path) -> dict:
    npz = np.load(path, allow_pickle=False)
    return {k: npz[k] for k in npz.files}


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.i_know_this_trains or os.environ.get("TRENDSEG_ALLOW_TRAIN") != "1":
        print("拒絕訓練：需要環境變數 TRENDSEG_ALLOW_TRAIN=1 與 --i-know-this-trains", file=sys.stderr)
        return 2
    cfg = SC.load_stock_config(args.config)
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        print(f"找不到資料集：{data_path}；先跑 scripts/build_segment_dataset.py", file=sys.stderr)
        return 1
    data = _load_npz(data_path)
    X_tr, y_tr = data["train__X"], data["train__y"].astype(np.int64)
    X_dev, y_dev = data["dev__X"], data["dev__y"].astype(np.int64)
    print(f"train={X_tr.shape} dev={X_dev.shape} classes={CLASSES}")
    # 類別平衡權重；class_weight_mult 可再調整各類倍率（up/down/range/mixed）
    counts = np.bincount(y_tr, minlength=4).astype(np.float64)
    raw_mult = cfg_get(cfg, "segment_model", "class_weight_mult", default=[1.0, 1.0, 1.0, 1.0])
    if not isinstance(raw_mult, (list, tuple)) or len(raw_mult) != 4:
        print("class_weight_mult 必須是 4 個正數（up/down/range/mixed）", file=sys.stderr)
        return 2
    mult = [float(v) for v in raw_mult]
    if any(v <= 0 for v in mult):
        print("class_weight_mult 必須是 4 個正數（up/down/range/mixed）", file=sys.stderr)
        return 2
    weights = np.zeros(len(y_tr), dtype=np.float64)
    for ci in range(4):
        if counts[ci] > 0:
            weights[y_tr == ci] = len(y_tr) / (4.0 * counts[ci]) * mult[ci]
    t0 = time.time()
    clf = SM.IntervalClassifier.fit(X_tr, y_tr, cfg, seed=int(args.seed), sample_weight=weights)
    fit_seconds = time.time() - t0
    raw_dev = clf.raw_proba(X_dev)
    temp = SM.fit_temperature(raw_dev, y_dev)
    clf.set_temperature(temp)
    cal_dev = clf.predict_proba(X_dev)
    # 段長 prior（只用 train GT 段）
    lengths_by_class = [data[f"train__gt_len_{ci}"] for ci in range(3)]
    sigma = float(cfg_get(cfg, "segment_model", "length_prior_sigma_days", default=4.0))
    max_len = max(int(np.max(v)) for v in lengths_by_class if len(v))
    prior = SM.fit_length_prior(lengths_by_class, sigma=sigma, max_len=max(max_len, 300))
    clf.length_prior = prior
    metrics = {
        "seed": int(args.seed),
        "n_train": int(len(y_tr)),
        "n_dev": int(len(y_dev)),
        "n_train_by_class": [int(c) for c in counts],
        "class_weight_mult": mult,
        "fit_seconds": float(fit_seconds),
        "temperature": float(temp),
        "temperature_fitted": True,
        "feature_version": SF.FEATURE_VERSION,
        "raw_dev": _class_metrics(raw_dev, y_dev),
        "calibrated_dev": _class_metrics(cal_dev, y_dev),
        "ece_raw_dev": _ece(raw_dev, y_dev),
        "ece_calibrated_dev": _ece(cal_dev, y_dev),
        "auc_mixed_dev": _auc_mixed(cal_dev, y_dev),
        "length_prior_max_len": int(len(prior) - 1),
    }
    clf.metadata = {
        "seed": int(args.seed),
        "classes": list(CLASSES),
        "config": str(Path(args.config).name),
        "segment_model": dict(cfg.get("segment_model", {})),
        "dev_metrics": metrics,
    }
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"segment_clf_seed{args.seed}.pkl"
    clf.save(model_path)
    meta_path = out_dir / f"segment_clf_seed{args.seed}.json"
    meta_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    # 合併到總表
    results_path = Path(args.results)
    if not results_path.is_absolute():
        results_path = ROOT / results_path
    results_path.parent.mkdir(parents=True, exist_ok=True)
    doc = {}
    if results_path.exists():
        try:
            doc = json.loads(results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            doc = {}
    doc.setdefault("runs", {})[str(args.seed)] = metrics
    doc["feature_version"] = SF.FEATURE_VERSION
    atomic_write_text(results_path, json.dumps(doc, ensure_ascii=False, indent=2))
    cal = metrics["calibrated_dev"]
    print(
        f"seed={args.seed} temperature={temp:.3f} dev_acc={cal['accuracy']:.4f} "
        f"dev_logloss={cal['logloss']:.4f} macro_f1={cal['macro_f1']:.4f} "
        f"mixed_auc={metrics['auc_mixed_dev']:.4f} ({fit_seconds:.1f}s)"
    )
    print(f"  per-class F1: " + ", ".join(
        f"{CLASSES[i]}={cal[str(i)]['f1']:.3f}" for i in range(4)
    ))
    print(f"模型 → {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
