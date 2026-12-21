# -*- coding: utf-8 -*-
"""股票專用 dense CNN baseline（3 seeds）：完全在 `data/stock/` 上從零訓練。

- 切分讀 config `[stock_split].freeze_file`（預設 `data/stock/split_v2.json`，
  symbol-disjoint、A/US 分層），沿用凍結符號分組。
- 模型/特徵/訓練沿用 `trendseg/model.py`、`trendseg/train.py`、`run_stage2.py`
  的同一套 API；資料、設定、輸出全部獨立於統一模型。
- 只在 train split 訓練、dev split 早停；test 只做最後報告。

用法::

    python -X utf8 scripts/train_stock_dense.py --seed 0 --i-know-this-trains
    python -X utf8 scripts/train_stock_dense.py --seed 1 --i-know-this-trains
    python -X utf8 scripts/train_stock_dense.py --seed 2 --i-know-this-trains
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_stage2 as rs  # noqa: E402
from trendseg import dataio as D  # noqa: E402
from trendseg import model as M  # noqa: E402
from trendseg import provenance as PV  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402
from trendseg import train as TR  # noqa: E402
from trendseg import train_data as TD  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "stock_dense_baseline.json"
DEFAULT_MODEL_DIR = ROOT / "artifacts" / "stock"


def _num(v):
    try:
        f = float(v)
        return f if f == f and abs(f) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _fmt(v, digits=3):
    return "  n/a" if v is None else f"{v:>{digits}.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="股票專用 dense CNN baseline")
    ap.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--model-out", default=None)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--skip-train-eval", action="store_true", default=True)
    ap.add_argument("--i-know-this-trains", action="store_true")
    args = ap.parse_args(argv)

    if not (args.i_know_this_trains or os.environ.get("TRENDSEG_ALLOW_TRAIN") == "1"):
        print(
            "拒絕執行：這支腳本會訓練股票專用模型。要訓練請加 --i-know-this-trains"
            " 或設 TRENDSEG_ALLOW_TRAIN=1。",
            file=sys.stderr,
        )
        return 2

    started = time.perf_counter()
    cfg = SC.load_stock_config(args.config)
    doc = SS.load_manifest(args.manifest, cfg=cfg)
    entries = SC.manifest_entries(cfg, doc)
    tcfg = TR.TrainConfig.from_cfg(cfg)
    if args.seed is not None:
        tcfg.seed = int(args.seed)
    if args.epochs is not None:
        tcfg.epochs = int(args.epochs)
    if args.hidden is not None:
        tcfg.hidden = int(args.hidden)
    if args.lr is not None:
        tcfg.lr = float(args.lr)
    hidden = int(tcfg.hidden)
    mode, lookback = TD.zscore_settings(cfg)

    print(
        f"stock dense seed={tcfg.seed} mode={mode} epochs={tcfg.epochs} hidden={hidden} "
        f"lr={tcfg.lr} batch={tcfg.batch_size} wd={tcfg.weight_decay} "
        f"patience={tcfg.patience} lookback={lookback} "
        f"dir_weight_mode={D.cfg_get(cfg, 'model', 'dir_weight_mode', default='boost')}",
        flush=True,
    )
    print("building dataset ...", flush=True)
    t0 = time.perf_counter()
    ds = TD.build_dataset(cfg=cfg, scale="main")
    print(
        f"  samples={ds['X'].shape} instruments={len(ds['meta']['funds'])} "
        f"skipped={len(ds['meta']['skipped'])} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    split = {name: list(doc["split"][name]) for name in SS.SPLITS}
    train_ds = rs.subset_by_funds(ds, split["train"])
    dev_ds = rs.subset_by_funds(ds, split["dev"])
    test_ds = rs.subset_by_funds(ds, split["test"])
    print(
        f"train samples={train_ds['X'].shape[0]} dev={dev_ds['X'].shape[0]} "
        f"test={test_ds['X'].shape[0]}",
        flush=True,
    )
    print("training ...", flush=True)
    result = TR.train_loop(
        train_ds, tcfg, allow_training=True, cfg=cfg, val_ds=dev_ds
    )
    train_elapsed = time.perf_counter() - t0
    params = result["params"]
    print(
        f"  trained {result['n_steps']} steps in {train_elapsed:.1f}s "
        f"best_loss={result['best_loss']:.6f} ({result['stop_reason']})",
        flush=True,
    )

    model_path = (
        Path(args.model_out)
        if args.model_out
        else DEFAULT_MODEL_DIR / f"dense_seed{int(tcfg.seed)}_params.npz"
    )
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    M.save_params(params, model_path)
    print(f"模型已存：{model_path}（{model_path.stat().st_size / 1024.0:.1f} KB）", flush=True)

    per_split = {}
    for name in ("dev", "test"):
        print(f"evaluating {name} ({len(entries[name])} windows) ...", flush=True)
        t1 = time.perf_counter()
        data = rs.evaluate_split(params, entries[name], cfg)
        block = rs.split_block(data, split[name])
        per_split[name] = block
        for sname in rs.SETTING_NAMES:
            s = block["settings"][sname]["summary"]
            micro = s.get("micro") or {}
            print(
                f"  {name:4s} {sname:18s} microF1={_fmt(_num(micro.get('f1')))} "
                f"P={_fmt(_num(micro.get('precision')))} R={_fmt(_num(micro.get('recall')))} "
                f"medF1={_fmt(_num(s.get('median_f1')))} "
                f"dir={_fmt(_num(s.get('median_direction_rate')))} "
                f"cnt={_fmt(_num(s.get('median_count_ratio')), 2)}",
                flush=True,
            )
        print(f"  ({time.perf_counter() - t1:.1f}s)", flush=True)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": int(tcfg.seed),
        "config": {
            "epochs": int(tcfg.epochs),
            "lr": float(tcfg.lr),
            "hidden": hidden,
            "window": int(D.cfg_get(cfg, "training", "window", default=250)),
            "stride": int(D.cfg_get(cfg, "training", "stride", default=20)),
            "zscore_mode": mode,
            "causal_lookback": int(lookback),
            "dir_weight_mode": D.cfg_get(cfg, "model", "dir_weight_mode", default="boost"),
            "bnd_weight": D.cfg_get(cfg, "model", "bnd_weight"),
            "bnd_target_sigma": D.cfg_get(cfg, "model", "bnd_target_sigma"),
        },
        "split": split,
        "market": doc.get("markets"),
        "windows": {
            name: [
                r for r in doc["windows"] if r["split"] == name
            ]
            for name in ("dev", "test")
        },
        "n_samples": {
            "train": int(train_ds["X"].shape[0]),
            "dev": int(dev_ds["X"].shape[0]),
            "test": int(test_ds["X"].shape[0]),
        },
        "params": {
            "path": str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path),
            "bytes": int(model_path.stat().st_size) if model_path.exists() else 0,
            "sha256": PV.sha256_hex(model_path.read_bytes()) if model_path.exists() else None,
        },
        "provenance": {
            "git_head": PV.git_head(ROOT),
            "config_sha256": PV.config_fingerprint(cfg),
            "dataset_sha256": PV.dataset_fingerprint(train_ds),
            "manifest_sha256": PV.sha256_hex(SS.manifest_path(cfg, args.manifest).read_bytes()),
        },
        "training": {
            "stop_reason": result["stop_reason"],
            "best_loss": _num(result.get("best_loss")),
            "n_steps": int(result.get("n_steps", 0)),
            "history_tail": (result.get("history") or [])[-5:],
        },
        "elapsed_s": round(time.perf_counter() - started, 1),
        "dev": per_split["dev"],
        "test": per_split["test"],
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
    runs = [r for r in existing.get("runs", []) if int(r.get("seed", -1)) != int(tcfg.seed)]
    runs.append(payload)
    runs.sort(key=lambda r: int(r.get("seed", 0)))
    out_doc = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "stock_dense_baseline",
        "split_file": str(SS.manifest_path(cfg, args.manifest).relative_to(ROOT))
        if SS.manifest_path(cfg, args.manifest).is_relative_to(ROOT)
        else str(SS.manifest_path(cfg, args.manifest)),
        "runs": runs,
    }
    atomic_write_text(out_path, json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n")
    print(f"結果 → {out_path}  (總計 {time.perf_counter() - started:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
