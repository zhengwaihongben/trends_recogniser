#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""由股票 GT split 生成段級分類資料集（X/y + 長度/窗口/樣本類型 metadata）。

輸出不覆寫既有檔案以外的資料；只寫 --out（預設 data/stock/.cache/segment_dataset_v2.npz）。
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

from trendseg import segment_dataset as SD  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build stock segment dataset (trendseg)")
    p.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    p.add_argument("--manifest", default=None, help="預設讀 config [stock_split].freeze_file")
    p.add_argument("--out", default=str(ROOT / "data/stock/.cache/segment_dataset_v2.npz"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits", default="train,dev")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = SC.load_stock_config(args.config)
    manifest_path = SS.manifest_path(cfg, args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    entries = SC.manifest_entries(cfg, doc, splits=splits)
    t0 = time.time()
    data = SD.build_segment_dataset(cfg, entries, splits=splits, seed=int(args.seed))
    print(f"segment dataset seed={args.seed} ({time.time() - t0:.1f}s)")
    arrays = {}
    meta = {
        "seed": int(args.seed),
        "splits": list(splits),
        "feature_version": __import__("trendseg.segment_features", fromlist=["FEATURE_VERSION"]).FEATURE_VERSION,
        "config": str(Path(args.config).name),
        "manifest": str(manifest_path.relative_to(ROOT)) if manifest_path.is_relative_to(ROOT) else str(manifest_path),
    }
    for split in splits:
        d = data[split]
        arrays[f"{split}__X"] = d["X"]
        arrays[f"{split}__y"] = d["y"]
        arrays[f"{split}__length"] = d["length"]
        arrays[f"{split}__start"] = d["start"]
        arrays[f"{split}__end"] = d["end"]
        arrays[f"{split}__fund"] = np.asarray(d["fund"])
        arrays[f"{split}__window"] = np.asarray(d["window"])
        arrays[f"{split}__sample_type"] = np.asarray(d["sample_type"])
        for ci, lens in enumerate(d["gt_lengths_by_class"]):
            arrays[f"{split}__gt_len_{ci}"] = np.asarray(lens, dtype=np.int64)
        meta.setdefault("counts", {})[split] = {
            "n_samples": int(len(d["y"])),
            "n_windows": int(len(set(d["window"]))),
            "n_funds": int(len(set(d["fund"]))),
            "n_gt_segments": int(sum(len(v) for v in d["gt_lengths_by_class"])),
            "n_gt_by_class": [int(len(v)) for v in d["gt_lengths_by_class"]],
            "n_mixed": int(np.sum(d["y"] == 3)),
        }
        print(
            f"  {split}: samples={len(d['y'])} windows={meta['counts'][split]['n_windows']} "
            f"funds={meta['counts'][split]['n_funds']} "
            f"gt={meta['counts'][split]['n_gt_segments']} by_class={meta['counts'][split]['n_gt_by_class']} "
            f"mixed={meta['counts'][split]['n_mixed']}"
        )
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(out)
    out.with_name(out.stem + ".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"結果 → {out} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
