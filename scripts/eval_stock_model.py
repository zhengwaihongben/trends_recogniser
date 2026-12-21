#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""評估股票專用模型（方案 A 混合解碼與 dense baseline 同窗比較）。

示例：
  python -X utf8 -B scripts/eval_stock_model.py --split dev
  python -X utf8 -B scripts/eval_stock_model.py --split test --out docs/stock_test_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from trendseg import segment_model as SM  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg import stock_eval as SE  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate stock trend model")
    p.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    p.add_argument("--manifest", default=None, help="預設讀 config [stock_split].freeze_file")
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--dense-dir", default=str(ROOT / "artifacts/stock"))
    p.add_argument("--segment-dir", default=str(ROOT / "artifacts/stock"))
    p.add_argument("--dense-params", nargs="*", default=None)
    p.add_argument("--segment-clf", nargs="*", default=None)
    p.add_argument("--tol", default="0,1,2,5")
    p.add_argument("--overrides", default=None, help="JSON dict，覆寫 [stock_decode] 參數")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def _json_default(o):
    try:
        return o.item()
    except AttributeError:
        return str(o)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = SC.load_stock_config(args.config)
    manifest_path = SS.manifest_path(cfg, args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = SC.manifest_entries(cfg, doc, splits=(args.split,))[args.split]
    dense_dir = Path(args.dense_dir)
    if not dense_dir.is_absolute():
        dense_dir = ROOT / dense_dir
    seg_dir = Path(args.segment_dir)
    if not seg_dir.is_absolute():
        seg_dir = ROOT / seg_dir
    dense_paths = args.dense_params or sorted(dense_dir.glob("dense_seed*_params.npz"))
    clf_paths = args.segment_clf or sorted(seg_dir.glob("segment_clf_seed*.pkl"))
    if not dense_paths:
        print(f"找不到 dense 參數：{dense_dir}", file=sys.stderr)
        return 1
    if not clf_paths:
        print(f"找不到段分類器：{seg_dir}", file=sys.stderr)
        return 1
    tol_days = tuple(int(x) for x in args.tol.split(",") if x.strip())
    overrides = json.loads(args.overrides) if args.overrides else None
    params = SE.load_dense_params(dense_paths)
    classifier = SM.load_ensemble(clf_paths)
    print(f"split={args.split} windows={len(entries)} dense={len(params)} clf={len(clf_paths)}")
    result = SE.evaluate_entries(
        entries, cfg, params, classifier, tol_days=tol_days, decode_overrides=overrides
    )
    s = result["summary"]
    print(
        f"\n=== hybrid ({s['n_windows']} windows) ==="
    )
    for tol in tol_days:
        print(
            f"  F1@{tol}: micro={s[f'micro_f1_t{tol}']:.4f} macro={s[f'macro_f1_t{tol}']:.4f} "
            f"median={s[f'median_f1_t{tol}']:.4f}"
        )
    print(
        f"  direction mean={s['direction_rate_mean']:.4f} count_ratio mean={s['count_ratio_mean']:.3f} "
        f"MAE mean={s['boundary_mae_mean']:.3f}"
    )
    for mk, mv in result["by_market"].items():
        print(
            f"  market {mk}: n={mv['n_windows']} microF1@5={mv['micro_f1_t5']:.4f} "
            f"macroF1@5={mv['macro_f1_t5']:.4f} dir={mv['direction_rate_mean']:.3f} "
            f"ratio={mv['count_ratio_mean']:.3f}"
        )
    print("\n=== dense baseline (same windows / same cfg) ===")
    for name, ds in result["dense_summary"].items():
        print(
            f"  {name}: n={ds.get('n_windows')} F1@5 micro={ds.get('micro_f1_t5')} "
            f"macro={ds.get('macro_f1_t5')} median={ds.get('median_f1_t5')} "
            f"dir={ds.get('direction_rate_mean')} ratio={ds.get('count_ratio_mean')} "
            f"MAE={ds.get('boundary_mae_mean')}"
        )
    if result["failed"]:
        print(f"  failed windows: {result['failed']}")
    out = Path(args.out) if args.out else ROOT / f"docs/stock_{args.split}_results.json"
    if not out.is_absolute():
        out = ROOT / out
    payload = {
        "split": args.split,
        "config": str(Path(args.config).name),
        "manifest": str(manifest_path.name),
        "dense_params": [str(p) for p in dense_paths],
        "segment_clf": [str(p) for p in clf_paths],
        "overrides": overrides,
        "tolerances": list(tol_days),
        **result,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
    print(f"結果 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
