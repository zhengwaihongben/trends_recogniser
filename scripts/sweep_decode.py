"""解碼段數先驗掃描：同一個權重、不同 ``[decode].seg_prior_weight`` 的 dev/test 對照。

不重新訓練：載入既有 Stage 2 權重，對每個窗口**只算一次**逐日機率，再分別用
各權重解碼、評估。``dirdir_boundary_w05``（``boundary_weight=0.5``）與
``scripts/run_stage2.py`` 報告的主設定一致。

用法（專案根目錄）::

    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 -B ^
        scripts\\sweep_decode.py --seeds 0 1 2 --out docs/stage2_decode_sweep.json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trendseg import assets, baseline as bl  # noqa: E402
from trendseg.dataio import cfg_get, list_label_entries, load_config, load_window_nav  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.eval import evaluate_window  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.model import load_params  # noqa: E402

import run_stage2 as rs  # noqa: E402

#: 部署主設定：與 run_stage2 的 dir_boundary_w05 相同（boundary_weight=0.5）。
BOUNDARY_WEIGHT = 0.5
SPLITS = ("dev", "test")
DEFAULT_VARIANTS = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)


def _num(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _median(values):
    clean = [_num(v) for v in values]
    clean = [v for v in clean if v is not None]
    return statistics.median(clean) if clean else None


def _summary(rows: list[dict]) -> dict:
    s = rs._summarize(rows)
    return {
        "windows": len(rows),
        "micro_f1": _num((s.get("micro") or {}).get("f1")),
        "micro_precision": _num((s.get("micro") or {}).get("precision")),
        "micro_recall": _num((s.get("micro") or {}).get("recall")),
        "median_f1": _num(s.get("median_f1")),
        "median_count_ratio": _num(s.get("median_count_ratio")),
        "median_direction_rate": _num(s.get("median_direction_rate")),
        "tp": int((s.get("micro") or {}).get("tp") or 0),
        "fp": int((s.get("micro") or {}).get("fp") or 0),
        "fn": int((s.get("micro") or {}).get("fn") or 0),
    }


def _by_asset(rows: list[dict]) -> dict:
    """按 index / stock / fund 分組的 micro 指標。"""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(assets.asset_class(str(row.get("fund"))), []).append(row)
    return {k: _summary(v) for k, v in sorted(groups.items())}


def _decode_cfg(base: dict, weight: float, boundary_weight: float = BOUNDARY_WEIGHT) -> dict:
    out = copy.deepcopy(base)
    out.setdefault("decode", {})["seg_prior_weight"] = float(weight)
    out.setdefault("decode", {})["boundary_weight"] = float(boundary_weight)
    return out


def _select(rows: list[dict], asset: str | None) -> list[dict]:
    """只留下指定資產類別的窗口列（``None`` = 全部）。"""
    if not asset:
        return rows
    return [r for r in rows if assets.asset_class(str(r.get("fund"))) == asset]


def run(args) -> dict:
    cfg = load_config()
    entries = list_label_entries(cfg)
    codes = sorted({e.fund for e in entries})
    split_mode = (cfg_get(cfg, "split", "mode", default="md5") or "md5").strip().lower()
    split = bl.split_for_codes(codes, cfg=cfg, mode=split_mode)
    by_split = {name: [e for e in entries if e.fund in set(split[name])] for name in SPLITS}
    print(
        f"split_mode={split_mode} dev={len(by_split['dev'])} test={len(by_split['test'])} "
        f"variants={list(args.variants)}",
        flush=True,
    )

    results = []
    for seed in args.seeds:
        params_path = REPO_ROOT / args.params_template.format(seed=seed)
        if not params_path.exists():
            print(f"[skip] seed {seed}: 找不到 {params_path}", file=sys.stderr)
            continue
        params = load_params(params_path)
        per_split: dict[str, dict[str, list]] = {sp: {w: [] for w in args.variants} for sp in SPLITS}
        for sp in SPLITS:
            t0 = time.perf_counter()
            for entry in by_split[sp]:
                try:
                    nav = load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
                    index = nav.index
                    gold = load_labels(entry.path)
                    dirp, bnd = rs.window_probs(params, nav, cfg)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [skip] {entry.path.stem}: {exc}", file=sys.stderr)
                    continue
                for w in args.variants:
                    dcfg = _decode_cfg(cfg, w, args.boundary_weight)
                    segs = decode_segments(dirp, index, dcfg, bnd)
                    res = evaluate_window(index, segs, gold, dcfg)
                    per_split[sp][w].append(rs._row("w05", entry, index, res))
            print(f"  seed {seed} {sp}: {len(per_split[sp][args.variants[0]])} windows "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)

        rows = []
        for w in args.variants:
            dev_all = _select(per_split["dev"][w], args.asset)
            test_all = _select(per_split["test"][w], args.asset)
            dev = _summary(dev_all)
            test = _summary(test_all)
            rows.append({
                "seg_prior_weight": float(w),
                "dev": dev,
                "test": test,
                "dev_by_asset": _by_asset(dev_all),
                "test_by_asset": _by_asset(test_all),
            })
        results.append({"seed": int(seed), "params": str(params_path.relative_to(REPO_ROOT)),
                        "variants": rows})

    # 跨 seed 平均（dev 選參、test 只報）
    agg = []
    for idx, w in enumerate(args.variants):
        dev_f1 = [r["variants"][idx]["dev"]["micro_f1"] for r in results]
        test_f1 = [r["variants"][idx]["test"]["micro_f1"] for r in results]
        dev_cnt = [r["variants"][idx]["dev"]["median_count_ratio"] for r in results]
        test_cnt = [r["variants"][idx]["test"]["median_count_ratio"] for r in results]
        agg.append({
            "seg_prior_weight": float(w),
            "dev_micro_f1_mean": float(np.mean([v for v in dev_f1 if v is not None])),
            "test_micro_f1_mean": float(np.mean([v for v in test_f1 if v is not None])),
            "dev_count_ratio_mean": _median(dev_cnt),
            "test_count_ratio_mean": _median(test_cnt),
        })
    best = max(agg, key=lambda r: r["dev_micro_f1_mean"])
    print("\nweight   dev_F1   test_F1   dev_cnt  test_cnt")
    for r in agg:
        mark = "  <= dev best" if r is best else ""
        print(f"{r['seg_prior_weight']:>6.1f}  {r['dev_micro_f1_mean']:.4f}  "
              f"{r['test_micro_f1_mean']:.4f}   {r['dev_count_ratio_mean']:.3f}    "
              f"{r['test_count_ratio_mean']:.3f}{mark}")

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "split_mode": split_mode,
        "asset": args.asset,
        "boundary_weight": args.boundary_weight,
        "params_template": args.params_template,
        "seeds": list(args.seeds),
        "per_seed": results,
        "aggregate": agg,
        "dev_best": best,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="解碼段數先驗掃描（不重訓）")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--variants",
        type=float,
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        help="要掃的 [decode].seg_prior_weight 值",
    )
    parser.add_argument(
        "--params-template",
        default="artifacts/stage2_causal_seed{seed}_params.npz",
    )
    parser.add_argument("--asset", choices=["index", "stock", "fund"], help="只掃某類資產")
    parser.add_argument("--boundary-weight", type=float, default=BOUNDARY_WEIGHT)
    parser.add_argument("--out", default="docs/stage2_decode_sweep.json")
    args = parser.parse_args(argv)
    doc = run(args)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    atomic_write_text(out, json.dumps(doc, ensure_ascii=False, indent=2))
    print(f"\n寫入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
