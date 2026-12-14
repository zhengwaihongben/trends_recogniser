"""股票盲標上限樣本的三向比較：user vs GT、模型 vs GT、user vs 模型。

用法::

    python scripts/stock_ceiling_threeway.py \
        --manifest data/.tmp/stock_ceiling_manifest.json \
        --labels-dir data/.tmp/stock_ceiling/labels \
        --out data/.tmp/stock_ceiling_threeway.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gt_ceiling as G  # noqa: E402
import run_stage2 as R  # noqa: E402
from trendseg import dataio  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.model import load_params  # noqa: E402

TOLS = (0, 1, 2, 3, 5)
PARAMS = [REPO_ROOT / f"artifacts/stage2_causal_seed{i}_params.npz" for i in range(3)]


def pair_metrics(segs_a, segs_b, n):
    ba, bb = G._boundaries(segs_a), G._boundaries(segs_b)
    out = {"boundaries": {}}
    for tol in TOLS:
        k = G._match(ba, bb, tol)
        p = k / len(ba) if ba else 0.0
        r = k / len(bb) if bb else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        out["boundaries"][str(tol)] = {"matched": k, "precision": p, "recall": r, "f1": f1}
    da, db = G._day_labels(segs_a, n), G._day_labels(segs_b, n)
    both = [(x, y) for x, y in zip(da, db) if x != "unknown" and y != "unknown"]
    out["day_agreement"] = (sum(1 for x, y in both if x == y) / len(both)) if both else None
    out["count_ratio"] = (len(segs_b) / len(segs_a)) if segs_a else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", nargs="+", default=None,
                    help="權重 npz 清單（預設用部署的 artifacts/stage2_causal_seed{0,1,2}）")
    ap.add_argument("--setting", default="dir_boundary_w1",
                    choices=["deployed", "dir_only", "dir_boundary_w1", "dir_boundary_w05"],
                    help="模型解碼設定（deployed=config 現行 decode 預設；dir_boundary_w1 與 docs 舊報告可比）")
    args = ap.parse_args(argv)

    cfg = dataio.load_config()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    labels_dir = Path(args.labels_dir)
    params_paths = [Path(p) for p in args.params] if args.params else PARAMS
    plist = [load_params(p) for p in params_paths]
    rows = []
    for w in manifest["windows"]:
        nav = dataio.load_window_nav(w["fund"], w["start"], w["end"], cfg)
        index = pd.DatetimeIndex(pd.to_datetime(nav.index))
        n = len(index)
        gt_df = G.load_labels(G.ROOT / w["gt_label_file"])
        user_df = G.load_labels(labels_dir / Path(w["blind_nav_file"]).name)
        gt = G._segments_from_labels(gt_df, index)
        user = G._segments_from_labels(user_df, index)
        probs = [R.window_probs(p, nav, cfg) for p in plist]
        d = np.mean([np.asarray(x[0], dtype=np.float64) for x in probs], axis=0)
        b = np.mean([np.asarray(x[1], dtype=np.float64) for x in probs], axis=0)
        if args.setting == "deployed":
            model_segs = decode_segments(d, index, cfg, b)
        else:
            model_segs = R.decode_all(d, b, index, cfg)[args.setting]
        pos = {pd.Timestamp(ts).normalize(): i for i, ts in enumerate(index)}
        model = []
        for s, e, lab in model_segs:
            a = pos.get(pd.Timestamp(s).normalize())
            z = pos.get(pd.Timestamp(e).normalize())
            if a is not None and z is not None:
                model.append((a, z, str(lab)))
        model.sort()
        row = {
            "fund": w["fund"],
            "start": w["start"],
            "end": w["end"],
            "days": n,
            "gt_segments": len(gt),
            "user_segments": len(user),
            "model_segments": len(model),
            "user_vs_gt": pair_metrics(gt, user, n),
            "model_vs_gt": pair_metrics(gt, model, n),
            "user_vs_model": pair_metrics(model, user, n),
        }
        rows.append(row)
        print(
            f"{w['fund']} {w['start']}~{w['end']} GT{len(gt)} user{len(user)} model{len(model)} "
            f"ceiling@5={row['user_vs_gt']['boundaries']['5']['f1']:.3f} "
            f"model@5={row['model_vs_gt']['boundaries']['5']['f1']:.3f}",
            flush=True,
        )

    def macro(key, tol):
        vals = [r[key]["boundaries"][str(tol)]["f1"] for r in rows]
        return sum(vals) / len(vals)

    summary = {
        "n": len(rows),
        "pairs": {
            key: {
                "f1_macro": {str(t): round(macro(key, t), 4) for t in TOLS},
                "count_ratio_mean": round(
                    sum(r[key]["count_ratio"] for r in rows) / len(rows), 4
                ),
                "day_agreement_median": round(
                    sorted(r[key]["day_agreement"] for r in rows)[len(rows) // 2], 4
                ),
            }
            for key in ("user_vs_gt", "model_vs_gt", "user_vs_model")
        },
    }
    payload = {"summary": summary, "windows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
