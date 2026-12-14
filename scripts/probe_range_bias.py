# -*- coding: utf-8 -*-
"""掃描「解碼前把 range 機率放大 f 倍」對段級 F1 的影響（唯讀，不改模型/設定）。

動機：逐日層面 range 召回只有 ~57%（p_range 均值 0.49），解碼後段錯誤幾乎全是
range↔up/down。若不重訓，唯一能改的旋鈕是進 DP 前的機率偏置：把 p_range 乘上
f 再正規化，看段級 boundary F1、方向率、段數比怎麼動。

用法::

    python scripts/probe_range_bias.py
    python scripts/probe_range_bias.py --out docs/range_bias_sweep.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import tools.predict_logic as PL  # noqa: E402
import trendseg.dataio as D  # noqa: E402
import trendseg.eval as E  # noqa: E402
from trendseg.baseline import stage0_split  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

FACTORS = (1.0, 1.2, 1.4, 1.8, 2.2, 2.8)


def _load(entries, funds: set[str], cfg) -> list[dict]:
    out = []
    for e in entries:
        if e.fund not in funds:
            continue
        try:
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
            r = PL.infer(nav, "stage2", None, cfg, ensemble=True)
        except Exception:  # noqa: BLE001
            continue
        out.append(
            {
                "fund": e.fund,
                "window": f"{e.start}~{e.end}",
                "index": r["index"],
                "dir_probs": np.asarray(r["dir_probs"], dtype=float),
                "bnd_probs": np.asarray(r["bnd_probs"], dtype=float),
                "gold": load_labels(e.path),
                "cfg": r["cfg"],
            }
        )
    return out


def _biased(probs: np.ndarray, f: float) -> np.ndarray:
    if f == 1.0:
        return probs
    p = probs.copy()
    p[:, 2] *= f
    return p / p.sum(axis=1, keepdims=True)


def _eval(pool: list[dict], f: float, cfg) -> dict:
    rows = []
    for item in pool:
        probs = _biased(item["dir_probs"], f)
        segs = decode_segments(
            probs, item["index"], item["cfg"], boundary_probs=item["bnd_probs"]
        )
        m = E.evaluate_window(item["index"], segs, item["gold"], cfg)
        rows.append(
            {
                "f1": m["f1"],
                "precision": m["precision"],
                "recall": m["recall"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "count_ratio": m["count_ratio"],
                "direction": m["direction"],
            }
        )
    agg = E.aggregate(rows)
    return {
        "factor": f,
        "windows": agg["windows"],
        "micro_f1": agg["micro"]["f1"],
        "precision": agg["micro"]["precision"],
        "recall": agg["micro"]["recall"],
        "macro_f1": agg["macro_boundary_f1"],
        "count_ratio_median": agg["count_ratio_median"],
        "direction_rate": agg["direction_rate_mean"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "range_bias_sweep.json"))
    args = ap.parse_args()

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    split = stage0_split(sorted({e.fund for e in entries}))
    result = {"factors": list(FACTORS), "splits": {}}
    for name in ("dev", "test"):
        pool = _load(entries, set(split[name]), cfg)
        rows = [_eval(pool, f, cfg) for f in FACTORS]
        result["splits"][name] = rows
        for r in rows:
            print(
                f"{name} f={r['factor']:.1f}: F1={r['micro_f1']:.4f} "
                f"P={r['precision']:.4f} R={r['recall']:.4f} 段數比={r['count_ratio_median']:.3f} 方向={r['direction_rate']:.3f}"
            )

    out = Path(args.out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
