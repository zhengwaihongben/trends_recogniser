"""比較 base（部署 3 seeds）與 ext（振幅/位置特徵）的集成評估結果。

用法::

    python scripts/feature_ext_report.py \
        --base data/.tmp/base_ensemble_eval.json \
        --ext data/.tmp/ext_ensemble_eval.json \
        --base-probe docs/range_prob_probe.json \
        --ext-probe data/.tmp/ext_range_prob_probe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = (
    ("micro_f1", "micro.f1"),
    ("micro_p", "micro.precision"),
    ("micro_r", "micro.recall"),
    ("median_f1", "median_f1"),
    ("dir", "direction_rate_mean"),
    ("cnt", "count_ratio_median"),
)


def _get(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _row(block: dict, setting: str = "dir_only") -> dict:
    summary = (block.get("settings", {}).get(setting) or {}).get("summary", {})
    return {name: _get(summary, dotted) for name, dotted in FIELDS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--base-probe", default=None)
    ap.add_argument("--ext-probe", default=None)
    args = ap.parse_args(argv)

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    ext = json.loads(Path(args.ext).read_text(encoding="utf-8"))
    for name in ("dev", "test"):
        b = _row(base["splits"][name])
        e = _row(ext["splits"][name])
        print(f"[{name}] dir_only")
        for key in ("micro_f1", "micro_p", "micro_r", "median_f1", "dir", "cnt"):
            bv, ev = b.get(key), e.get(key)
            if bv is None or ev is None:
                print(f"  {key:9s} base={bv} ext={ev}")
                continue
            mark = "▲" if ev - bv > 0.002 else ("▼" if ev - bv < -0.002 else "=")
            print(f"  {key:9s} base={bv:.4f} ext={ev:.4f} delta={ev - bv:+.4f} {mark}")
        # 每窗 F1 分布（有 median 就夠）

    if args.base_probe and args.ext_probe:
        pb = json.loads(Path(args.base_probe).read_text(encoding="utf-8"))
        pe = json.loads(Path(args.ext_probe).read_text(encoding="utf-8"))
        for split in ("dev", "test"):
            for label in ("argmax", "best"):
                bs = pb["splits"][split].get(label)
                es = pe["splits"][split].get(label)
                if not bs or not es:
                    continue
                print(f"[{split}] {label} range_recall base={bs['per_class']['range']['recall']:.4f} "
                      f"ext={es['per_class']['range']['recall']:.4f} | up {bs['per_class']['up']['recall']:.4f}"
                      f"->{es['per_class']['up']['recall']:.4f} | macro_f1 {bs['macro_f1_3class']:.4f}"
                      f"->{es['macro_f1_3class']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
