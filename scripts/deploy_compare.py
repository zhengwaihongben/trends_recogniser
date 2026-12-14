"""比較「現行部署設定」與「dir_only」在各權重組的表現（不動部署 artifacts）。

解碼模式：
- ``deployed``：config 現行 decode（boundary_weight=0.05、percentile、band 4）
- ``dir_only``：忽略邊界機率（同 run_stage2 的 dir_only）
- ``dir_boundary_w1`` / ``dir_boundary_w05``：run_stage2 歷史可比設定（bw=1.0 / 0.5）

用法::

    python scripts/deploy_compare.py --split-mode asset \
        --params artifacts/stage2_causal_seed0_params.npz ... \
        --out data/.tmp/deploy_compare_old.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import run_stage2 as R  # noqa: E402
from trendseg import assets as A  # noqa: E402
from trendseg import baseline as bl  # noqa: E402
from trendseg import dataio as D  # noqa: E402
from trendseg import eval as E  # noqa: E402
from trendseg.decode import decode_segments  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402
from trendseg.model import load_params  # noqa: E402

SPLITS = ("dev", "test")
MODES = ("deployed", "dir_only", "dir_boundary_w1", "dir_boundary_w05")


def _ensemble(plist):
    base = R.window_probs

    def wrapped(params, nav_df, cfg):
        if isinstance(params, (list, tuple)):
            parts = [base(p, nav_df, cfg) for p in params]
            d = np.mean([np.asarray(p[0], dtype=np.float64) for p in parts], axis=0)
            b = np.mean([np.asarray(p[1], dtype=np.float64) for p in parts], axis=0)
            return d, b
        return base(params, nav_df, cfg)

    return wrapped


def _cfg_for(cfg, mode):
    out = copy.deepcopy(cfg)
    if mode == "deployed":
        return out
    dec = out.setdefault("decode", {})
    if mode == "dir_only":
        dec["boundary_weight"] = 0.0
    elif mode == "dir_boundary_w1":
        dec["boundary_weight"] = 1.0
    elif mode == "dir_boundary_w05":
        dec["boundary_weight"] = 0.5
    else:
        raise ValueError(mode)
    return out


def _f(v):
    return f"{v:.4f}" if isinstance(v, (int, float)) else "-"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="部署設定 vs dir_only 比較")
    ap.add_argument("--params", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-mode", default=None)
    args = ap.parse_args(argv)

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    codes = sorted({e.fund for e in entries})
    mode_split = (args.split_mode or R.cfg_get(cfg, "split", "mode", default="md5")).strip().lower()
    split = bl.split_for_codes(codes, cfg=cfg, mode=mode_split)
    by_split = {name: [e for e in entries if e.fund in set(split[name])] for name in SPLITS}

    paths = []
    for p in args.params:
        path = Path(p)
        if not path.is_absolute():
            path = REPO_ROOT / path
        paths.append(path)
    plist = [load_params(p) for p in paths]
    print(f"ensemble of {len(plist)}: {[p.name for p in paths]}", flush=True)

    R.window_probs = _ensemble(plist)  # type: ignore[assignment]
    cfgs = {mode: _cfg_for(cfg, mode) for mode in MODES}
    rows = {mode: {name: [] for name in SPLITS} for mode in MODES}
    for name in SPLITS:
        print(f"decoding {name} ({len(by_split[name])} windows) ...", flush=True)
        for entry in by_split[name]:
            try:
                nav_df = D.load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
                index = nav_df.index
                gold_df = load_labels(entry.path)
                d, b = R.window_probs(plist, nav_df, cfg)
            except Exception as exc:  # noqa: BLE001
                print(f"  [skip] {entry.path.stem}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            for mode in MODES:
                try:
                    segs = decode_segments(d, index, cfgs[mode], None if mode == "dir_only" else b)
                    res = E.evaluate_window(index, segs, gold_df, cfg)
                    rows[mode][name].append(R._row(mode, entry, index, res))
                except Exception as exc:  # noqa: BLE001
                    print(f"  [skip] {entry.path.stem} {mode}: {type(exc).__name__}: {exc}", file=sys.stderr)

    payload = {
        "params": [str(p) for p in paths],
        "split_mode": mode_split,
        "modes": {},
    }
    for mode in MODES:
        payload["modes"][mode] = {}
        for name in SPLITS:
            mrows = rows[mode][name]
            block = {"windows": len(mrows), "overall": R._summarize(mrows), "by_asset": {}, "rows": mrows}
            for ac in ("fund", "index", "stock"):
                sub = [r for r in mrows if A.asset_class(r["fund"], cfg) == ac]
                if sub:
                    block["by_asset"][ac] = {"windows": len(sub), "summary": R._summarize(sub)}
            payload["modes"][mode][name] = block
            s = block["overall"]
            micro = s.get("micro") or {}
            print(
                f"{mode:18s} {name:5s} microF1={_f(micro.get('f1'))} "
                f"P={_f(micro.get('precision'))} R={_f(micro.get('recall'))} "
                f"medF1={_f(s.get('median_f1'))} dir={_f(s.get('direction_rate_mean'))} "
                f"cnt={_f(s.get('median_count_ratio'))}",
                flush=True,
            )
            for ac, sub in block["by_asset"].items():
                m = sub["summary"].get("micro") or {}
                print(f"    {ac:5s} n={sub['windows']:2d} microF1={_f(m.get('f1'))}", flush=True)

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
