"""用一組 npz 權重做集成評估（dev/test），不動部署 artifacts。

用法::

    python scripts/eval_ensemble.py \
        --params data/.tmp/stage2_ext_seed0_params.npz ... \
        --out data/.tmp/ext_ensemble_eval.json

流程與 ``run_stage2.py`` 相同（同一份 config、同一個 split、同一組解碼設定），
差別只在「多個 params 的機率取平均再解碼」。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402

import run_stage2 as R  # noqa: E402
from trendseg import baseline as bl  # noqa: E402
from trendseg.dataio import list_label_entries, load_config  # noqa: E402
from trendseg.model import load_params  # noqa: E402

SPLITS = ("train", "dev", "test")


def _ensemble_params(plist):
    base = R.window_probs

    def wrapped(params, nav_df, cfg):
        if isinstance(params, (list, tuple)):
            parts = [base(p, nav_df, cfg) for p in params]
            d = np.mean([np.asarray(p[0], dtype=np.float64) for p in parts], axis=0)
            b = np.mean([np.asarray(p[1], dtype=np.float64) for p in parts], axis=0)
            return d, b
        return base(params, nav_df, cfg)

    return wrapped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="npz 權重集成評估")
    ap.add_argument("--params", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-mode", default=None)
    args = ap.parse_args(argv)

    cfg = load_config()
    entries = list_label_entries(cfg)
    if not entries:
        print("找不到任何標注窗口", file=sys.stderr)
        return 1
    codes = sorted({e.fund for e in entries})
    mode = (args.split_mode or R.cfg_get(cfg, "split", "mode", default="md5")).strip().lower()
    split = bl.split_for_codes(codes, cfg=cfg, mode=mode)
    by_split = {name: [e for e in entries if e.fund in set(split[name])] for name in SPLITS}

    paths = []
    for p in args.params:
        path = Path(p)
        if not path.is_absolute():
            path = REPO_ROOT / path
        paths.append(path)
    plist = [load_params(p) for p in paths]
    print(f"ensemble of {len(plist)} models: {[p.name for p in paths]}")

    R.window_probs = _ensemble_params(plist)  # type: ignore[assignment]
    payload = {
        "params": [str(p) for p in paths],
        "split_mode": mode,
        "splits": {},
    }
    for name in SPLITS:
        print(f"decoding {name} ({len(by_split[name])} windows) ...", flush=True)
        block = R.evaluate_split(plist, by_split[name], cfg)
        payload["splits"][name] = R.split_block(block, split[name])

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in SPLITS:
        b = payload["splits"][name]
        for setting in R.SETTING_NAMES:
            s = (b.get("settings", {}).get(setting) or {}).get("summary", {})
            micro = s.get("micro") or {}
            print(
                f"{name:5s} {setting:18s} F1={micro.get('f1')} "
                f"P={micro.get('precision')} R={micro.get('recall')} "
                f"dir={s.get('direction_rate_mean')} cnt={s.get('count_ratio_median')}"
            )
    print(f"寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
