# -*- coding: utf-8 -*-
"""建立／刷新股票專用 split v1 manifest（`data/stock/split_v1.json`）。

- 第一次執行：依 `[stock_split]` 產生 symbol-disjoint 的 A/US 分層切分並寫檔。
- 之後執行：預設沿用凍結的 `by_symbol`，只刷新窗口列（補新標注窗口）；
  若出現未凍結的新符號會拒絕，需 `--force` 重新產生 split 版本。
- `--force` 會重算 split（可能改變 test 符號，僅在開發初期使用）。

用法::

    python -X utf8 scripts/build_stock_manifest.py [--config config.stock.toml] [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import dataio as D  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="建立／刷新股票 split v1 manifest")
    ap.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    ap.add_argument("--out", default=None, help="manifest 路徑（預設 config freeze_file）")
    ap.add_argument("--force", action="store_true", help="重新產生 split（可能改動 test 符號）")
    args = ap.parse_args(argv)

    cfg = D.load_config(args.config)
    if not cfg:
        print(f"[ERROR] 讀不到設定：{args.config}", file=sys.stderr)
        return 2
    try:
        doc = SS.build_manifest(cfg, force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    path = SS.manifest_path(cfg, args.out)
    if path.exists() and not args.force:
        old = None
        try:
            import json

            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            old = None
        if old is not None:
            changed_test = set(old.get("split", {}).get("test", [])) != set(doc["split"]["test"])
            if changed_test:
                print("[ERROR] refresh 改變了 test 符號，請檢查", file=sys.stderr)
                return 2
    SS.write_manifest(doc, path)

    rows = doc["windows"]
    print(f"manifest → {path}")
    for name in SS.SPLITS:
        syms = doc["split"][name]
        wins = [r for r in rows if r["split"] == name]
        by_market = {
            m: len([s for s in syms if SS.market_of(s) == m]) for m in ("A", "US")
        }
        segs = sum(r["segments"] for r in wins)
        days = sum(r["trading_days"] for r in wins)
        print(
            f"  {name:5s}: {len(syms):2d} symbols {by_market}  "
            f"{len(wins):2d} windows  {segs:5d} segments  {days:6d} days"
        )
        print(f"         {', '.join(syms)}")
    train_segs = sum(r["segments"] for r in rows if r["split"] == "train")
    train_days = sum(r["trading_days"] for r in rows if r["split"] == "train")
    density = 100.0 * train_segs / train_days if train_days else 0.0
    print(f"train segments/100 days = {density:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
