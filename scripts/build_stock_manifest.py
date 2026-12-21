# -*- coding: utf-8 -*-
"""建立／刷新股票專用 split manifest（`[stock_split].freeze_file`）。

- 第一次執行：`freeze_file` 不存在但 `base_file` 存在時，沿用上一版凍結的
  `by_symbol`（保留同一批 train/dev/test 符號分組），之後依新補標窗口刷新。
- 兩者都不存在：依 `[stock_split]` 產生 symbol-disjoint 的 A/US 分層切分。
- 之後執行：預設沿用凍結的 `by_symbol`，只刷新窗口列（補新標注窗口）；
  若出現未凍結的新符號會拒絕，需 `--force` 重新產生 split 版本。
- `--force` 會重算 split（可能改變 test 符號，僅在開發初期使用）。
- `--plan` 以批次計畫的 ``by_symbol`` 建立新版本 manifest（例如 v3 加入新
  symbol 時）；需同時給 ``--out`` 與 ``--version``，且不會覆寫既有檔。等全部
  計畫窗口都標注完成、驗證 0 error 後再用。

用法::

    python -X utf8 scripts/build_stock_manifest.py [--config config.stock.toml] [--force]
    python -X utf8 scripts/build_stock_manifest.py --plan data/stock/split_v3_plan.json \\
        --out data/stock/split_v3.json --version stock_split_v3
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import dataio as D  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="建立／刷新股票 split manifest")
    ap.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    ap.add_argument("--out", default=None, help="manifest 路徑（預設 config freeze_file）")
    ap.add_argument("--force", action="store_true", help="重新產生 split（可能改動 test 符號）")
    ap.add_argument(
        "--plan",
        default=None,
        help="以批次 split 計畫的 by_symbol 建立新版本（需 --out 與 --version，不覆寫既有檔）",
    )
    ap.add_argument("--version", default=None, help="覆寫 [stock_split].version（新版本識別字）")
    args = ap.parse_args(argv)

    cfg = D.load_config(args.config)
    if not cfg:
        print(f"[ERROR] 讀不到設定：{args.config}", file=sys.stderr)
        return 2

    mcfg = copy.deepcopy(cfg)
    if args.version:
        mcfg.setdefault("stock_split", {})["version"] = args.version

    plan_path = None
    if args.plan:
        if not args.out or not args.version:
            print("[ERROR] --plan 需要同時提供 --out 與 --version", file=sys.stderr)
            return 2
        if args.force:
            print("[ERROR] --plan 不可與 --force 併用", file=sys.stderr)
            return 2
        plan_path = Path(args.plan)
        if not plan_path.is_absolute():
            plan_path = ROOT / plan_path
        if not plan_path.exists():
            print(f"[ERROR] 找不到 split 計畫：{plan_path}", file=sys.stderr)
            return 2
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        if out_path.exists():
            print(
                f"[ERROR] 新版本 manifest 已存在：{out_path}；請改用一般模式刷新",
                file=sys.stderr,
            )
            return 2
        try:
            plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[ERROR] 讀不到 split 計畫：{exc}", file=sys.stderr)
            return 2
        if not isinstance(plan_doc.get("by_symbol"), dict):
            print("[ERROR] split 計畫缺少 by_symbol", file=sys.stderr)
            return 2
        mcfg.setdefault("stock_split", {})
        mcfg["stock_split"]["freeze_file"] = str(out_path)
        mcfg["stock_split"]["base_file"] = str(plan_path)
        # 讓 manifest_path() 指向新檔；build_manifest 會以 base_file 的 by_symbol 為底
        cfg = copy.deepcopy(mcfg)

    try:
        doc = SS.build_manifest(mcfg, force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    path = SS.manifest_path(mcfg, args.out)
    if path.exists() and not args.force:
        old = None
        try:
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
