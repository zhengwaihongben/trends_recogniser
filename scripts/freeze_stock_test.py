# -*- coding: utf-8 -*-
"""建立／驗證股票 split 的 test 封存紀錄。

建立模式（預設）：
    python -X utf8 -B scripts/freeze_stock_test.py \\
        --manifest data/stock/split_v3.json \\
        --freeze data/stock/split_v3_test_freeze.json

驗證模式：
    python -X utf8 -B scripts/freeze_stock_test.py \\
        --manifest data/stock/split_v3.json \\
        --freeze data/stock/split_v3_test_freeze.json --verify

封存後會拒絕覆寫；驗證會檢查 freeze 紀錄的 canonical digest、manifest 的 test
窗口列、以及每個標籤檔／原始淨值檔的 sha256。封存規則寫在 freeze JSON 的
``rules`` 欄位。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import dataio as D  # noqa: E402
from trendseg import stock_split as SS  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402


def _path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="建立／驗證股票 test 封存紀錄")
    ap.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    ap.add_argument("--manifest", default=str(ROOT / "data/stock/split_v3.json"))
    ap.add_argument(
        "--freeze",
        default=str(ROOT / "data/stock/split_v3_test_freeze.json"),
    )
    ap.add_argument("--verify", action="store_true", help="只驗證，不建立")
    ap.add_argument(
        "--reason",
        default="v3 最終模型完成後封存 v3 test；不再用於任何模型、特徵、解碼或超參數選擇。",
    )
    args = ap.parse_args(argv)

    manifest_path = _path(args.manifest)
    freeze_path = _path(args.freeze)
    if not manifest_path.is_file():
        print(f"[ERROR] 找不到 manifest：{manifest_path}", file=sys.stderr)
        return 2
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.verify:
        if not freeze_path.is_file():
            print(f"[ERROR] 找不到 freeze 紀錄：{freeze_path}", file=sys.stderr)
            return 2
        freeze_doc = json.loads(freeze_path.read_text(encoding="utf-8"))
        try:
            info = SS.verify_test_freeze(freeze_doc, manifest_doc, root=ROOT)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(
            "PASS: {name} 封存完好；{n} symbols / {w} windows / {s} segments；"
            "sha256={h}".format(
                name=freeze_doc.get("name"),
                n=len(info["test_symbols"]),
                w=info["n_test_windows"],
                s=info["n_test_segments"],
                h=info["test_windows_sha256"],
            )
        )
        print(f"      symbols: {', '.join(info['test_symbols'])}")
        print(f"      freeze: {_rel(freeze_path)}")
        return 0

    if freeze_path.exists():
        print(
            f"[ERROR] 封存紀錄已存在，拒絕覆寫：{freeze_path}；"
            "如需檢查請用 --verify",
            file=sys.stderr,
        )
        return 2

    cfg = D.load_config(args.config)
    if not cfg:
        print(f"[ERROR] 讀不到設定：{args.config}", file=sys.stderr)
        return 2
    try:
        freeze_doc = SS.freeze_test_doc(
            manifest_doc,
            manifest_path=manifest_path,
            cfg=cfg,
            reason=args.reason,
            name=f"{manifest_doc.get('version', 'stock')}_test",
        )
        info = SS.verify_test_freeze(freeze_doc, manifest_doc, root=ROOT)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    atomic_write_text(
        freeze_path, json.dumps(freeze_doc, ensure_ascii=False, indent=2) + "\n"
    )
    nav_n = sum(1 for row in freeze_doc["test_windows"] if row.get("nav_file"))
    print(
        f"凍結 {freeze_doc['name']}：{freeze_doc['n_test_symbols']} symbols / "
        f"{freeze_doc['n_test_windows']} windows / {freeze_doc['n_test_segments']} segments "
        f"/ {freeze_doc['n_test_trading_days']} trading days"
    )
    print(
        f"  test_windows_sha256={freeze_doc['test_windows_sha256']}"
    )
    print(f"  原始淨值檔已封存 {nav_n}/{freeze_doc['n_test_windows']}")
    print(f"  freeze → {_rel(freeze_path)}")
    print(f"  驗證：python -X utf8 -B scripts/freeze_stock_test.py --verify "
          f"--manifest {_rel(manifest_path)} --freeze {_rel(freeze_path)}")
    return 0 if info.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
