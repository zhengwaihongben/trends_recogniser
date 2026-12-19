"""把「純個股」檔案複製到股票專用資料夾（預設 data/stock），主語料不動。

- 來源：主 config.toml 的 raw_dir / label_dir / retired_dir。
- 目的：config.stock.toml 的同名目錄（data/stock/non_labelled、data/stock/labelled、...）。
- 只複製個股（asset_class == "stock" 且不在美股 ETF 名單）；基金、指數、ETF 一律略過。
- 預設 dry-run；加 --apply 才寫入。內容相同（逐位元組）的檔案不重複複製。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import assets as A, dataio as D

# asset_class 只看代碼形狀，美股 ETF 會被判成 stock，這裡明列排除。
ETF_TICKERS = frozenset(
    {
        "ARKK",
        "FXI",
        "GLD",
        "IWM",
        "KWEB",
        "QQQ",
        "SMH",
        "SPY",
        "USO",
        "XBI",
        "XLE",
        "XLF",
        "XLK",
    }
)


def is_individual_stock(code: str, cfg: dict) -> bool:
    return A.asset_class(code, cfg) == "stock" and code.upper() not in ETF_TICKERS


def _code_from_name(name: str) -> str:
    return name.rsplit("_", 2)[0]


def plan_copy(src_dir: Path, dst_dir: Path, cfg: dict) -> tuple[list[tuple[Path, Path]], Counter]:
    ops: list[tuple[Path, Path]] = []
    skipped: Counter = Counter()
    for f in sorted(Path(src_dir).glob("*.csv")):
        code = _code_from_name(f.name)
        cls = A.asset_class(code, cfg)
        if not is_individual_stock(code, cfg):
            skipped[cls if code.upper() not in ETF_TICKERS else "etf"] += 1
            continue
        target = Path(dst_dir) / f.name
        if target.exists() and target.read_bytes() == f.read_bytes():
            skipped["unchanged"] += 1
            continue
        ops.append((f, target))
    return ops, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="同步純個股檔案到股票專用資料夾（預設 dry-run）")
    ap.add_argument("--src-config", default=str(ROOT / "config.toml"))
    ap.add_argument("--dst-config", default=str(ROOT / "config.stock.toml"))
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)

    src_cfg = D.load_config(args.src_config)
    dst_cfg = D.load_config(args.dst_config)
    if not dst_cfg:
        print(f"[ERROR] 讀不到目的設定：{args.dst_config}")
        return 2

    total = 0
    for kind, get_dir in (
        ("non_labelled", D.get_raw_dir),
        ("labelled", D.get_label_dir),
        ("retired_raw", D.get_retired_dir),
    ):
        src_dir = get_dir(src_cfg)
        dst_dir = get_dir(dst_cfg)
        if src_dir.resolve() == dst_dir.resolve():
            print(f"[skip] {kind}：來源與目的相同 → {src_dir}")
            continue
        ops, skipped = plan_copy(src_dir, dst_dir, src_cfg)
        print(
            f"{kind}：待複製 {len(ops)} 檔；略過 {dict(skipped)}；"
            f"{src_dir} → {dst_dir}"
        )
        total += len(ops)
        if args.apply:
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src, dst in ops:
                shutil.copy2(src, dst)

    if args.apply:
        print(f"已複製 {total} 檔")
    else:
        print(f"dry-run：共 {total} 檔待複製（加 --apply 寫入）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
