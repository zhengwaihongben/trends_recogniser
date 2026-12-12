"""把 data/non_labelled 的原始淨值截到共同的「分析視窗起點」（預設 2024-01-01）。

為什麼需要這一步
----------------
fund_analyzer 的 fetch_nav 會依「開始日期」決定輸出檔的長度：有人用全歷史抓過一次之後，
上游 CSV 就變成 2013-12-10 起（000369 3112 列）。但本專案的人工標注、gold 檔、
prelabel 的參數掃描都是在 2024-01-01 之後的視窗上做的。視窗不一致會讓：
  * validate() 報 incomplete（gold 從 2024-04 起，資料從 2013 起）
  * prelabel 段數暴增（12 年歷史本來就該有 40+ 段）
  * 測試期望值（8–25 段）失效

所以把「分析視窗」明確化成資料層約定：data/non_labelled 一律從 min_date 起算。
要換視窗，改這裡的 MIN_DATE 並一併重標 gold。

**預設只報告、不寫任何檔**（review #19：這一步以前會無備份就地截斷原始淨值，
2024 年前的歷史一旦被砍就救不回來）。真的想寫，必須同時給 ``--write``：

    python -X utf8 scripts\\trim_raw_window.py                 # 只報告會刪幾列（預設）
    python -X utf8 scripts\\trim_raw_window.py --write         # 寫到 data/trimmed/（不動原始檔）
    python -X utf8 scripts\\trim_raw_window.py --write --in-place
                                                              # 就地覆寫，覆寫前先備份

``--in-place`` 之前一律走 `trendseg.fileio.backup_with_stamp()`，原始檔會留下帶 UTC
時間戳的 ``<name>.<stamp>.bak``（不會被下一次執行蓋掉）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from trendseg import dataio  # noqa: E402
from trendseg.fileio import atomic_write_csv, backup_with_stamp  # noqa: E402

MIN_DATE = "2024-01-01"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "trimmed"


def _date_column(df: pd.DataFrame) -> str:
    """找日期欄（大小寫／前後空白不敏感）；找不到就報錯，不猜。"""
    for col in df.columns:
        if str(col).strip().lower() == "date":
            return col
    raise ValueError(f"找不到 date 欄（實際欄位：{list(df.columns)}）")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-date", default=MIN_DATE)
    ap.add_argument("--funds", nargs="*", default=None, help="只處理這些基金代碼（預設全部）")
    ap.add_argument(
        "--write",
        action="store_true",
        help="真的寫檔（預設只報告會刪幾列，不寫任何檔）",
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="就地覆寫原始檔（需 --write；覆寫前自動備份成帶時間戳的 .bak）",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help=f"不就地覆寫時的輸出目錄（預設 {DEFAULT_OUT_DIR}）",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="（相容舊參數）只報告；等於不加 --write",
    )
    args = ap.parse_args(argv)

    if args.in_place and not args.write:
        print(
            "參數錯誤：--in-place 會覆寫原始淨值，必須同時給 --write"
            "（預設只報告；不加 --in-place 則寫到 --out-dir）",
            file=sys.stderr,
        )
        return 2

    write = bool(args.write) and not args.dry_run
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    cfg = dataio.load_config()
    raw_dir = dataio.get_raw_dir(cfg)
    cut = pd.Timestamp(args.min_date)
    funds = args.funds or dataio.list_raw_funds(cfg=cfg)
    mode = (
        "in-place（覆寫前備份）"
        if write and args.in_place
        else (f"write → {out_dir}" if write else "report-only（不寫檔）")
    )
    print(
        f"raw_dir={raw_dir}  funds={len(funds)}  cutoff={cut.date()}  mode={mode}"
    )

    changed = 0
    total_dropped = 0
    failed = 0
    for code in funds:
        path = dataio.raw_csv_path(code, cfg=cfg)
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
            date_col = _date_column(df)
            dates = pd.to_datetime(df[date_col])
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            failed += 1
            print(f"  [skip] {code}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        keep = dates >= cut
        dropped = int((~keep).sum())
        if dropped == 0:
            print(f"  {code}: {len(df):5d} 列，已在視窗內")
            continue
        out = df.loc[keep]
        total_dropped += dropped
        changed += 1
        print(
            f"  {code}: {len(df):5d} → {len(out):5d} 列"
            f"（刪 {dropped} 列，起始 {out[date_col].iloc[0]}）"
        )
        if not write:
            continue
        try:
            if args.in_place:
                backup = backup_with_stamp(path)
                print(f"    備份：{backup.name}")
                target = path
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                target = out_dir / path.name
            atomic_write_csv(out, target)
        except OSError as exc:
            failed += 1
            print(f"  [write failed] {code}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

    print(
        f"完成：{changed} 檔需截斷、共刪 {total_dropped} 列"
        f"{'' if write else '（report-only：未寫入任何檔案；要寫請加 --write）'}"
        f"{f'、失敗 {failed} 檔' if failed else ''}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
