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

用法：
    python -X utf8 scripts/trim_raw_window.py            # 就地截斷
    python -X utf8 scripts/trim_raw_window.py --dry-run  # 只看會刪幾列
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trendseg import dataio  # noqa: E402

MIN_DATE = "2024-01-01"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-date", default=MIN_DATE)
    ap.add_argument("--funds", nargs="*", default=None, help="只處理這些基金代碼（預設全部）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = dataio.load_config()
    raw_dir = dataio.get_raw_dir(cfg)
    cut = pd.Timestamp(args.min_date)
    funds = args.funds or dataio.list_raw_funds(cfg=cfg)
    print(f"raw_dir={raw_dir}  funds={len(funds)}  cutoff={cut.date()}  dry_run={args.dry_run}")

    changed = 0
    for code in funds:
        path = dataio.raw_csv_path(code, cfg=cfg)
        df = pd.read_csv(path, encoding="utf-8-sig")
        date_col = [c for c in df.columns if c.strip().lower() == "date"][0]
        dates = pd.to_datetime(df[date_col])
        keep = dates >= cut
        dropped = int((~keep).sum())
        if dropped == 0:
            print(f"  {code}: {len(df):5d} 列，已在視窗內")
            continue
        out = df.loc[keep]
        print(f"  {code}: {len(df):5d} → {len(out):5d} 列（刪 {dropped} 列，起始 {out[date_col].iloc[0]}）")
        if not args.dry_run:
            out.to_csv(path, index=False, encoding="utf-8-sig")
        changed += 1

    print(f"完成：{changed} 檔{'（未寫入）' if args.dry_run else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
