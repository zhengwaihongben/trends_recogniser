"""把一檔基金的可用歷史切成數個 20–30 個月的窗口，逐窗抓取累計淨值。

用法（PowerShell，記得把 Library\\bin 放進 PATH）：
    python -X utf8 scripts\\fetch_windows.py 004320 016500 --dry-run
    python -X utf8 scripts\\fetch_windows.py 004320 016500

每個窗口寫成 data/non_labelled/<code>_<起YYYYMMDD>_<迄YYYYMMDD>.csv，
與標注入口（annotate_gui）用完全相同的資料層與檔名規則。
窗口之間不重疊，除非檔案本來就只是較短的部分歷史。
"""

from __future__ import annotations

import argparse
import calendar
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trendseg import dataio, fetch  # noqa: E402


def month_index(d: date) -> int:
    return d.year * 12 + (d.month - 1)


def month_start(idx: int) -> date:
    return date(idx // 12, idx % 12 + 1, 1)


def month_end(idx: int) -> date:
    y, m = idx // 12, idx % 12 + 1
    return date(y, m, calendar.monthrange(y, m)[1])


def plan_windows(first: date, last: date, *, min_months: int, max_months: int,
                 max_windows: int) -> list[tuple[date, date]]:
    total = month_index(last) - month_index(first) + 1
    if total <= 0:
        return []
    upper = max(1, -(-total // max_months))          # 每窗不超過 max_months 至少要幾窗
    lower = total // min_months if total >= min_months else 1
    n = max(1, min(upper, max(lower, 1)))
    n = min(n, max_windows)
    base = month_index(first)
    bounds = [base + round(i * total / n) for i in range(n + 1)]
    out: list[tuple[date, date]] = []
    for i in range(n):
        start = first if i == 0 else month_start(bounds[i])
        end = last if i == n - 1 else month_end(bounds[i + 1] - 1)
        if end >= start:
            out.append((start, end))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="把基金歷史切成 20–30 個月的窗口並逐窗抓取淨值")
    ap.add_argument("codes", nargs="+", help="基金代碼")
    ap.add_argument("--min-months", type=int, default=20)
    ap.add_argument("--max-months", type=int, default=30)
    ap.add_argument("--max-windows", type=int, default=5, help="每檔最多幾個窗口（保留最近的）")
    ap.add_argument("--start-floor", default=None, help="最早只抓到這一天（YYYY-MM-DD）")
    ap.add_argument("--dry-run", action="store_true", help="只印計畫，不寫檔")
    ap.add_argument("--refresh", action="store_true", help="忽略快取重新抓全歷史")
    ap.add_argument("--force", action="store_true", help="檔案已存在也重抓")
    args = ap.parse_args(argv)

    cfg = dataio.load_config()
    raw_dir = dataio.get_raw_dir(cfg)
    floor = date.fromisoformat(args.start_floor) if args.start_floor else None

    written = 0
    skipped = 0
    failed: list[str] = []

    for code in args.codes:
        print(f"\n=== {code} ===")
        try:
            res = fetch.cached_nav(code, refresh=args.refresh)
        except Exception as exc:  # noqa: BLE001
            print(f"  抓取失敗：{exc}")
            failed.append(code)
            continue
        first, last = fetch.available_range(res.frame)
        if floor is not None and first < floor:
            first = floor
        print(f"  可用區間 {first}..{last}（{res.source}{'，快取' if res.from_cache else ''}）")

        wins = plan_windows(first, last, min_months=args.min_months,
                            max_months=args.max_months, max_windows=args.max_windows)
        if not wins:
            print("  沒有可用窗口")
            failed.append(code)
            continue
        for start, end in wins:
            target = raw_dir / dataio.raw_filename(code, start, end)
            sub = fetch.fetch_range(code, start, end)
            days = len(sub)
            months = (month_index(end) - month_index(start) + 1)
            flag = "" if days >= 2 else "  ← 資料不足"
            print(f"  {start}..{end}  {days:4d} 交易日  ~{months} 個月  -> {target.name}{flag}")
            if args.dry_run:
                continue
            if days < 2:
                print("    跳過（交易日不足）")
                skipped += 1
                continue
            if target.exists() and not args.force:
                print("    已存在，跳過（--force 可重抓）")
                skipped += 1
                continue
            try:
                fetch.write_nav_csv(sub, target)
                written += 1
            except Exception as exc:  # noqa: BLE001
                print(f"    寫檔失敗：{exc}")
                failed.append(code)

    print(f"\n完成：寫入 {written} 個窗口，跳過 {skipped}" + (f"，失敗 {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
