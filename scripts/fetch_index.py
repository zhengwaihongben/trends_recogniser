"""批次抓「上證／深證／滬深300／創業板」指數日線 → `data/non_labelled/<KEY>_<起>_<迄>.csv`。

指數歷史很長，一次抓全會超過騰訊端點單次 640 筆的上限（且回的是「範圍內最後
640 筆」），所以這裡用**切窗**：從 `--start` 起、以 1 月 1 日為對齊邊界、每
`--years` 年一段，最後一段到 `--end`。每段走一次
`trendseg.fetch_index.fetch_index_daily()`（內部已會自動往回翻頁補滿該段）。

例：`--start 2010-01-01 --years 2` → 2010-01-01..2011-12-31、
2012-01-01..2013-12-31、…、2024-01-01..<end>（共 8 段）。

寫檔檔名用**實際首尾交易日**（不是請求日），與基金淨值檔一致：
`data/non_labelled/SH000001_20100518_20111230.csv`。已存在且未 `--force`
就跳過。

用法：
    python -X utf8 scripts/fetch_index.py --all --start 2010-01-01 --years 2
    python -X utf8 scripts/fetch_index.py SH000001 sz399006 --years 3
    python -X utf8 scripts/fetch_index.py --all --dry-run

exit code：任何一窗真失敗 → 1；全部成功（含略過）→ 0。
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

# 讓「從別的工作目錄呼叫」也 import 得到 trendseg
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import dataio, fetch  # noqa: E402
from trendseg import fetch_index  # noqa: E402

DEFAULT_START = "2010-01-01"
DEFAULT_YEARS = 2
RETRY_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 60.0


def split_windows(start: date, end: date, years: int) -> list[tuple[date, date]]:
    """切窗：1 月 1 日為對齊邊界、每 `years` 年一段，最後一段截到 `end`。

    `start` 不是 1 月 1 日時，第一段就從 `start` 起、仍收在該段年份的 12-31。
    """
    if years < 1:
        raise ValueError(f"每段年數必須 >= 1（實際 {years}）")
    if start > end:
        return []

    windows: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        window_end = date(cursor.year + years - 1, 12, 31)
        if window_end > end:
            window_end = end
        windows.append((cursor, window_end))
        if window_end >= end:
            break
        cursor = date(window_end.year + 1, 1, 1)
    return windows


def _fmt_span(span: tuple[date, date]) -> str:
    """`(start, end)` → `2010-01-01..2011-12-31`。"""
    return f"{span[0].isoformat()}..{span[1].isoformat()}"


def _display_path(path: Path) -> str:
    """盡量印相對專案根目錄的路徑（比較好讀）。"""
    try:
        return str(path.relative_to(dataio.PROJECT_ROOT))
    except ValueError:
        return str(path)


def _fetch_with_retry(key: str, span: tuple[date, date]):
    """抓一個窗口；失敗（多半是限流）等 60 秒重試，最多 3 次。"""
    last: fetch.FetchError | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            return fetch_index.fetch_index_daily(key, span[0], span[1])
        except fetch.FetchError as exc:
            last = exc
            if attempt < RETRY_ATTEMPTS:
                print(
                    f"  {key} {_fmt_span(span)} 抓取失敗（{exc}），"
                    f"{RETRY_WAIT_SECONDS:.0f} 秒後重試（{attempt + 1}/{RETRY_ATTEMPTS}）",
                    file=sys.stderr,
                )
                time.sleep(RETRY_WAIT_SECONDS)
    assert last is not None
    raise last


def _frame_span(frame) -> tuple[date, date]:
    """3 欄表的實際首尾日（`Date` 是 `YYYY-MM-DD` 字串）。"""
    first = dataio.as_day(str(frame["Date"].iloc[0]))
    last = dataio.as_day(str(frame["Date"].iloc[-1]))
    return first, last


def _resolve_codes(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    """`--all` 或位置參數 → 正規化後、去重保序的 key 清單。"""
    raw = list(fetch_index.INDEXES) if args.all else list(args.codes)
    if not raw:
        parser.print_usage(sys.stderr)
        print("錯誤：沒有指定任何指數代碼（位置參數或 --all）", file=sys.stderr)
        return []
    codes: list[str] = []
    seen: set[str] = set()
    for item in raw:
        try:
            code = fetch_index.normalize_key(item)
        except fetch.FetchError as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            continue
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fetch_index.py",
        description=(
            "抓指數日線（上證／深證成指／滬深300／創業板指）並寫入 "
            "data/non_labelled/<KEY>_<實際起>_<實際迄>.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("codes", nargs="*", metavar="CODE",
                        help=f"指數代碼（{' / '.join(fetch_index.INDEXES)}；大小寫不拘）")
    parser.add_argument("--all", action="store_true", help="四檔指數全抓")
    parser.add_argument("--start", metavar="YYYY-MM-DD", default=DEFAULT_START,
                        help=f"起始日（預設 {DEFAULT_START}）")
    parser.add_argument("--end", metavar="YYYY-MM-DD", default=None,
                        help="結束日（預設今天；晚於今天會 clamp 到今天）")
    parser.add_argument("--years", type=int, default=DEFAULT_YEARS, metavar="N",
                        help=f"每段約幾年（預設 {DEFAULT_YEARS}）")
    parser.add_argument("--dry-run", action="store_true", help="只印計畫，不抓不寫")
    parser.add_argument("--force", action="store_true",
                        help="同名檔已存在時覆寫（預設跳過）")
    args = parser.parse_args(argv)

    codes = _resolve_codes(args, parser)
    if not codes:
        return 1

    cfg = dataio.load_config()
    today = date.today()
    try:
        start = dataio.as_day(args.start)
        end = dataio.as_day(args.end) if args.end else today
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    if end > today:
        print(f"結束日期 {end} 晚於今天，已調整為 {today}")
        end = today
    if start > end:
        print(f"錯誤：開始日期 {start} 晚於結束日期 {end}", file=sys.stderr)
        return 1

    try:
        windows = split_windows(start, end, args.years)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    raw_dir = dataio.get_raw_dir(cfg)

    print(
        f"計畫：{len(codes)} 檔 × {len(windows)} 窗（每段 {args.years} 年，"
        f"{start}..{end}）"
    )
    for code in codes:
        name = fetch_index.INDEX_NAMES[code]
        print(f"  {code} {name}：" + "、".join(_fmt_span(w) for w in windows))

    ok = skipped = 0
    failures: list[tuple[str, str, str]] = []
    if not args.dry_run:
        print()
    for code in codes:
        name = fetch_index.INDEX_NAMES[code]
        for span in windows:
            requested = _fmt_span(span)
            if args.dry_run:
                print(f"{code} {name}  請求 {requested}（dry-run，未抓取）")
                continue
            try:
                frame = _fetch_with_retry(code, span)
            except fetch.FetchError as exc:
                print(f"{code} {name}  請求 {requested}  失敗：{exc}", file=sys.stderr)
                failures.append((code, requested, str(exc)))
                continue

            first, last = _frame_span(frame)
            target = raw_dir / dataio.raw_filename(code, first, last)
            if target.exists() and not args.force:
                print(
                    f"{code} {name}  請求 {requested}  實際 {first}..{last}  "
                    f"{len(frame)} 筆  已存在，略過  {_display_path(target)}"
                )
                skipped += 1
                continue
            try:
                path = fetch.write_nav_csv(frame, target)
            except (fetch.FetchError, OSError) as exc:
                print(f"{code} {name}  請求 {requested}  寫檔失敗：{exc}", file=sys.stderr)
                failures.append((code, requested, str(exc)))
                continue
            print(
                f"{code} {name}  請求 {requested}  實際 {first}..{last}  "
                f"{len(frame)} 筆  → {_display_path(path)}"
            )
            ok += 1

    total = len(codes) * len(windows)
    if args.dry_run:
        print(f"\n完成（dry-run）：{len(codes)} 檔 / {total} 窗，皆未抓取")
        return 0
    print(
        f"\n完成：{len(codes)} 檔 / {total} 窗；"
        f"成功 {ok}、略過 {skipped}、失敗 {len(failures)}"
    )
    if failures:
        print("失敗明細：", file=sys.stderr)
        for code, requested, message in failures:
            print(f"  - {code} {requested}：{message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
