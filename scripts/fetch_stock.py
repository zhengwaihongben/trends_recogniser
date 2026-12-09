"""抓 A 股／港股／美股個股日線 → `data/non_labelled/<代碼>_<起>_<迄>.csv`（後復權 hfq）。

為什麼預設 hfq
-------------
前復權 `qfq` 對高配息股會出現**負價**（實測 `sh600519` 2010-01-04 收盤 =
−187.347），負價不能取對數，整個趨勢分段都不用談；後復權 `hfq` 恆正
（同一天 748.972）。因此個股預設後復權，且抓取層對任何 `NAV <= 0` 直接報錯。
美股同理：Yahoo 的 `adjclose`（分割＋股息調整）恆正，但 `--adjust none` 還原成
未復權價時，跨越 2014-06-09 的 7:1 分割會出現假的 −85% 單日跌幅。

三個市場
--------
位置參數可以混用三種代碼：A 股 `600519`／`sh600519`、港股 `00700`／`hk00700`、
美股 `AAPL`／`usAAPL`／`US.AAPL`（內部統一存成 `US.AAPL`，走 Yahoo chart API；
A 股／港股照舊走騰訊）。美股的复權語意：`hfq`＝Yahoo `adjclose`（分割＋股息）、
`qfq`＝Yahoo `close`（只有分割）、`none`＝把 `close` 乘回後續分割比例還原成
未復權成交價。

檔名用**實際首尾交易日**（不是請求日），且**不含市場前綴**，與基金淨值檔同一慣例：
`data/non_labelled/600519_20100104_20101231.csv`、
`data/non_labelled/AAPL_20100104_20121231.csv`。同名檔已存在且未 `--force`
就跳過。

抓取記錄
--------
預設 `--record`：每個寫出（或略過）的檔案都在 `data/stock_record.csv` 留一列
（`trendseg.stockfetch.StockRecord`），同一 `(code, adjust, start, end)` 覆寫。
`source` 欄 A 股／港股是 `tencent`、美股是 `yahoo`。`--no-record` 關掉；
`--list-record` 只印記錄（三個市場一起列）、不抓取。

多窗口
------
`--windows plan`：先 `plan_windows()` 把全歷史切成 20–30 個月的窗口，再逐窗
抓取；`--start/--end` 當整體範圍限制。`--dry-run` 完全不連網（含 plan 模式）。

用法：
    python -X utf8 scripts/fetch_stock.py 600519 --start 2010-01-01 --end 2010-12-31
    python -X utf8 scripts/fetch_stock.py sh600519 00700 --dry-run
    python -X utf8 scripts/fetch_stock.py 000001 --force
    python -X utf8 scripts/fetch_stock.py 600519 --windows plan --start 2015-01-01
    python -X utf8 scripts/fetch_stock.py AAPL --start 2010-01-01 --end 2012-12-31
    python -X utf8 scripts/fetch_stock.py usAAPL us.MSFT 600519 --dry-run
    python -X utf8 scripts/fetch_stock.py --list-record

exit code：任一檔失敗 → 1；全部成功（含略過）→ 0。
"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from datetime import date
from pathlib import Path

# 讓「從別的工作目錄呼叫」也 import 得到 trendseg
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import dataio, fetch, stockfetch  # noqa: E402


DEFAULT_START = "2010-01-01"
DEFAULT_ADJUST = "hfq"


def _raw_dir(cfg: dict) -> Path:
    """輸出目錄（測試會把這個函式換成暫存目錄）。"""
    return dataio.get_raw_dir(cfg)


def _file_code(key: str) -> str:
    """專案代碼 → 檔名用的代碼：`SH600519`/`HK00700`/`US.AAPL` → `600519`/`00700`/`AAPL`。"""
    return stockfetch.file_code(key)


def _display_path(path: Path) -> str:
    """盡量印相對專案根目錄的路徑（比較好讀）。"""
    try:
        return str(path.relative_to(dataio.PROJECT_ROOT))
    except ValueError:
        return str(path)


def _resolve_codes(raw: list[str]) -> list[str]:
    """正規化、去重保序（三個市場都吃）；格式錯的印錯誤後略過。"""
    codes: list[str] = []
    seen: set[str] = set()
    for item in raw:
        try:
            code = stockfetch.normalize_code(item)
        except fetch.FetchError as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            continue
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


# --------------------------------------------------------------------------- #
# 抓取記錄的列表輸出
# --------------------------------------------------------------------------- #
RECORD_HEADERS = (
    "代碼", "名稱", "復權", "起", "迄", "筆數", "首日", "末日", "來源", "檔案", "抓取時間",
)


def _text_width(text: str) -> int:
    """終端顯示寬度：全形字算 2 欄。"""
    return sum(
        2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        for char in str(text)
    )


def _pad(text: str, width: int) -> str:
    return str(text) + " " * max(0, width - _text_width(text))


def _count_rows(path: Path) -> int:
    """現有 CSV 的資料列數（扣掉表頭）；讀不到回 0。"""
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            return max(0, sum(1 for _ in handle) - 1)
    except OSError:
        return 0


def _short_path(path_text: str) -> str:
    """記錄裡的檔案路徑：能相對專案根目錄就相對（表格才不會被撐爆）。"""
    if not path_text:
        return ""
    try:
        return str(Path(path_text).relative_to(dataio.PROJECT_ROOT))
    except (ValueError, OSError):
        return path_text


def _record_cells(record: stockfetch.StockRecord) -> list[str]:
    return [
        record.code,
        record.name,
        record.adjust,
        record.start.isoformat() if record.start else "",
        record.end.isoformat() if record.end else "",
        str(record.rows),
        record.first_date.isoformat() if record.first_date else "",
        record.last_date.isoformat() if record.last_date else "",
        record.source,
        _short_path(record.file),
        record.fetched_at,
    ]


def _print_records() -> int:
    """印出 `data/stock_record.csv`（表格對齊）；沒有記錄印一行提示。"""
    path = stockfetch.record_path()
    records = stockfetch.read_records()
    if not records:
        print(f"尚無抓取記錄（{_display_path(path)} 不存在或為空）")
        return 0
    rows = [_record_cells(record) for record in records]
    widths = [
        max([_text_width(header)] + [_text_width(row[i]) for row in rows])
        for i, header in enumerate(RECORD_HEADERS)
    ]
    print(f"抓取記錄（{_display_path(path)}，{len(records)} 筆）")
    print("  ".join(_pad(header, width) for header, width in zip(RECORD_HEADERS, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(_pad(cell, width) for cell, width in zip(row, widths)))
    return 0


def _remember(records, args, code, first, last, rows, path) -> None:
    """把這次（寫出或略過）的檔案記進待寫入清單（--no-record 時跳過）。"""
    if not args.record:
        return
    records.append(
        stockfetch.StockRecord(
            code=code,
            name=stockfetch.stock_name(code),
            adjust=args.adjust,
            start=first,
            end=last,
            rows=rows,
            first_date=first,
            last_date=last,
            source=stockfetch.source_for(code),
            file=str(path),
        )
    )


def _write_frame(code, frame, requested, args, raw_dir, records) -> bool:
    """寫一個窗口（或整段）並印三行；回傳 True 代表「已存在、略過」。"""
    first = dataio.as_day(str(frame["Date"].iloc[0]))
    last = dataio.as_day(str(frame["Date"].iloc[-1]))
    target = raw_dir / dataio.raw_filename(_file_code(code), first, last)
    print(f"{code}  請求 {requested}（復權 {args.adjust}）")
    print(f"{code}  實際 {first.isoformat()}..{last.isoformat()}  {len(frame)} 筆")
    if target.exists() and not args.force:
        rows = _count_rows(target)
        print(f"{code}  → {_display_path(target)}（已存在，略過；--force 可覆寫）")
        _remember(records, args, code, first, last, rows, target)
        return True
    path = fetch.write_nav_csv(frame, target)
    print(f"{code}  → {_display_path(path)}")
    _remember(records, args, code, first, last, len(frame), path)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fetch_stock.py",
        description=(
            "抓 A 股／港股／美股個股日線（預設後復權 hfq）並寫入 "
            "data/non_labelled/<代碼>_<實際起>_<實際迄>.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("codes", nargs="*", metavar="CODE",
                        help="股票代碼（600519 / sh600519 / 00700 / hk00700 / "
                             "AAPL / usAAPL / US.AAPL，可混用）")
    parser.add_argument("--start", metavar="YYYY-MM-DD", default=DEFAULT_START,
                        help=f"起始日（預設 {DEFAULT_START}）")
    parser.add_argument("--end", metavar="YYYY-MM-DD", default=None,
                        help="結束日（預設今天；晚於今天會 clamp 到今天）")
    parser.add_argument("--adjust", choices=stockfetch.ADJUSTS, default=DEFAULT_ADJUST,
                        help=f"復權方式（預設 {DEFAULT_ADJUST}. 美股：hfq=adjclose"
                             f"（分割＋股息）、qfq=close（只有分割）、none=未復權"
                             f"（跨分割會假跌）；A 股／港股只有 qfq/hfq，qfq 可能出負價）")
    parser.add_argument("--force", action="store_true",
                        help="同名檔已存在時覆寫（預設跳過）")
    parser.add_argument("--dry-run", action="store_true", help="只印計畫，不抓不寫")
    parser.add_argument("--record", dest="record", action="store_true", default=True,
                        help="寫入 data/stock_record.csv（預設開）")
    parser.add_argument("--no-record", dest="record", action="store_false",
                        help="不寫抓取記錄")
    parser.add_argument("--list-record", action="store_true",
                        help="印出 data/stock_record.csv 後結束（不抓取）")
    parser.add_argument("--windows", choices=("off", "plan"), default="off",
                        help="plan：按 20–30 個月切成多窗口逐窗抓（配合 --start/--end 限範圍）")
    parser.add_argument("--refresh", action="store_true",
                        help="忽略全歷史快取，重新抓全歷史")
    args = parser.parse_args(argv)

    if args.list_record:
        return _print_records()

    codes = _resolve_codes(list(args.codes))
    if not codes:
        print("錯誤：至少要給一個股票代碼（或用 --list-record 看抓取記錄）", file=sys.stderr)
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

    raw_dir = _raw_dir(cfg)
    requested = f"{start.isoformat()}..{end.isoformat()}"
    failures: list[tuple[str, str]] = []
    records: list[stockfetch.StockRecord] = []
    ok = skipped = 0

    if not args.dry_run:
        print()

    for code in codes:
        if args.windows == "plan":
            if args.dry_run:
                print(f"{code}  windows=plan：需要全歷史才能規劃，dry-run 不連網")
                continue
            try:
                windows = stockfetch.plan_windows(
                    code, adjust=args.adjust, refresh=args.refresh
                )
            except fetch.FetchError as exc:
                print(f"{code}  窗口規劃失敗：{exc}", file=sys.stderr)
                failures.append((code, str(exc)))
                continue
            plan = [(max(win_start, start), min(win_end, end))
                    for win_start, win_end in windows]
            plan = [(win_start, win_end) for win_start, win_end in plan
                    if win_end >= win_start]
            if not plan:
                print(f"{code}  沒有落在 {requested} 內的可抓窗口")
                skipped += 1
                continue
            for win_start, win_end in plan:
                label = f"{win_start.isoformat()}..{win_end.isoformat()}"
                try:
                    frame = stockfetch.fetch_daily(
                        code, start=win_start, end=win_end, adjust=args.adjust
                    )
                except fetch.FetchError as exc:
                    print(f"{code}  {label}  失敗：{exc}", file=sys.stderr)
                    failures.append((code, str(exc)))
                    continue
                was_skipped = _write_frame(
                    code, frame, label, args, raw_dir, records
                )
                skipped += 1 if was_skipped else 0
                ok += 0 if was_skipped else 1
            continue

        if args.dry_run:
            print(f"{code}  請求 {requested}（復權 {args.adjust}）")
            print(f"{code}  實際 未抓取（dry-run）")
            print(
                f"{code}  → {_display_path(raw_dir)}/"
                f"{dataio.raw_filename(_file_code(code), start, end)}（dry-run，未寫檔）"
            )
            continue

        try:
            frame = stockfetch.fetch_daily(
                code, start=start, end=end, adjust=args.adjust
            )
        except fetch.FetchError as exc:
            print(f"{code}  請求 {requested}  失敗：{exc}", file=sys.stderr)
            failures.append((code, str(exc)))
            continue

        was_skipped = _write_frame(code, frame, requested, args, raw_dir, records)
        skipped += 1 if was_skipped else 0
        ok += 0 if was_skipped else 1

    if args.dry_run:
        print(f"\n完成（dry-run）：{len(codes)} 檔，皆未抓取")
        return 0

    if args.record and records:
        try:
            written = stockfetch.append_records(records)
        except OSError as exc:
            print(f"記錄寫入失敗：{exc}", file=sys.stderr)
            failures.append(("stock_record", str(exc)))
        else:
            print(f"記錄：{written} 筆 → {_display_path(stockfetch.record_path())}")

    print(f"\n完成：{len(codes)} 檔；成功 {ok}、略過 {skipped}、失敗 {len(failures)}")
    if failures:
        print("失敗明細：", file=sys.stderr)
        for code, message in failures:
            print(f"  - {code}：{message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
