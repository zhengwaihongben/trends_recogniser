"""批次抓取基金**累計淨值** → `data/non_labelled/<code>_<起>_<迄>.csv`。

實際抓取與解析在 `trendseg/fetch.py`（東財 pingzhongdata JS 為主、akshare 為備），
本檔只負責參數、檔案存在判斷與逐檔結果彙總。

每一次抓取都先拿**全歷史**累計淨值（`fetch.cached_nav()`，預設讀 `data/.cache`），
再跟請求區間取交集，所以每檔都會印出「請求區間」「該檔實際區間」「實際寫入區間」
三行。請求區間裡湊不到 2 筆時**不寫檔**，改印該檔實際可用區間，並以 exit code 3
結束——基金晚成立（例如 018147 是 2023-03 才成立）不該被當成抓取失敗。

寫檔檔名一律用**實際寫入區間**（不是使用者輸入的字串）：
`data/non_labelled/<code>_<YYYYMMDD>_<YYYYMMDD>.csv`，例
`024973_20250801_20261204.csv`。同一檔可以有多个窗口並存，檔名不同就互不覆蓋。

用法：
    python -X utf8 scripts/fetch_nav.py 000369 --start 2024-01-01 --end 2026-12-04
    python -X utf8 scripts/fetch_nav.py --funds 000369 016452 --force --refresh
    python -X utf8 scripts/fetch_nav.py --from-file funds.txt --match-existing-window
    python -X utf8 scripts/fetch_nav.py 018147 --full

`--match-existing-window`：`data/non_labelled` 已有該檔時，用該檔現有窗口的第一／最後
日期當 start/end（把舊的單位淨值資料重抓成累計淨值時，窗口保持不變）。

`--full`：不受 `--start/--end` 限制，把全歷史寫成
`data/non_labelled/<code>_<該檔首日>_<該檔末日>.csv`（不經過區間交集）。
`--refresh`：無視 `data/.cache` 快取、強制重抓（抓完仍會更新快取）。

exit code：任何一檔真失敗（參數 / 網路 / 解析 / 寫檔）→ 1；
           只有「請求區間內不足 2 筆、因此沒寫檔」→ 3；
           全部成功（含略過）→ 0。
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

# 讓「從別的工作目錄呼叫」也 import 得到 trendseg
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import dataio, fetch  # noqa: E402
from trendseg.window import DEFAULT_START, parse_day  # noqa: E402


def _read_codes_file(path: Path | str) -> list[str]:
    """讀一行一代碼的文字檔；空白行與 `#` 註解忽略。"""
    codes: list[str] = []
    text = Path(path).read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            codes.append(line)
    return codes


def _dedupe(codes: list[str]) -> list[str]:
    """去重但保留第一次出現的順序。"""
    seen: set[str] = set()
    out: list[str] = []
    for code in codes:
        code = str(code).strip()
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


def collect_codes(args: argparse.Namespace) -> list[str]:
    """把位置參數 / --funds / --from-file 的基金代碼合併去重。"""
    codes: list[str] = list(args.funds or [])
    codes += list(args.funds_opt or [])
    if args.from_file:
        codes += _read_codes_file(args.from_file)
    return _dedupe(codes)


def resolve_window(
    code: str,
    args: argparse.Namespace,
    cfg: dict,
    today: date,
) -> tuple[date, date]:
    """決定這檔要抓的 `(start, end)`；`--match-existing-window` 優先。"""
    start = args.start
    end = args.end
    if args.match_existing_window:
        entry = dataio.find_entry(code, cfg=cfg)
        if entry is not None:
            start, end = entry.start, entry.end
    lo = parse_day(start or DEFAULT_START, name="開始日期")
    hi = parse_day(end or today.isoformat(), name="結束日期")
    assert lo is not None and hi is not None  # parse_day 只在格式錯時丟 ValueError
    return lo.date(), min(hi.date(), today)


def _fmt_window(span: tuple[date, date] | None) -> str:
    """`(start, end)` → `2024-01-01..2024-01-05`；None（查不到）→ `未知`。"""
    if span is None:
        return "未知"
    return f"{span[0]}..{span[1]}"


def _frame_span(frame) -> tuple[date, date] | None:
    """DataFrame 的 `Date` 首尾（抓回來的就是要寫的）；取不到回 None。"""
    try:
        first = dataio.as_day(str(frame["Date"].iloc[0]))
        last = dataio.as_day(str(frame["Date"].iloc[-1]))
    except Exception:  # noqa: BLE001 - 形狀不合就退回別的路徑來源
        return None
    return first, last


def _write_span(
    frame, fallback: tuple[date, date]
) -> tuple[date, date]:
    """實際寫入區間：優先用 fetch 回報的 `written`，其次 `Date` 首尾，最後 fallback。

    檔名要用「實際起迄」而不是請求字串：請求 2024-01-01 但該檔 03-01 才成立時，
    檔名是 `..._20240301_...`，`find_raw()` 的精確命中才會對得上。
    """
    written = frame.attrs.get(fetch.ATTR_WRITTEN)
    for span in (written, _frame_span(frame), fallback):
        if span is None:
            continue
        try:
            first, last = dataio.as_day(span[0]), dataio.as_day(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        if first <= last:
            return first, last
    return fallback


def raw_target(code: str, span: tuple[date, date], cfg: dict) -> Path:
    """該窗口的寫入路徑：`<raw_dir>/<code>_<YYYYMMDD>_<YYYYMMDD>.csv`。"""
    return dataio.get_raw_dir(cfg) / dataio.raw_filename(code, span[0], span[1])


def _run_range(code: str, args: argparse.Namespace, cfg: dict, today: date):
    """一般模式：全歷史取交集後寫 `<raw_dir>/<code>_<實際起>_<實際迄>.csv`。

    回 `(狀態, 說明)`：`"ok"` / `"skip"` / `"error"` / `"short"`；`"error"` 的說明
    是錯誤訊息，`"short"` 的說明是該檔實際區間字串。
    """
    try:
        start, end = resolve_window(code, args, cfg, today)
    except ValueError as exc:
        return "error", str(exc)
    if start > end:
        return "error", f"開始日期 {start} 晚於結束日期 {end}"

    # 請求區間就已經有同名檔時不必連網（實際區間有偏差的情況在抓完後再擋一次）
    requested_target = raw_target(code, (start, end), cfg)
    if requested_target.exists() and not args.force:
        print(f"{code}: 已存在，略過（--force 覆寫）  {requested_target}")
        return "skip", None

    try:
        frame = fetch.fetch_range(
            code, start, end, source=args.source, refresh=args.refresh
        )
    except fetch.FetchError as exc:
        return "error", str(exc)

    requested = frame.attrs.get(fetch.ATTR_REQUESTED) or (start, end)
    available = frame.attrs.get(fetch.ATTR_AVAILABLE)
    written = frame.attrs.get(fetch.ATTR_WRITTEN)
    hits = int(frame.attrs.get(fetch.ATTR_CLIP_COUNT, len(frame)))
    used = frame.attrs.get(fetch.SOURCE_USED_KEY) or args.source
    cached = "（快取）" if frame.attrs.get(fetch.ATTR_FROM_CACHE) else ""

    print(f"{code}: 請求區間 {_fmt_window(requested)}")
    print(f"{code}: 該檔實際區間 {_fmt_window(available)}")
    if len(frame) < 2:
        print(f"{code}: 實際寫入區間 ─（交集 {hits} 筆，未寫檔）")
        if available is None:
            print(f"{code}: 建議：查不到該檔任何累計淨值，請確認代碼與 --source")
        else:
            print(
                f"{code}: 建議改用該檔實際區間重跑："
                f"--start {available[0]} --end {available[1]}"
            )
        return "short", _fmt_window(available)

    span = _write_span(frame, (start, end))
    target = raw_target(code, span, cfg)
    if target.exists() and target != requested_target and not args.force:
        print(f"{code}: 已存在，略過（--force 覆寫）  {target}")
        return "skip", None
    try:
        path = fetch.write_nav_csv(frame, target)
    except (fetch.FetchError, OSError) as exc:
        return "error", str(exc)
    print(
        f"{code}: 實際寫入區間 {_fmt_window(written or span)}  {len(frame)} 筆  "
        f"source={used}{cached}  → {path}"
    )
    return "ok", None


def _run_full(code: str, args: argparse.Namespace, cfg: dict):
    """`--full` 模式：把全歷史寫成 `<raw_dir>/<code>_<首日>_<末日>.csv`。"""
    try:
        frame = fetch.fetch_range(
            code, None, None, source=args.source, refresh=args.refresh
        )
    except fetch.FetchError as exc:
        return "error", str(exc)
    available = frame.attrs.get(fetch.ATTR_AVAILABLE)
    if len(frame) < 2:
        print(f"{code}: 該檔實際區間 {_fmt_window(available)}（只有 {len(frame)} 筆，未寫檔）")
        return "short", _fmt_window(available)

    span = _write_span(frame, (date.today(), date.today()))
    target = raw_target(code, span, cfg)
    if target.exists() and not args.force:
        print(f"{code}: 已存在，略過（--force 覆寫）  {target}")
        return "skip", None
    try:
        path = fetch.write_nav_csv(frame, target)
    except (fetch.FetchError, OSError) as exc:
        return "error", str(exc)
    used = frame.attrs.get(fetch.SOURCE_USED_KEY) or args.source
    cached = "（快取）" if frame.attrs.get(fetch.ATTR_FROM_CACHE) else ""
    print(
        f"{code}: 全歷史 {_fmt_window(span)}  {len(frame)} 筆  "
        f"source={used}{cached}  → {path}"
    )
    return "ok", None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fetch_nav.py",
        description=(
            "抓取基金累計淨值（全歷史 → 與請求區間取交集）並寫入 "
            "data/non_labelled/<code>_<起>_<迄>.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("funds", nargs="*", metavar="CODE", help="基金代碼（可多個）")
    parser.add_argument("--funds", nargs="+", dest="funds_opt", metavar="CODE",
                        help="基金代碼（可多個，與位置參數等價）")
    parser.add_argument("--from-file", metavar="PATH",
                        help="一行一代碼的文字檔（# 開頭為註解）")
    parser.add_argument("--start", metavar="YYYY-MM-DD", default=None,
                        help=f"累計淨值起日（預設 {DEFAULT_START}）")
    parser.add_argument("--end", metavar="YYYY-MM-DD", default=None,
                        help="累計淨值迄日（預設今天；晚於今天會 clamp 到今天）")
    parser.add_argument("--source", choices=("auto", "js", "ak"), default="auto",
                        help="資料來源：js=東財、ak=akshare、auto=先 js 再 ak（預設 auto）")
    parser.add_argument("--force", action="store_true",
                        help="同名檔已存在時覆寫（預設跳過）")
    parser.add_argument("--refresh", action="store_true",
                        help="無視 data/.cache 快取、強制重抓")
    parser.add_argument("--full", action="store_true",
                        help="寫全歷史到 data/non_labelled/<code>_<首日>_<末日>.csv"
                             "（忽略 --start/--end）")
    parser.add_argument("--match-existing-window", action="store_true",
                        help="已有該檔時用它現有的第一／最後日期當 start/end")
    args = parser.parse_args(argv)

    cfg = dataio.load_config()
    codes = collect_codes(args)
    today = date.today()
    if not codes:
        parser.print_usage(sys.stderr)
        print("錯誤：沒有指定任何基金代碼（位置參數 / --funds / --from-file）",
              file=sys.stderr)
        return 1

    if args.full:
        if args.start is not None or args.end is not None:
            print("提示：--full 忽略 --start/--end（寫入全歷史）")
        if args.match_existing_window:
            print("提示：--full 忽略 --match-existing-window（全歷史與既有窗口無關）")
    else:
        if args.end is None:
            args.end = today.isoformat()
        try:
            end_day = parse_day(args.end, name="結束日期")
            if args.start is not None:
                parse_day(args.start, name="開始日期")
        except ValueError as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            return 1
        if end_day is not None and end_day.date() > today:
            print(f"結束日期 {end_day.date()} 晚於今天，已調整為 {today}")
            args.end = today.isoformat()

    failures: list[tuple[str, str]] = []
    shorts: list[tuple[str, str]] = []
    for code in codes:
        if not code.isdigit():
            failures.append((code, f"基金代碼必須是純數字：{code!r}"))
            continue
        try:
            status, detail = (
                _run_full(code, args, cfg)
                if args.full
                else _run_range(code, args, cfg, today)
            )
        except KeyboardInterrupt:  # pragma: no cover - 給使用者乾淨的離開
            print("\n已中斷", file=sys.stderr)
            return 1
        if status == "error":
            failures.append((code, str(detail)))
        elif status == "short":
            shorts.append((code, str(detail)))

    if failures:
        print(f"\n抓取失敗 {len(failures)} 檔：", file=sys.stderr)
        for code, message in failures:
            print(f"  - {code}：{message}", file=sys.stderr)
        return 1
    if shorts:
        print(f"\n請求區間內不足 2 筆、未寫檔 {len(shorts)} 檔：", file=sys.stderr)
        for code, span in shorts:
            print(f"  - {code}：該檔實際區間 {span}", file=sys.stderr)
        print("（想整段寫入可加 --full；或照上面建議的區間重跑）", file=sys.stderr)
        return 3
    print(f"完成：{len(codes)} 檔（成功或略過）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
