"""驗證既有標注 CSV：`python -X utf8 scripts/validate_labels.py [PATH ...]`

不給 PATH 時預設掃描 `data/labelled/`（人手標注的真實來源）；也可以明確傳
目錄或檔案，例如 `labels/gold`、`data/candidates/000369.csv`。

為什麼要一支獨立的驗證 script（`validate()` 已經存在）：
`validate()` 只會吐 `Issue` 清單，沒有人負責「把 NAV 對上去、逐檔印、決定
exit code」。這支 script 就是那個殼：CI/人工改完標注後跑一次，有 error 就
非 0，才能擋住壞資料進到訓練流程。

接受檔案路徑或目錄（目錄會吃所有 `*.csv`）；一個檔裡如果混了多檔基金，
會依 `fund` 欄拆開、各用自己那檔的 NAV 驗。

`--start` / `--end`（都可省略）把 NAV 索引先裁到標注窗口再驗：`validate()`
的 `incomplete` / `segment_long` / tiling 全以傳進去的 index 為準，所以窗口
一裁，「首段要釘在窗口第一天、末段釘在窗口最後一天」就自然成立。標注列本身
也一起裁：整段落在窗口外的略過，跨邊界的把日期夾到窗口端點（窗口就是真相）。
不給旗標時行為與以前完全相同。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

# 讓 `python scripts/validate_labels.py` 這種從專案根目錄的呼叫也 import 得到 trendseg
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse

from trendseg import dataio
from trendseg.labeling import load_labels, validate
from trendseg.window import window_bounds

import pandas as pd


def iter_csvs(targets: list[str]) -> list[Path]:
    """把 CLI 參數展開成 CSV 清單（目錄 → 底下所有 *.csv，檔名排序）。"""
    out: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.glob("*.csv")))
        else:
            out.append(p)
    return out


def clip_rows(df: pd.DataFrame, index: pd.DatetimeIndex) -> tuple[pd.DataFrame, str]:
    """把標注列裁到窗口，回傳 `(裁後 DataFrame, 說明字串)`。

    整段落在窗口外的列丟掉；跨窗口邊界的列把 start/end 夾到窗口端點。日期解析
    不出來的列原樣留著——那是 `bad_date` 的活，交給 `validate()` 報。
    """
    if df is None or len(df) == 0:
        return df, ""
    lo, hi = index[0], index[-1]
    starts = pd.to_datetime(df["start_date"], errors="coerce")
    ends = pd.to_datetime(df["end_date"], errors="coerce")
    bad = starts.isna() | ends.isna()
    inside = ((ends >= lo) | (starts <= hi)) & ~bad
    kept = bad | inside
    dropped = int((~kept).sum())
    clipped = int((inside & ((starts < lo) | (ends > hi))).sum())
    out = df[kept].copy()
    if len(out) and clipped:
        out["start_date"] = pd.to_datetime(out["start_date"], errors="coerce").clip(
            lower=lo, upper=hi
        )
        out["end_date"] = pd.to_datetime(out["end_date"], errors="coerce").clip(
            lower=lo, upper=hi
        )
    notes = []
    if dropped:
        notes.append(f"窗口外 {dropped} 段已略過")
    if clipped:
        notes.append(f"跨窗口邊界 {clipped} 段已夾到端點")
    return out.reset_index(drop=True), "；".join(notes)


def _covering_sources(
    fund: str, cfg: dict, start: date | None, end: date | None
) -> list[Path]:
    """列出「真的蓋住這個窗口」的淨值來源：raw → retired → data/.cache。

    為什麼不能直接用 `load_raw()` / `load_nav()`：它們在找不到覆蓋窗口的檔時
    會退而取「最近的窗口」，之後裁切就成了空 index，變成假的「窗口內沒有交易日」。
    這裡只收 `start <= 窗口起日` 且 `end >= 窗口迄日` 的檔；`data/.cache` 的全歷史
    CSV 是最後備援（標注完成後原始檔已歸檔時，通常只剩它蓋得住舊窗口）。
    `start` / `end` 給 None 表示那一端不限。
    """
    def _covers(e) -> bool:
        return (start is None or e.start <= start) and (end is None or e.end >= end)

    paths = [e.path for e in dataio.list_raw_entries(cfg) if e.fund == fund and _covers(e)]
    paths += [
        e.path for e in dataio.list_retired_entries(cfg) if e.fund == fund and _covers(e)
    ]
    cached = dataio.cached_nav_path(fund)
    if cached is not None:
        paths.append(cached)
    stock_cached = dataio.cached_stock_nav_path(fund)
    if stock_cached is not None:
        paths.append(stock_cached)
    return paths


def label_span_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """用標注檔自己的首尾日造一個「類交易日」索引（找不到 NAV 時的替代窗口）。

    為什麼不只放首尾兩天：`validate()` 的 tiling / `min_len` 全以傳進去的索引
    為準，只有兩個日期會讓每一段都被判 `too_short`（假的 error）。這裡用平日
    （`bdate_range`）當近似交易日，再把標注端點全部併進來——端點一定在索引裡，
    才不會反過來被判「不是該基金的交易日」。
    """
    if df is None or "start_date" not in df.columns or "end_date" not in df.columns:
        return pd.DatetimeIndex([])
    starts = pd.to_datetime(df["start_date"], errors="coerce").dropna()
    ends = pd.to_datetime(df["end_date"], errors="coerce").dropna()
    if len(starts) == 0 or len(ends) == 0:
        return pd.DatetimeIndex([])
    lo, hi = starts.min(), ends.max()
    if lo > hi:
        return pd.DatetimeIndex([])
    days = pd.DatetimeIndex(pd.bdate_range(lo, hi))
    points = pd.DatetimeIndex(sorted(set(starts) | set(ends)))
    return days.union(points).sort_values()


def _label_span(sub: pd.DataFrame) -> tuple[date | None, date | None]:
    """標注列的首尾日 → ``(date, date)``；解析不到回 ``(None, None)``。

    `load_labels` 會把日期欄解析成 ``Timestamp``，`dataio.as_day("2010-01-04
    00:00:00")`` 會丟 `ValueError`；所以先正規化成 YYYY-MM-DD 再轉。
    """
    try:
        lo = pd.Timestamp(sub["start_date"].min())
        hi = pd.Timestamp(sub["end_date"].max())
    except (TypeError, ValueError):
        return None, None
    if pd.isna(lo) or pd.isna(hi):
        return None, None
    return dataio.as_day(lo.strftime("%Y-%m-%d")), dataio.as_day(hi.strftime("%Y-%m-%d"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="驗證標注 CSV 是否符合 labeling_spec.md（有 error 則 exit 1）"
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=None,
        metavar="PATH",
        help="CSV 路徑或目錄（預設 data/labelled）",
    )
    parser.add_argument(
        "--start",
        metavar="YYYY-MM-DD",
        default=None,
        help="標注窗口起日（含當日）：先把 NAV 裁到這裡再驗，首段要釘在窗口第一天",
    )
    parser.add_argument(
        "--end",
        metavar="YYYY-MM-DD",
        default=None,
        help="標注窗口迄日（含當日）：先把 NAV 裁到這裡再驗，末段要釘在窗口最後一天",
    )
    args = parser.parse_args(argv)

    cfg = dataio.load_config()
    has_window = bool(args.start or args.end)
    # 不給參數時預設掃 data/labelled：那是人手標注的唯一真實來源
    targets = list(args.targets) if args.targets else [str(dataio.get_label_dir(cfg))]
    print(f"驗證目標：{' '.join(targets)}")
    if has_window:
        print(
            f"標注窗口：{args.start or '-'}..{args.end or '-'}"
            "（依各檔 NAV 裁切後驗證）"
        )
    files = iter_csvs(targets)
    if not files:
        print("找不到任何 CSV：檢查路徑是否正確")
        return 1

    n_err = 0
    n_warn = 0
    bad_files: list[str] = []

    for path in files:
        if not path.exists():
            print(f"{path}: 檔案不存在")
            n_err += 1
            bad_files.append(str(path))
            continue

        try:
            df = load_labels(path)
        except Exception as exc:  # 格式壞掉（缺欄位）也算 error，不讓它中斷整批
            print(f"{path}: 讀取失敗（{type(exc).__name__}: {exc}）")
            n_err += 1
            bad_files.append(str(path))
            continue

        funds = sorted({str(f).strip() for f in df["fund"].dropna()} - {""})
        # 候選檔（由 make_candidates.py 產生）多帶 confidence/method，這裡不驗那兩欄
        if not funds:
            # fund 欄空白時退回用檔名當代碼：新命名 `<code>_<s>_<e>.csv` 取代碼段，
            # 舊命名 `<code>.csv` / `<code>_daily_nav.csv` 也認得
            funds = [dataio.fund_code_from_name(path.name) or path.stem]
        if len(funds) > 1:
            print(f"{path}: 內含 {len(funds)} 檔基金，逐檔驗證")

        for fund in funds:
            sub = df[df["fund"].astype(str).str.strip() == fund]
            if len(sub) == 0:
                sub = df
            sub = sub.sort_values(["start_date", "end_date"]).reset_index(drop=True)

            nav = None
            index: pd.DatetimeIndex | None = None
            if has_window:
                # 只能用「真的蓋住這個窗口」的淨值：找不到覆蓋檔時 load_raw() 會退而
                # 取最近的窗口，裁切後變成空 index，就成了假的「窗口內沒有交易日」。
                win_lo = dataio.as_day(args.start) if args.start else None
                win_hi = dataio.as_day(args.end) if args.end else None
                for src in _covering_sources(fund, cfg, win_lo, win_hi):
                    try:
                        candidate = dataio.read_nav_csv(src)
                    except Exception:
                        continue
                    idx, _win_err = window_bounds(
                        pd.DatetimeIndex(candidate.index), args.start, args.end
                    )
                    if _win_err:
                        continue
                    nav, index = candidate, idx
                    break
            else:
                # 沒給 --start/--end 時，拿「標注檔自己的首尾日」當窗口，只接受真的
                # 蓋住它的淨值來源。一檔多窗口（`<code>_<s>_<e>.csv`）若直接
                # load_nav()，可能取到另一個窗口的 NAV，整份標注被誤判成 bad_date。
                win_lo, win_hi = _label_span(sub)
                if win_lo is not None and win_hi is not None:
                    for src in _covering_sources(fund, cfg, win_lo, win_hi):
                        try:
                            candidate = dataio.read_nav_csv(src)
                        except Exception:
                            continue
                        idx, _win_err = window_bounds(
                            pd.DatetimeIndex(candidate.index),
                            win_lo.isoformat(),
                            win_hi.isoformat(),
                        )
                        if _win_err:
                            continue
                        nav, index = candidate, idx
                        break
                if nav is None:
                    try:
                        nav = dataio.load_nav(fund, cfg=cfg)
                        index = pd.DatetimeIndex(nav.index)
                    except Exception as exc:
                        print(f"{path} [{fund}]: 讀不到 NAV（{type(exc).__name__}: {exc}）")
                        n_err += 1
                        bad_files.append(f"{path}#{fund}")
                        continue

            series: pd.Series | None
            if nav is None:
                # 找不到淨值不是標注的錯：warn 一行，用標注檔自己的首尾日當窗口。
                # 已標注完、原始檔已歸檔的窗口走的就是這條路，不能報成 error。
                print("      warn: 找不到淨值（已歸檔或不存在），僅驗證標注檔本身")
                n_warn += 1
                index = label_span_index(sub)
                series = None
                if len(index) == 0:
                    print(f"{path} [{fund}]: 標注檔沒有可解析的日期，無法驗證")
                    n_err += 1
                    bad_files.append(f"{path}#{fund}")
                    continue
            else:
                series = nav["nav"].loc[index]
                if has_window:
                    sub, note = clip_rows(sub, index)
                    if note:
                        print(f"      {note}")
            issues = validate(sub, index, cfg, nav=series)
            errors = [x for x in issues if x.is_error]
            warns = [x for x in issues if not x.is_error]
            n_err += len(errors)
            n_warn += len(warns)

            head = "OK  " if not errors else "FAIL"
            print(f"{head} {path} [{fund}]: {len(sub)} 段, {len(errors)} error, {len(warns)} warn")
            # 明細用 Issue.__str__：錯誤訊息就是規格條文的鏡射，逐條印才修得動
            for issue in issues:
                print(f"      {issue}")
            if errors:
                bad_files.append(f"{path}#{fund}")

    print(f"\n合計 {len(files)} 檔：{n_err} error, {n_warn} warn")
    if n_err:
        print(f"FAIL: {' '.join(bad_files)}")
        return 1
    print("OK: 全部通過")
    return 0


if __name__ == "__main__":
    sys.exit(main())
