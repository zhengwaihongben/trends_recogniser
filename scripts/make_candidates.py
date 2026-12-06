"""批次產生 `main` 尺度候選預標注：`python -X utf8 scripts/make_candidates.py --funds 000369 ...`

為什麼要獨立成一支 script，而不是塞進 `prelabel.py`：
- `prelabel()` 必須保持「純函式」（吃 DataFrame、吐 DataFrame），好被測試 import；
- 這裡負責的是 I/O 與流程（讀 NAV、寫檔、立刻驗證、決定 exit code），
  失敗模式跟演算法完全無關，混在一起會讓錯誤訊息難以定位。

資料來源與輸出都走 `trendseg.dataio` 的目錄約定：
- 讀 `data/non_labelled/` 的**每一個窗口**（`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`；
  舊命名 `<code>.csv` / `<code>_daily_nav.csv` 也讀得到，由內容取窗口）；
- 寫 `data/candidates/<code>_<YYYYMMDD>_<YYYYMMDD>.csv`（窗口與原始檔一致，
  一檔多窗口就寫多檔；`--out` 可覆寫輸出目錄）。

輸出檔比規格多兩欄 `confidence` / `method`：
`labeling.save_labels()` 只寫 7 個規格欄位（那是 gold 的契約，候選檔不該污染），
所以候選檔自己寫，讓人工可以按信心度排序、先看哪幾段值得改。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# `python scripts/make_candidates.py` 會把 scripts/ 放進 sys.path[0]，
# 專案根目錄反而不在裡面；先補上才 import 得到 trendseg。
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse

import pandas as pd

from trendseg import dataio
from trendseg.labeling import COLUMNS, validate
from trendseg.prelabel import prelabel

# 候選檔欄位 = 規格欄位 + 預標附加欄位（順序固定，方便 Excel 直接看）
CANDIDATE_COLUMNS = COLUMNS + ["confidence", "method"]


def save_candidates(df: pd.DataFrame, path: Path | str) -> Path:
    """寫出候選 CSV（UTF-8 BOM，保留 confidence / method）。

    用 BOM（utf-8-sig）跟 `save_labels()` 一致：Windows 上的 Excel 讀沒有
    BOM 的 UTF-8 會把中文欄位名變亂碼。
    """
    p = Path(path)
    out = df.copy()
    for col in CANDIDATE_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    for col in ("start_date", "end_date"):
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out[CANDIDATE_COLUMNS].fillna("")
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="用 prelabel() 產生候選標注並驗證（0 error 才 exit 0）"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--funds", nargs="+", metavar="FUND", help="基金代碼（可多個）")
    group.add_argument("--all", action="store_true", help="處理 data/non_labelled 下所有基金")
    parser.add_argument(
        "--out",
        default=None,
        help="輸出目錄（預設 data/candidates，逐檔寫 <fund>.csv）",
    )
    args = parser.parse_args(argv)

    cfg = dataio.load_config()
    available = dataio.list_raw_funds(cfg=cfg)
    out_dir = Path(args.out) if args.out else dataio.get_candidate_dir(cfg)

    # 沒有 --funds / --all 時只列可用基金，不做任何計算（避免誤跑整批）
    if not args.funds and not args.all:
        print(f"可用基金 {len(available)} 檔（{dataio.get_raw_dir(cfg)}）：")
        print("  " + " ".join(available) if available else "  （無）")
        print("\n用法：--funds <code> [<code> ...] 或 --all")
        return 0

    funds = list(available) if args.all else [str(f).strip() for f in args.funds]
    # 去重但保序：重複給同一個代碼不該覆寫兩次
    funds = list(dict.fromkeys([f for f in funds if f]))

    print(f"輸出目錄：{out_dir}")
    print(f"共 {len(funds)} 檔：{' '.join(funds)}\n")

    started = time.perf_counter()
    failed: list[str] = []
    total_segments = 0
    total_warns = 0
    total_files = 0

    # 一檔可能有好幾個窗口（多個檔案並存）：每個窗口各產一份候選檔
    windows_by_fund: dict[str, list] = {}
    for entry in dataio.list_raw_entries(cfg):
        windows_by_fund.setdefault(entry.fund, []).append(entry)

    for i, fund in enumerate(funds, 1):
        tag = f"[{i}/{len(funds)}] {fund}"
        windows = windows_by_fund.get(fund, [])
        if not windows:
            print(f"{tag}: {dataio.get_raw_dir(cfg)} 沒有該檔任何窗口，略過")
            failed.append(fund)
            continue

        for entry in windows:
            where = f"{dataio.fmt_day(entry.start)}..{dataio.fmt_day(entry.end)}"
            label = f"{tag} {where}"
            try:
                nav = dataio.load_raw(fund, cfg=cfg, start=entry.start, end=entry.end)
            except Exception as exc:  # 讀檔失敗不該讓整批中斷，記錄後繼續
                print(f"{label}: 讀取 NAV 失敗（{type(exc).__name__}: {exc}）")
                failed.append(fund)
                continue
            if len(nav) < 2:
                print(f"{label}: 窗口內有效交易日只有 {len(nav)} 筆，略過")
                failed.append(fund)
                continue

            t0 = time.perf_counter()
            try:
                cand = prelabel(nav, fund, cfg)
            except Exception as exc:
                print(f"{label}: prelabel 失敗（{type(exc).__name__}: {exc}）")
                failed.append(fund)
                continue
            cost = time.perf_counter() - t0

            path = save_candidates(
                cand, out_dir / dataio.candidate_filename(fund, entry.start, entry.end)
            )
            issues = validate(cand, nav.index, cfg, nav=nav["nav"])
            errors = [x for x in issues if x.is_error]
            warns = [x for x in issues if not x.is_error]
            total_files += 1
            total_segments += len(cand)
            total_warns += len(warns)

            head = "OK  " if not errors else "FAIL"
            print(
                f"{head} {label}: {len(nav)} 交易日 → {len(cand)} 段 "
                f"({len(errors)} error, {len(warns)} warn, {cost:.2f}s)"
            )
            print(f"      {path}")
            # 明細全部印出來：候選檔的主要用途就是給人逐條看警告
            for issue in issues:
                print(f"      {issue}")
            if errors:
                failed.append(fund)

    elapsed = time.perf_counter() - started
    print(
        f"\n總耗時 {elapsed:.1f} 秒 / {len(funds)} 檔 {total_files} 個窗口，"
        f"共 {total_segments} 段，{total_warns} 個警告"
    )
    if failed:
        print(f"FAIL: {len(failed)} 檔有 error → {' '.join(failed)}")
        return 1
    print("OK: 全部候選 0 error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
