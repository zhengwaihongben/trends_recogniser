"""把舊檔名改成「每檔多窗口」命名：`python -X utf8 scripts/migrate_filenames.py [--dry-run]`

新命名（全專案統一）：

    data/non_labelled/<code>_<YYYYMMDD>_<YYYYMMDD>.csv   原始淨值
    data/labelled/<code>_<YYYYMMDD>_<YYYYMMDD>.csv       人手標注（窗口與原始檔一致）
    data/candidates/<code>_<YYYYMMDD>_<YYYYMMDD>.csv     預標候選

舊命名（`<code>.csv` / `<code>_daily_nav.csv`）會依**檔案內容的首尾日**算出窗口
再改名。改名只動檔名，不動內容：淨值檔用 `Date` 欄首尾，標注檔用
`start_date` / `end_date` 首尾。

安全措施：
* `--dry-run` 只印計畫，不動任何檔案（**第一次跑請先加這個旗標**）；
* 真正改名之前，每個檔案都會先複製到 `data/.tmp/rename_backup/`；
* 目標檔名已存在（不同檔）就不改名，印出衝突讓人自己決定；
* 讀不到日期（空檔 / 格式不對）的檔案跳過並註記，不會被刪。

exit code：0＝計畫跑完（含「沒有需要改名的檔案」）；1＝有目錄不存在之類的錯誤。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

# `python scripts/migrate_filenames.py` 只會把 scripts/ 放進 sys.path[0]
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import dataio  # noqa: E402

# 改名前的備份（與 dataio 的 .tmp 慣例一致）
BACKUP_DIR = REPO_ROOT / "data" / ".tmp" / "rename_backup"

# 要處理的三個目錄：(標籤, 取目錄的函式)
DIRS = (
    ("non_labelled", dataio.get_raw_dir),
    ("labelled", dataio.get_label_dir),
    ("candidates", dataio.get_candidate_dir),
)


def plan_one(path: Path) -> tuple[Path | None, str]:
    """算出單一檔案應該改成什麼名字。

    Returns
    -------
    (target, note)
        * `target` 是 `None` 表示不動這個檔（已符合新命名 / 讀不到日期 / 認不出代碼）
        * `note` 是給人看的原因或說明（成功時 `"<code> window→新檔名"`）
    """
    if dataio.window_from_stem(path.name) is not None:
        return None, "已符合新命名"
    fund = dataio.fund_code_from_name(path.name)
    if fund is None:
        return None, "檔名認不出基金代碼"
    span = dataio.csv_date_span(path)
    if span is None:
        return None, "讀不到日期（空檔或格式不對）"
    start, end, _rows = span
    if start > end:
        return None, f"日期順序異常（{start}..{end}）"
    return path.with_name(dataio.raw_filename(fund, start, end)), ""


def backup_copy(path: Path) -> Path:
    """把檔案複製到 `data/.tmp/rename_backup/`（同名已存在就加流水號）。"""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = BACKUP_DIR / f"{path.name}.{stamp}.bak"
    serial = 1
    while target.exists():
        target = BACKUP_DIR / f"{path.name}.{stamp}_{serial}.bak"
        serial += 1
    shutil.copy2(path, target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="migrate_filenames.py",
        description="把 data/{non_labelled,labelled,candidates} 的舊檔名改成 "
        "<code>_<YYYYMMDD>_<YYYYMMDD>.csv（依內容首尾日）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只印改名計畫，不動任何檔案（第一次跑請先加這個旗標）",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="改名之前不要複製到 data/.tmp/rename_backup/（預設會備份）",
    )
    args = parser.parse_args(argv)

    cfg = dataio.load_config()
    print(f"專案根目錄：{REPO_ROOT}")
    print(f"模式：{'dry-run（只印計畫，不動檔案）' if args.dry_run else '實際改名'}")
    if not args.dry_run and not args.no_backup:
        print(f"改名前的備份目錄：{BACKUP_DIR}")

    total_rename = 0
    total_ok = 0
    total_skip = 0
    conflicts = 0
    missing_dirs = 0

    for label, getter in DIRS:
        directory = getter(cfg)
        print(f"\n[{label}] {directory}")
        if not directory.is_dir():
            print("  （目錄不存在，跳過）")
            missing_dirs += 1
            continue

        files = sorted(directory.glob("*.csv"))
        if not files:
            print("  （沒有 CSV）")
            continue

        for path in files:
            target, note = plan_one(path)
            if target is None:
                total_ok += int(note == "已符合新命名")
                total_skip += int(note != "已符合新命名")
                print(f"  略過 {path.name}：{note}")
                continue
            if target.name == path.name:
                total_ok += 1
                print(f"  略過 {path.name}：已經是目標檔名")
                continue
            if target.exists():
                conflicts += 1
                print(f"  衝突 {path.name} → {target.name}：目標檔已存在，未改名")
                continue

            total_rename += 1
            if args.dry_run:
                print(f"  改名 {path.name} → {target.name}")
                continue

            backup_note = ""
            if not args.no_backup:
                try:
                    backup = backup_copy(path)
                except OSError as exc:
                    print(f"  失敗 {path.name}：備份失敗（{exc}），未改名")
                    total_rename -= 1
                    continue
                backup_note = f"（已備份 → {backup.name}）"
            try:
                path.rename(target)
            except OSError as exc:
                print(f"  失敗 {path.name}：改名失敗（{exc}）")
                total_rename -= 1
                continue
            print(f"  改名 {path.name} → {target.name}{backup_note}")

    print(
        f"\n合計：{'預計改名' if args.dry_run else '已改名'} {total_rename} 檔、"
        f"已符合 {total_ok} 檔、略過 {total_skip} 檔、衝突 {conflicts} 檔"
    )
    if args.dry_run and total_rename:
        print("（dry-run 沒有動任何檔案；確認無誤後拿掉 --dry-run 再跑一次）")
    if missing_dirs and missing_dirs == len(DIRS):
        print("錯誤：三個資料目錄都不存在，沒有東西可改名", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
