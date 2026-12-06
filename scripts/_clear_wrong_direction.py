"""把方向與淨值相反的 up/down 標籤清成 range 佔位，保留邊界與來源。

用法：python -X utf8 scripts/_clear_wrong_direction.py [--dry-run]
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import pandas as pd

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trendseg import dataio  # noqa: E402

BAd = {
    "013415_20211122_20230731.csv": [8],
    "013415_20230801_20250331.csv": [20],
    "016500_20220919_20241031.csv": [16, 22],
    "016500_20241101_20261204.csv": [14, 23],
    "161725_20150527_20170831.csv": [3],
}


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    cfg = dataio.load_config()
    label_dir = dataio.get_label_dir(cfg)
    backup = Path("data/.tmp/deleted_labelled")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if not dry:
        backup.mkdir(parents=True, exist_ok=True)

    for name, rows in BAd.items():
        path = label_dir / name
        if not path.exists():
            print(f"跳過（不存在）：{path}")
            continue
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if not dry:
            shutil.copyfile(path, backup / f"{path.stem}_{stamp}.csv.bak")
        for row in rows:
            old = df.loc[row, "label"]
            start = df.loc[row, "start_date"]
            end = df.loc[row, "end_date"]
            df.loc[row, "label"] = "range"
            note = df.loc[row, "note"]
            add = f"原標 {old} 但淨值方向相反，標籤已清除待重標"
            df.loc[row, "note"] = (note + "; " if note else "") + add
            print(f"{name} row {row}: {old} -> range  {start}~{end}")
        if not dry:
            df.to_csv(path, index=False, encoding="utf-8-sig")
    print("dry-run" if dry else f"已寫入；備份在 {backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
