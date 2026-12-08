"""把 labelled 中重複曝險的檔案移到備份目錄（可還原），並寫 manifest。

用法：
    python scripts/_drop_dup_exposure.py            # 只列出
    python scripts/_drop_dup_exposure.py --apply     # 實際搬移
"""
from __future__ import annotations

import csv
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labelled"
BAK = ROOT / "data" / ".tmp" / "removed_labelled"

# (檔名, 曝險, 保留誰, 理由)
PLAN = [
    ("001092_20150330_20170630.csv", "醫藥/生物科技", "000220 / 004905", "同曝險同時期重複（2015-2017 醫藥已有 000220）"),
    ("001984_20220801_20241031.csv", "醫藥/生物醫藥", "000220 / 013415", "同曝險同時期重複（2022-2024 醫藥已有 000220）"),
    ("001984_20240603_20261203.csv", "醫藥/生物醫藥", "013415", "同曝險同時期重複（2024-2026 醫藥已有 013415）"),
    ("004877_20240102_20261201.csv", "醫藥/全球醫療", "013415", "同曝險同時期重複（2024-2026 醫藥已有 013415）"),
    ("000083_20241101_20261204.csv", "消費", "161725", "同曝險同時期重複（2024-2026 消費已有 161725）"),
    ("110022_20220801_20241031.csv", "消費", "161725", "同曝險同時期重複（2022-2024 消費已有 161725）"),
    ("110022_20241101_20261204.csv", "消費", "161725", "同曝險同時期重複（2024-2026 消費已有 161725）"),
    ("012553_20210721_20261204.csv", "半導體/芯片", "008281 / 016500", "同曝險重複，且整檔仍為未審核 model 標注"),
    ("000834_20200601_20220729.csv", "納斯達克100", "270042 / 160213", "同指數 4 檔留 2 檔（保留 2016-18、2018-20）"),
    ("016452_20240102_20251205.csv", "納斯達克100", "270042 / 160213", "同指數 4 檔留 2 檔（保留 2016-18、2018-20）"),
    ("110020_20160104_20180228.csv", "滬深300", "100038", "同指數 2 檔留 1 檔"),
    ("000478_20220801_20241031.csv", "中證500", "161017", "同指數 2 檔留 1 檔"),
    ("000535_20150105_20170630.csv", "軍工", "000596", "同曝險同時期重複（2015-2017 軍工已有指數型 000596）"),
]


def main(argv: list[str]) -> int:
    apply = "--apply" in argv
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []
    missing = 0
    for name, exposure, keep, reason in PLAN:
        src = LAB / name
        if not src.exists():
            print("MISSING", name)
            missing += 1
            continue
        rows.append((name, exposure, keep, reason))
        print(("MOVE  " if apply else "PLAN  ") + f"{name:34s} {exposure:12s} 保留 {keep}")
        if apply:
            BAK.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(BAK / name))
    if apply and rows:
        man = BAK / f"manifest_{stamp}.csv"
        with man.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "exposure", "kept", "reason"])
            w.writerows(rows)
        print("MANIFEST", man)
    print(f"total {len(rows)} files, missing {missing}, applied={apply}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

