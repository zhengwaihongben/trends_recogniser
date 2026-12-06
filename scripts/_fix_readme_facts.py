"""修正兩份 README 裡與程式碼不符的三處事實（一次性腳本）。

1. 驗證規則表列了不存在的 error code `schema`（缺欄位其實是 load_labels() 拋 ValueError）。
2. `too_short` 只寫 main，實際 sub 也套（min_len = 5）。
3. 驗證範例的檔名不存在（→ 016452_20240102_20251205.csv），且多窗口檔必須帶 --start/--end。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PAIRS = [
    (
        "README.md",
        "| error | `schema` / `bad_enum` / `bad_date` | 欄位缺漏、列舉值不合法、日期不是該基金交易日 |",
        "| error | `empty` / `bad_enum` / `bad_date` | 沒有資料列、列舉值不合法、日期不是該基金交易日"
        "（欄位缺漏由 `load_labels()` 直接拋 `ValueError`，不列為 error code） |",
    ),
    (
        "README.md",
        "| error | `too_short` | `up`/`down` 且 `main` < 10 日（`min_len`）；`range` 不檢查 |",
        "| error | `too_short` | `up`/`down` 且短於 `min_len`（`main` = 10 日、`sub` = 5 日，"
        "`sub` 尚未啟用）；`range` 不檢查 |",
    ),
    (
        "README.en.md",
        "| error | `schema` / `bad_enum` / `bad_date` | Missing fields, invalid enum value, "
        "date is not a trading day of that fund |",
        "| error | `empty` / `bad_enum` / `bad_date` | No rows, invalid enum value, "
        "date is not a trading day of that fund (missing columns raise `ValueError` in "
        "`load_labels()`, not an error code) |",
    ),
    (
        "README.en.md",
        "| error | `too_short` | `up`/`down` and `main` < 10 days (`min_len`); `range` is not checked |",
        "| error | `too_short` | `up`/`down` shorter than `min_len` (`main` = 10 days, "
        "`sub` = 5 days, `sub` not yet enabled); `range` is not checked |",
    ),
    (
        "README.md",
        r"python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20261203.csv",
        r"python -X utf8 scripts\validate_labels.py "
        r"data\labelled\016452_20240102_20251205.csv --start 2024-01-02 --end 2025-12-05",
    ),
    (
        "README.en.md",
        r"python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20261203.csv",
        r"python -X utf8 scripts\validate_labels.py "
        r"data\labelled\016452_20240102_20251205.csv --start 2024-01-02 --end 2025-12-05",
    ),
]

changed: dict[str, int] = {}
for name, old, new in PAIRS:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    if old not in text:
        sys.exit(f"not found in {name}: {old[:60]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    changed[name] = changed.get(name, 0) + 1

for name, n in changed.items():
    text = (ROOT / name).read_text(encoding="utf-8")
    print(f"{name}: {n} replacements; lines={text.count(chr(10)) + 1}")
    for probe in ("`schema`", "20261203"):
        print(f"   leftover {probe!r}: {text.count(probe)}")
