$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\user\Desktop\Finance\codes\trends_recogniser'

$pairs = @(
    @{ File = 'README.md'
       Old = '| error | `schema` / `bad_enum` / `bad_date` | 欄位缺漏、列舉值不合法、日期不是該基金交易日 |'
       New = '| error | `empty` / `bad_enum` / `bad_date` | 沒有資料列、列舉值不合法、日期不是該基金交易日（欄位缺漏由 `load_labels()` 直接拋 `ValueError`，不列為 error code） |' },
    @{ File = 'README.md'
       Old = '| error | `too_short` | `up`/`down` 且 `main` < 10 日（`min_len`）；`range` 不檢查 |'
       New = '| error | `too_short` | `up`/`down` 且短於 `min_len`（`main` = 10 日、`sub` = 5 日，`sub` 尚未啟用）；`range` 不檢查 |' },
    @{ File = 'README.md'
       Old = 'python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20261203.csv'
       New = 'python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20251205.csv --start 2024-01-02 --end 2025-12-05' },
    @{ File = 'README.en.md'
       Old = '| error | `schema` / `bad_enum` / `bad_date` | Missing fields, invalid enum value, date is not a trading day of that fund |'
       New = '| error | `empty` / `bad_enum` / `bad_date` | No rows, invalid enum value, date is not a trading day of that fund (missing columns raise `ValueError` in `load_labels()`, not an error code) |' },
    @{ File = 'README.en.md'
       Old = '| error | `too_short` | `up`/`down` and `main` < 10 days (`min_len`); `range` is not checked |'
       New = '| error | `too_short` | `up`/`down` shorter than `min_len` (`main` = 10 days, `sub` = 5 days, `sub` not yet enabled); `range` is not checked |' },
    @{ File = 'README.en.md'
       Old = 'python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20261203.csv'
       New = 'python -X utf8 scripts\validate_labels.py data\labelled\016452_20240102_20251205.csv --start 2024-01-02 --end 2025-12-05' }
)

$counts = @{}
foreach ($p in $pairs) {
    $text = Get-Content $p.File -Raw -Encoding UTF8
    if (-not $text.Contains($p.Old)) { throw "not found in $($p.File): $($p.Old)" }
    $text = $text.Replace($p.Old, $p.New)
    Set-Content -Path $p.File -Value $text -Encoding UTF8 -NoNewline
    $counts[$p.File] = 1 + ($counts[$p.File] -as [int])
}
$counts.GetEnumerator() | ForEach-Object { "$($_.Key): $($_.Value) replacements" }
foreach ($f in 'README.md','README.en.md') {
    "== $f leftovers =="
    foreach ($pat in '`schema`','20261203') {
        "{0,-12} {1}" -f $pat, (Select-String -Path $f -Pattern ([regex]::Escape($pat))).Count
    }
}
