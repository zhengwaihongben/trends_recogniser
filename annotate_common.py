"""`annotate.py` 與 `annotate_gui.py` 共用的流程常數、命令組裝與 I/O。

兩個入口原本各自複製了一份「validate 輸出解析、驗證子進程呼叫、原始淨值備份、
專案腳本路徑與 python 命令前綴」。集中在這裡之後，命令字串、輸出訊息與錯誤
處理都保持原樣。

這一層刻意不在模組層 import pandas / trendseg（`post_label_retire()` 只在函式內
延遲 import `trendseg.dataio`），讓 `annotate_gui_logic.py` 仍能保持輕量。
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# 與 `trendseg.dataio.PROJECT_ROOT` 同一個專案根目錄（不用 import trendseg 才能算）
ROOT = Path(__file__).resolve().parent

LABELER = "tools/labeler.py"
MAKE_CANDIDATES = "scripts/make_candidates.py"
VALIDATE = "scripts/validate_labels.py"

_TOTAL_RE = re.compile(r"合計\s*\d+\s*檔[：:]\s*(\d+)\s*error,\s*(\d+)\s*warn")
_SEG_RE = re.compile(r"(\d+)\s*段")

# 基金／指數／ETF 代碼：純數字基金（`024973`）、兩字母前綴指數（`SH000001`）、
# 美股等海外 ticker（`USO`、`KWEB`、`ARKK`，1–6 個英文字母）。
# 2026-12-10：原本入口只收 `isdigit()`，導致美股 ticker 的窗口無法在標注器裡
# 開啟或抓取（清單看不到、手動輸入也被擋）。
_FUND_CODE_RE = re.compile(r"^(?:\d+|[A-Za-z]{2}\d{6}|[A-Za-z]{1,6})$")


def is_valid_fund_code(code) -> bool:
    """代碼是否為可接受的基金／指數／ticker 形式（純數字、`SH000001`、`USO`）。"""
    if code is None:
        return False
    return bool(_FUND_CODE_RE.match(str(code).strip()))


def parse_validate_summary(text) -> tuple[int | None, int, int] | None:
    """從 `scripts/validate_labels.py` 的輸出抓 `(段數, error, warn)`。

    合計行抓不到回 None（呼叫端就只印原始輸出，不硬掰結論）；段數抓不到時
    第一項為 None。
    """
    if not text:
        return None
    total = _TOTAL_RE.search(str(text))
    if total is None:
        return None
    seg = _SEG_RE.search(str(text))
    return (int(seg.group(1)) if seg else None, int(total.group(1)), int(total.group(2)))


def python_cmd(script: str, *args: str) -> list[str]:
    """用目前這顆解譯器跑專案腳本；命令字串與原本逐字相同。"""
    return [sys.executable, "-X", "utf8", script, *args]


def run_capture(
    cmd: list[str], *, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """跑子進程並抓輸出（validate 的呼叫參數與原本兩份實作完全相同）。"""
    return subprocess.run(
        cmd,
        cwd=ROOT if cwd is None else cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def backup_raw_file(path: Path | str, backup_root: Path | str) -> Path | None:
    """把既有淨值檔複製到 `<backup_root>/<原檔名>_<YYYYmmdd_HHMMSS>.csv`。

    沒有既有檔回 None；同一秒內連續備份同一檔會加流水號，不覆蓋上一份。
    多窗口時檔名差在窗口段，備份也跟著分得出來。
    """
    src = Path(path)
    if not src.exists():
        return None
    root = Path(backup_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = root / f"{src.stem}_{stamp}.csv"
    serial = 1
    while target.exists():  # 同一秒內連續備份同一檔：不要蓋掉上一份
        target = root / f"{src.stem}_{stamp}_{serial}.csv"
        serial += 1
    target.write_bytes(src.read_bytes())
    return target


def post_label_retire(
    fund: str,
    start,
    end,
    label_path,
    errors: int | None,
    cfg: dict | None = None,
):
    """驗證後回收 non_labelled 窗口檔；回 `(deleted, message)`。

    延遲 import `trendseg.dataio`：本模組的常數與解析函式要能給純邏輯測試使用。
    """
    from trendseg import dataio

    return dataio.post_label_retire(fund, start, end, label_path, errors, cfg)
