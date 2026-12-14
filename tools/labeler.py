"""趨勢分段標注工具（tkinter）。

為什麼長成這樣
--------------
* 使用者要連續標 30–50 檔，**速度與不出錯優先**：
  全鍵盤、單一視窗、除了「存檔/離開」之外不彈對話框。
* 邊界判斷同時需要兩個尺度：整段歷史（看趨勢脈絡）與 ±30 交易日的放大圖
  （看精確轉折）。兩張圖都常駐可見，不需要切換。
* y 軸一律 `log(NAV)`：線性淨值會讓早期的高淨值段看起來比實際更陡，
  直接破壞「up/down」的視覺判斷。
* 「無空隙」的數學全部在 `labeler_logic`，這裡只做按鍵映射、渲染、
  存檔與驗證訊息呈現。

用法
----
    python tools/labeler.py                 # 自動載入第一個還沒審核的窗口
    python tools/labeler.py --fund 016452   # 該檔基金最新的一個窗口
    python tools/labeler.py --fund 016452 --start 2024-01-01 --end 2026-12-04
    python tools/labeler.py --raw data/non_labelled/024973_20250801_20261204.csv
    python tools/labeler.py --list          # 一列一個窗口（代碼／窗口／交易日數／狀態／段數）
    python tools/labeler.py --selftest      # 建視窗→載入→渲染→驗證→關閉，exit 0

資料存取是「每個窗口一個檔」：原始檔 `<code>_<YYYYMMDD>_<YYYYMMDD>.csv`、
標注檔同名放 `data/labelled/`。同一檔基金的不同窗口是不同項目，`n`/`b` 在
窗口層級切換。
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import tkinter as tk
import traceback
import types
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # 以 `python tools\labeler.py` 執行時 sys.path[0] 是 tools/，
    # 少了這一行就 import 不到 trendseg。
    sys.path.insert(0, str(PROJECT_ROOT))


def _bootstrap_env_dlls() -> None:
    """把 conda 環境的 `Library\\bin` 加進 DLL 搜尋路徑（必須早於 numpy 匯入）。

    為什麼需要：這台機器上的 numpy 2.5.4 不是自帶 BLAS 的 wheel（沒有
    `numpy.libs/`），BLAS/LAPACK 要從 `<env>\\Library\\bin\\libblas.dll` 載入。
    直接以 `python.exe tools\\labeler.py` 執行（沒有 conda activate）時那個
    目錄不在 PATH，第一次矩陣乘法會在 delay-load 階段失敗，並以
    **Windows fatal exception 0xC06D007F 直接殺掉整個行程**（不是 Python
    例外，try/except 攔不到）。matplotlib 每次 render 都會呼叫 np.dot
    （transform 矩陣），所以少了這段連一張圖都畫不出來。
    """
    libbin = Path(sys.executable).resolve().parent / "Library" / "bin"
    if not libbin.is_dir():
        return
    prev = os.environ.get("PATH", "")
    if str(libbin) not in prev.split(os.pathsep):
        os.environ["PATH"] = str(libbin) + os.pathsep + prev
    try:
        os.add_dll_directory(str(libbin))
    except (AttributeError, OSError):
        pass  # 非 Windows 或已被加入，忽略


_bootstrap_env_dlls()

# `import trendseg` 會執行 trendseg/_env.bootstrap_env_dlls()（與上面同一套邏輯，
# 幂等：PATH 不重複、add_dll_directory 重複呼叫也無害）。上面那份留著是為了
# 這個檔案被單獨複製到別的專案時仍能跑；兩份並存不會互相干擾。
import trendseg  # noqa: E402,F401

import matplotlib

matplotlib.use("TkAgg")  # 必須在任何 backend 之前決定；此工具不需要其他 backend

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

# 圖上雖以 ASCII 為主，但空狀態（尚未載入基金）與後續改文案會用到中文；
# 不指定 CJK 字型時 matplotlib 只會吐 "Glyph missing" 警告並畫成方框。
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei UI",
    "Microsoft JhengHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

from trendseg import dataio
from trendseg.dataio import cfg_get
from trendseg.labeling import COLUMNS, Issue, load_labels, save_labels, validate
from trendseg.window import (
    DEFAULT_START,
    fmt_window,
    outside_counts,
    parse_day,
    suggest_window,
    window_bounds,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import labeler_logic as L
    from tooltip import Tooltip
else:
    from . import labeler_logic as L
    from .tooltip import Tooltip

__all__ = ["LabelerApp", "main"]


def draft_dir(cfg: dict | None = None) -> Path:
    """草稿目錄：`data/.autosave`（跟著 `[data].label_dir` 走）。

    為什麼掛在 label_dir 旁邊而不是專案根目錄：換資料集（例如 label_dir 指到
    `data/v2/labelled`）時草稿會跟著換，不會出現「草稿是上一個資料集的段」。
    """
    return dataio.get_label_dir(cfg).parent / ".autosave"


# --------------------------------------------------------------------------- #
# 每窗口一個檔：檔名、路徑、原始檔查找
# --------------------------------------------------------------------------- #
# 舊版是「一檔基金一個標注檔」（`data/labelled/<code>.csv`）。改成「一窗口一個
# 檔」之後檔名自帶窗口：`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`，同一檔基金的不同
# 窗口就是不同檔案，`--next` 也才能在「窗口」層級跳（不是「基金」層級）。
#
# 命名與查找一律先問 `trendseg.dataio`（命名規則由資料層維護，這裡不自己硬寫）；
# 資料層還沒提供那組函式時退回本地等價實作，讓標注器在遷移期間仍能跑。
_WINDOW_NAME_RE = re.compile(
    r"^(?P<fund>(?:\d+|[A-Za-z]{2}\d{6}|[A-Za-z]{1,6}))_"
    r"(?P<start>\d{8})_(?P<end>\d{8})$"
)
WINDOW_SUFFIX = ".csv"


def ymd(value) -> str:
    """日期 → `YYYYMMDD`（檔名用；接受 Timestamp/date/`YYYY-MM-DD` 字串）。"""
    return pd.Timestamp(value).normalize().strftime("%Y%m%d")


def _dataio_namer(name: str):
    fn = getattr(dataio, name, None)
    return fn if callable(fn) else None


def raw_filename(fund: str, start, end) -> str:
    """該窗口的原始淨值檔名：`<code>_<YYYYMMDD>_<YYYYMMDD>.csv`。"""
    fn = _dataio_namer("raw_filename")
    if fn is not None:
        return str(fn(fund, start, end))
    return f"{fund}_{ymd(start)}_{ymd(end)}{WINDOW_SUFFIX}"


def label_filename(fund: str, start, end) -> str:
    """該窗口的人手標注檔名（與原始檔同名，只差目錄）。"""
    fn = _dataio_namer("label_filename")
    if fn is not None:
        return str(fn(fund, start, end))
    return f"{fund}_{ymd(start)}_{ymd(end)}{WINDOW_SUFFIX}"


def candidate_filename(fund: str, start, end) -> str:
    """該窗口的預標候選檔名。"""
    fn = _dataio_namer("candidate_filename")
    if fn is not None:
        return str(fn(fund, start, end))
    return f"{fund}_{ymd(start)}_{ymd(end)}{WINDOW_SUFFIX}"


def _mount_under(path: Path, want_dir: Path) -> Path:
    """`path` 不在 `want_dir` 底下時改成 `want_dir/<同檔名>`。

    為什麼要這一層：資料層的路徑函式不一定吃 cfg（`label_path_for` 舊契約就沒有
    這個參數），但標注器允許把 `[data].label_dir` 換掉（換資料集、測試導到暫存
    目錄）。路徑由資料層決定、目錄由呼叫端決定，兩者衝突時以呼叫端的 cfg 為準。
    """
    return path if path.parent == want_dir else want_dir / path.name


def _call_with_cfg(fn, cfg: dict | None, *args):
    """呼叫資料層函式：吃 cfg 就傳（新契約），不吃就退回舊呼叫（遷移期相容）。"""
    if cfg is None:
        return fn(*args)
    try:
        return fn(*args, cfg)
    except TypeError:  # 舊契約沒有 cfg 參數
        return fn(*args)


def label_path_for(fund: str, start, end, cfg: dict | None = None) -> Path:
    """人手標注檔（唯一寫入目標）：`data/labelled/<code>_<s>_<e>.csv`。"""
    maker = _dataio_namer("label_path_for")
    if maker is not None:
        return _mount_under(Path(_call_with_cfg(maker, cfg, fund, start, end)), dataio.get_label_dir(cfg))
    return dataio.get_label_dir(cfg) / label_filename(fund, start, end)


def candidate_path_for(fund: str, start, end, cfg: dict | None = None) -> Path:
    """機器預標候選（可重建，只讀不寫）。"""
    maker = _dataio_namer("candidate_path_for")
    if maker is not None:
        return _mount_under(
            Path(_call_with_cfg(maker, cfg, fund, start, end)), dataio.get_candidate_dir(cfg)
        )
    return dataio.get_candidate_dir(cfg) / candidate_filename(fund, start, end)


def draft_path(fund: str, start, end, cfg: dict | None = None) -> Path:
    """單一窗口的 autosave 草稿：`data/.autosave/<code>_<s>_<e>.csv`。

    草稿也要一窗口一個檔：同一檔基金的兩個窗口若共用一份草稿，切窗口後按
    Ctrl+D 會把另一段的標注倒進現在的畫面。
    """
    return draft_dir(cfg) / label_filename(fund, start, end)


def in_progress_dir(cfg: dict | None = None) -> Path:
    """進行中進度的目錄：`data/in_progress`（跟著 `[data].in_progress_dir` 走）。"""
    return dataio.get_in_progress_dir(cfg)


def in_progress_path(
    fund: str, start, end, cfg: dict | None = None, *, create: bool = False
) -> Path:
    """單一窗口的進行中進度檔：`data/in_progress/<code>_<s>_<e>.csv`。

    `create=False`（預設）不建目錄：判斷「有沒有進度」不該留下空目錄；
    真的要寫檔時才傳 `create=True`。
    """
    maker = _dataio_namer("in_progress_path")
    if maker is not None:
        try:
            made = maker(fund, start, end, cfg, create=create)
        except TypeError:  # 舊契約沒有 create 參數
            made = _call_with_cfg(maker, cfg, fund, start, end)
        return _mount_under(Path(made), in_progress_dir(cfg))
    d = in_progress_dir(cfg)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d / label_filename(fund, start, end)


# 進度語意（兩者不可混用）：
#   reviewed = 有標注檔且檔案裡沒有任何 source=="model" 的行（使用者至少確認過一次）
#   seeded   = 有標注檔但仍含 model 行（種子已落地，可是沒人逐段確認）
# 為什麼不能用「標注檔存在」當進度：候選種子一載入就落地成檔案，用存在性判斷
# 會把「只是打開看一眼」算成標完，使用者就無法從數字判斷還剩幾窗口要審。
REVIEWED, SEEDED, NO_LABEL = "reviewed", "seeded", "none"
# `--list` 的五種狀態（語意沿用舊版，只是把「檔」換成「窗口」）。
CANDIDATE_ONLY = "candidate"
# 進行中：只有 data/in_progress 的進度檔、還沒有 labelled。這是「存了進度、
# 還沒完成」的半成品，跟「未標注」「只有候選」都不一樣，要能一眼分出來。
PROGRESS = "progress"
STATUS_TEXT = {
    REVIEWED: "已審核",
    SEEDED: "已開啟",
    PROGRESS: "進行中",
    CANDIDATE_ONLY: "只有候選",
    NO_LABEL: "未標注",
}


def review_state_of(path: Path) -> str:
    """讀標注檔判斷審核狀態；壞檔或讀不到 source 一律當 SEEDED（不算審核過）。"""
    p = Path(path)
    if not p.exists():
        return NO_LABEL
    try:
        df = load_labels(p)
    except Exception:  # noqa: BLE001 - 壞檔不能算審核過，也不能讓進度爆掉
        return SEEDED
    if "source" not in getattr(df, "columns", ()):
        return SEEDED
    src = df["source"].astype(str).str.strip()
    return SEEDED if bool((src == L.MODEL).any()) else REVIEWED


def _attr(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _entry(fund, path, start, end, days: int = 0) -> "WindowEntry | None":
    """組一個窗口項目；日期解析不出來就回 None（呼叫端當作這個檔不能標）。"""
    try:
        lo = pd.Timestamp(start).normalize()
        hi = pd.Timestamp(end).normalize()
    except (TypeError, ValueError):
        return None
    if pd.isna(lo) or pd.isna(hi) or lo > hi:
        return None
    return WindowEntry(str(fund), Path(path), lo, hi, int(days or 0))


@dataclass(frozen=True)
class WindowEntry:
    """一個可標注的窗口＝一個原始淨值檔（`--next` 的最小單位）。

    `fund` 相同、`start`/`end` 不同的是不同項目：同一檔基金可以有多個窗口，
    它們各有自己的標注檔，切換時不可互相覆蓋。
    """

    fund: str
    path: Path
    start: pd.Timestamp
    end: pd.Timestamp
    days: int = 0

    @property
    def window(self) -> str:
        """`2025-08-01..2026-12-04`（畫面與 --list 都用這個格式）。"""
        return fmt_window(self.start, self.end)

    @property
    def name(self) -> str:
        """原始檔檔名；標注檔與它同名，所以直接當「窗口名稱」顯示。"""
        return self.path.name

    def label_file(self, cfg: dict | None = None) -> Path:
        return label_path_for(self.fund, self.start, self.end, cfg)

    def candidate_file(self, cfg: dict | None = None) -> Path:
        return candidate_path_for(self.fund, self.start, self.end, cfg)

    def progress_file(self, cfg: dict | None = None) -> Path:
        """Ctrl+S 存下來的進行中進度（沒有就回一個「還不存在」的路徑）。"""
        return in_progress_path(self.fund, self.start, self.end, cfg)

    def status(self, cfg: dict | None = None) -> str:
        """已審核／已開啟／進行中／只有候選／未標注（`--list` 與進度列共用）。"""
        state = review_state_of(self.label_file(cfg))
        if state != NO_LABEL:
            return state
        if self.progress_file(cfg).exists():
            return PROGRESS
        return CANDIDATE_ONLY if self.candidate_file(cfg).exists() else NO_LABEL

    def status_text(self, cfg: dict | None = None) -> str:
        return STATUS_TEXT[self.status(cfg)]


def read_raw_file(path) -> pd.DataFrame:
    """讀一個原始淨值檔，回傳與 `dataio.load_raw()` 相同的欄位契約。

    為什麼不直接用 `dataio.load_raw(fund, ...)`：`--raw` 指的是「這個檔」，
    而 `load_raw` 是「這個基金在這個窗口的檔」；兩者在遷移期可能是不同路徑。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到原始淨值檔：{p}")
    reader = getattr(dataio, "_read_nav_csv", None)
    if callable(reader):
        return reader(p)
    # 資料層沒有那個私有解析器時的等價實作（欄位契約見 dataio.load_raw）。
    df = pd.read_csv(p, encoding="utf-8-sig")
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" not in df.columns or "nav" not in df.columns:
        raise ValueError(f"{p} 缺少 Date/NAV 欄位（實際欄位：{list(df.columns)}）")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df = df.dropna(subset=["date", "nav"]).drop_duplicates(subset="date", keep="last")
    df = df.sort_values("date")
    if "dailyreturn" in df.columns:
        df["ret"] = pd.to_numeric(df["dailyreturn"], errors="coerce")
    else:
        df["ret"] = df["nav"].pct_change() * 100.0
    out = df.set_index("date")[["nav", "ret"]].copy()
    out = out[out["nav"] > 0]
    out["log_nav"] = np.log(out["nav"].astype(float))
    out.index.name = "date"
    return out


def _scan_raw_entries(cfg: dict | None = None) -> list[WindowEntry]:
    """自己掃 raw_dir 組窗口清單（`list_raw_entries()` 還不存在時的退路）。

    兩種檔名都吃：`<code>_<s>_<e>.csv`（新，窗口取自檔名）與 `<code>.csv` /
    `<code>_daily_nav.csv`（舊，窗口＝檔案裡的第一個到最後一個交易日）。
    只讀不寫：這裡不搬檔、不改名、不刪檔。
    """
    raw_dir = dataio.get_raw_dir(cfg)
    if not raw_dir.is_dir():
        return []
    suffix = str(getattr(dataio, "NAV_SUFFIX", "_daily_nav"))
    out: list[WindowEntry] = []
    seen: set[tuple[str, pd.Timestamp, pd.Timestamp]] = set()
    for path in sorted(raw_dir.glob("*.csv")):
        m = _WINDOW_NAME_RE.match(path.stem)
        if m:
            fund = m.group("fund").upper()
            bound = (pd.Timestamp(m.group("start")), pd.Timestamp(m.group("end")))
        else:
            stem = path.stem
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
            fund = dataio.fund_code_from_name(stem)
            if fund is None:
                continue  # 說明檔 / 暫存檔
            bound = None
        try:
            index = pd.DatetimeIndex(read_raw_file(path).index)
        except Exception:  # noqa: BLE001 - 壞檔跳過，--list 不該因此爆掉
            continue
        if len(index) == 0:
            continue
        start, end = bound if bound is not None else (index[0], index[-1])
        entry = _entry(fund, path, start, end, len(index))
        if entry is None:
            continue
        key = (entry.fund, entry.start, entry.end)
        if key in seen:
            continue  # `<code>.csv` 與 `<code>_daily_nav.csv` 同時存在時只留一個
        seen.add(key)
        out.append(entry)
    out.sort(key=lambda e: (e.fund, e.start))
    return out


def raw_entries(cfg: dict | None = None) -> list[WindowEntry]:
    """所有可標注窗口（一窗口一列），依 (代碼, 窗口首日) 排序。"""
    lister = _dataio_namer("list_raw_entries")
    if lister is not None:
        for call_args in ((cfg,), ()):
            try:
                got = lister(*call_args)
            except TypeError:  # 舊契約沒有 cfg 參數
                continue
            except Exception:  # noqa: BLE001 - 資料層還沒穩定時退回掃目錄
                break
            ents = [e for e in (_entry_from_object(o) for o in got) if e is not None]
            if ents:
                ents.sort(key=lambda e: (e.fund, e.start))
                return ents
            break
    return _scan_raw_entries(cfg)


def _entry_from_object(obj) -> "WindowEntry | None":
    return _entry(
        _attr(obj, "fund"),
        _attr(obj, "path"),
        _attr(obj, "start"),
        _attr(obj, "end"),
        _attr(obj, "days", 0) or 0,
    )


def _day_or_none(value) -> pd.Timestamp | None:
    try:
        return parse_day(value, name="窗口日期")
    except ValueError:
        return None


def find_raw_window(
    fund: str, start=None, end=None, cfg: dict | None = None
) -> WindowEntry | None:
    """找該基金／該窗口的原始淨值檔；找不到回 None（由呼叫端印中文錯誤）。

    比對順序：精確同名窗口 → 容納整個請求的最窄窗口 → 往後的窗口。
    `start`/`end` 都給 None 時取最新窗口（`--fund X` 的預設行為）。
    """
    name = str(fund)
    mine = [e for e in raw_entries(cfg) if e.fund == name]
    if not mine:
        return None
    finder = _dataio_namer("find_raw")
    if finder is not None:
        try:
            hit = _call_with_cfg(finder, cfg, name, start, end)
        except (TypeError, ValueError, FileNotFoundError):  # 舊簽名或參數不合法
            hit = None
        if hit is not None:
            path = Path(hit)
            for e in mine:
                if e.path == path:
                    return e
            try:
                index = pd.DatetimeIndex(read_raw_file(path).index)
            except Exception:  # noqa: BLE001
                index = None
            if index is not None and len(index):
                return _entry(name, path, index[0], index[-1], len(index))

    lo = _day_or_none(start)
    hi = _day_or_none(end)
    if lo is None and hi is None:
        return max(mine, key=lambda e: (e.end, e.start))
    exact = [
        e
        for e in mine
        if (lo is None or e.start == lo) and (hi is None or e.end == hi)
    ]
    if exact:
        return exact[0]
    if lo is not None and hi is not None:
        inside = [e for e in mine if e.start <= lo and e.end >= hi]
        if inside:
            return min(inside, key=lambda e: (e.end - e.start))
    if lo is not None:
        later = [e for e in mine if e.start >= lo]
        if later:
            return later[0]
    if hi is not None:
        earlier = [e for e in mine if e.end <= hi]
        if earlier:
            return earlier[-1]
    return None


def entry_from_raw_path(value, cfg: dict | None = None) -> WindowEntry | None:
    """`--raw <path>`：直接指定原始檔，優先於 `--fund`。

    基金代碼與窗口優先取自檔名（`<code>_<s>_<e>.csv`）；舊命名
    （`<code>.csv` / `<code>_daily_nav.csv`）則以檔案內容的首末交易日為窗口。
    """
    p = Path(value)
    if not p.is_absolute():
        p = p if p.exists() else PROJECT_ROOT / p
    if not p.exists() or p.is_dir():
        return None
    m = _WINDOW_NAME_RE.match(p.stem)
    if m:
        fund = m.group("fund").upper()
        bound = (pd.Timestamp(m.group("start")), pd.Timestamp(m.group("end")))
    else:
        stem = p.stem
        suffix = str(getattr(dataio, "NAV_SUFFIX", "_daily_nav"))
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
        fund = dataio.fund_code_from_name(stem) or p.parent.name
        bound = None
    try:
        index = pd.DatetimeIndex(read_raw_file(p).index)
    except Exception:  # noqa: BLE001 - 壞檔當作「找不到」
        return None
    if len(index) == 0:
        return None
    start, end = bound if bound is not None else (index[0], index[-1])
    return _entry(fund, p, start, end, len(index))

# 三色必須可區分但不刺眼：紅/綠用去飽和版本，灰用中性灰。
LABEL_COLORS = {"up": "#b53d4c", "down": "#257445", "range": "#7f8c8d"}
LABEL_BG = {"up": "#f3dcdc", "down": "#dcebe1", "range": "#efefef"}
LINE_COLOR = "#274060"
CURSOR_COLOR = "#d97706"
GRID_COLOR = "#e6e6e6"

KEYTAG = "LabelerKeys"  # 自訂 bindtag：讓按鍵先於 widget class 綁定被處理

# 新基金（沒有 labelled / candidates）時均分成幾段當起點。規格期望每檔 10–15 段，
# 先給 10 段，使用者只要微調邊界而不是從一整條線開始切。
SEED_SEGMENTS = 10

# 來源種類（狀態列要講清楚現在看的是哪一種）。
# blank 是一條走勢線的空白畫布；labelled 是已完成的標注；progress 是 Ctrl+S
# 存下來的半成品；candidates 是機器預標；auto 是「開檔時自己挑」（見 auto_source）。
SOURCE_BLANK = "blank"
SOURCE_LABELLED = "labelled"
SOURCE_PROGRESS = "progress"
SOURCE_CANDIDATES = "candidates"
SOURCE_AUTO = "auto"
SOURCE_TEXT = {
    SOURCE_AUTO: "自動",
    SOURCE_BLANK: "空白",
    SOURCE_LABELLED: "既有標注",
    SOURCE_PROGRESS: "進行中進度",
    SOURCE_CANDIDATES: "預標候選",
}

# 標籤的中文顯示（工具列下拉用；內部一律用 up/down/range）
LABEL_TEXT = {"up": "上漲", "down": "下跌", "range": "區間"}
LABEL_BY_TEXT = {v: k for k, v in LABEL_TEXT.items()}

# ---- 滑鼠互動的常數 ---------------------------------------------------- #
BOUNDARY_TOL_PX = 6  # 距離段界虛線幾像素內算「抓到邊界」（游標才變雙箭頭）
CLICK_SLOP_PX = 4  # 按下到放開位移小於這個值就當「點擊」（不是框選）
MIN_VISIBLE_BARS = 30  # 滾輪縮到最近也要留 30 個交易日
DRAG_REDRAW_MS = 40  # 拖曳時的重繪節流（25 fps，夠順且不吃滿 CPU）
BAND_COLOR = "#3b6ea5"

HINT = L.HINT_SHORT

# 版面相關的節流與尺寸
RESIZE_REDRAW_MS = 180  # 縮放視窗後多久才重繪（≥150 ms：不要每個像素都重畫兩張圖）
HELP_SIZE = "780x580"  # F1 說明視窗的初始大小


def _now() -> str:
    return time.strftime("%H:%M:%S")


# 狀態快照用：欄位原本不存在（換版本的物件）跟「值是 None」要分得出來。
_MISSING = object()


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass


def _num2stamp(value: float | None) -> pd.Timestamp | None:
    """matplotlib 的 x 座標（float）→ 當日 Timestamp。"""
    if value is None or not np.isfinite(value):
        return None
    dt = mdates.num2date(value)  # 帶 UTC tz
    return pd.Timestamp(dt).tz_localize(None).normalize()


def auto_source(entry: WindowEntry, cfg: dict | None = None) -> str:
    """開檔時的種子優先序：labelled → in_progress → candidates → 空白。

    為什麼 labelled 最優先：那是「已完成」的檔，重開時當然先看它，否則使用者
    會以為自己的完成品不見了。in_progress 排第二——它是上次 Ctrl+S 的半成品，
    比機器候選更接近使用者真正的判斷。
    """
    if entry.label_file(cfg).exists():
        return SOURCE_LABELLED
    if entry.progress_file(cfg).exists():
        return SOURCE_PROGRESS
    if entry.candidate_file(cfg).exists():
        return SOURCE_CANDIDATES
    return SOURCE_BLANK


# --------------------------------------------------------------------------- #
# 完成一個窗口（純函式：不碰 GUI，selftest 與測試都用臨時目錄直接驗）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FinishReport:
    """「完成並關閉」的落地結果。"""

    labelled: Path
    backup: Path | None
    raw_deleted: bool
    raw_message: str
    progress_removed: bool
    draft_removed: bool
    # 草稿比匯出的標注新時不刪，改搬到 data/.tmp/：這裡是它的新路徑。
    draft_kept: Path | None = None


def finish_error_message(errs, limit: int = 8) -> str:
    """「無法完成」對話框的內容：最多 `limit` 條 error，最後一行是總數。"""
    lines = [f"[error] {issue.code}: {issue.msg}" for issue in list(errs)[:limit]]
    lines.append(f"共 {len(errs)} 個 error，請修正後再完成")
    return "\n".join(lines)


def retire_blocker_message(blockers, limit: int = 8) -> str:
    """「無法完成（原始檔不能退休）」對話框的內容：每行一條原因，最後一行是總數。"""
    lines = [str(blocker) for blocker in list(blockers)[:limit]]
    lines.append(f"共 {len(blockers)} 個問題，請修正後再完成（原始檔尚未被刪除）")
    return "\n".join(lines)


def clear_progress(
    fund: str,
    start,
    end,
    cfg: dict | None = None,
    *,
    baseline: os.stat_result | None = None,
    exported_bytes: bytes | None = None,
) -> tuple[bool, bool, Path | None]:
    """清掉該窗口的進度檔與草稿；回 `(進度已刪, 草稿已刪, 保留下來的草稿)`。

    草稿**比這次匯出的內容新**時不能刪：那代表「存了 labelled 之後又改了東西」
    （F5 重讀後繼續標、或上次完成後又動過），刪掉等於把使用者最後那幾筆判斷
    一起刪了。這種草稿改放到 `data/.tmp/` 留給人看，不擋完成流程。
    """
    progress_gone = False
    path = in_progress_path(fund, start, end, cfg)
    try:
        if path.exists():
            path.unlink()
            progress_gone = True
    except OSError as exc:  # noqa: BLE001 - 刪不掉不該讓「完成」整個失敗
        print(f"[labeler] 刪除 {path} 失敗：{exc}", file=sys.stderr)

    draft = draft_path(fund, start, end, cfg)
    if not draft.exists():
        return progress_gone, False, None
    kept: Path | None = None
    if draft_holds_newer_edits(draft, baseline, exported_bytes):
        kept = keep_draft_aside(draft, cfg)
        if kept is not None:
            print(f"[labeler] 草稿比匯出的標注新，保留為 {kept}")
            return progress_gone, False, kept
    try:
        draft.unlink()
        return progress_gone, True, None
    except OSError as exc:  # noqa: BLE001
        print(f"[labeler] 刪除 {draft} 失敗：{exc}", file=sys.stderr)
        return progress_gone, False, None


def scratch_dir(cfg: dict | None = None) -> Path:
    """用完即可丟的暫存目錄：`data/.tmp`（跟著 `[data].label_dir` 走）。"""
    return dataio.get_label_dir(cfg).parent / ".tmp"


def draft_holds_newer_edits(
    draft: Path,
    baseline: os.stat_result | None,
    exported_bytes: bytes | None = None,
) -> bool:
    """草稿裡是不是還有「這次匯出的 labelled 沒有的東西」。

    兩個訊號，任何一個成立就當成有東西要留：
    * 內容和剛寫出去的 CSV 不一樣（`exported_bytes`）——草稿是另一份判斷；
    * 草稿比被覆蓋的舊 labelled 新（mtime、size 一起比）。

    `baseline` 是**覆寫前**那個 labelled 的 stat；沒有舊檔時（第一次完成）
    只有在草稿內容與匯出內容不同時才保留。
    """
    d = Path(draft)
    if not d.exists():
        return False
    if exported_bytes is not None:
        try:
            if d.read_bytes() == exported_bytes:
                # 內容一模一樣：這次匯出已經把草稿的東西全寫進 labelled 了。
                return False
        except OSError:
            return True  # 讀不到就假設有東西，不要刪
    if baseline is None:
        return exported_bytes is not None
    try:
        st = d.stat()
    except OSError:
        return True
    return (st.st_mtime_ns, st.st_size) > (baseline.st_mtime_ns, baseline.st_size)


def keep_draft_aside(draft: Path, cfg: dict | None = None) -> Path | None:
    """把較新的草稿搬進 `data/.tmp/`（檔名加時間戳），回新路徑；失敗回 None。"""
    src = Path(draft)
    try:
        d = scratch_dir(cfg)
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = d / f"{src.name}.{stamp}"
        n = 1
        while dest.exists():
            dest = d / f"{src.name}.{stamp}.{n}"
            n += 1
        os.replace(src, dest)
        return dest
    except OSError as exc:  # noqa: BLE001 - 搬不動就退回「照原樣留著」
        print(f"[labeler] 保留草稿 {src} 失敗：{exc}", file=sys.stderr)
        return None


def commit_window(
    fund: str, start, end, frame: pd.DataFrame, cfg: dict | None = None
) -> FinishReport:
    """把「完成」該落地的三件事做完（驗證由呼叫端先做）。

    順序是刻意的：先寫 labelled（含 `.bak`），成功之後才刪原始檔。反過來的話
    一旦寫檔失敗，原始淨值就沒了，這個窗口等於永久消失。
    """
    target = label_path_for(fund, start, end, cfg)
    target.parent.mkdir(parents=True, exist_ok=True)
    bak = target.with_name(target.name + ".bak")
    backup: Path | None = None
    # 覆寫前先記下舊 labelled 的 stat：草稿「比舊檔新」就是這次要保護的訊號。
    baseline: os.stat_result | None = None
    try:
        if target.exists():
            baseline = target.stat()
            bak.write_bytes(target.read_bytes())
            backup = bak
    except OSError:
        backup = None  # 備份失敗不該擋完成（與存檔同一套規則）
    save_labels(frame, target)  # 失敗就往上丟：呼叫端負責顯示，且還沒動原始檔
    try:
        exported = target.read_bytes()
    except OSError:
        exported = None
    raw_deleted, raw_message = dataio.post_label_retire(
        fund, start, end, labelled_path=target, errors=0, cfg=cfg
    )
    if raw_deleted:
        print(f"[labeler] 完成：{raw_message}")
    else:
        print(f"[labeler] 完成：{raw_message}（沒有原始檔可刪，跳過）")
    progress_removed, draft_removed, draft_kept = clear_progress(
        fund, start, end, cfg, baseline=baseline, exported_bytes=exported
    )
    return FinishReport(
        labelled=target,
        backup=backup,
        raw_deleted=raw_deleted,
        raw_message=raw_message,
        progress_removed=progress_removed,
        draft_removed=draft_removed,
        draft_kept=draft_kept,
    )


class LabelerApp:
    """整個 GUI 的狀態與行為。刻意不做成 ttk.Frame 子類，方便 selftest 直接呼叫方法。"""

    def __init__(
        self,
        root: tk.Tk,
        *,
        autosave: bool = True,
        autosave_seconds: float = 30.0,
        zoom_pad: int = 30,
        persist_seeds: bool = True,
        window_start: str | None = None,
        window_end: str | None = None,
        cfg: dict | None = None,
        conflict_note: str | None = None,
    ) -> None:
        self.root = root
        self.cfg = dataio.load_config() if cfg is None else cfg
        self.conflict_note = conflict_note
        # 標注窗口（None = 不裁，維持全歷史）。格式先解析一次：main 已經先驗過，
        # 真漏掉時寧可大聲失敗，也不要默默標到全歷史。
        self.window_start = parse_day(window_start, name="開始日期")
        self.window_end = parse_day(window_end, name="結束日期")
        if (
            self.window_start is not None
            and self.window_end is not None
            and self.window_start > self.window_end
        ):
            raise ValueError(
                f"開始日期 {self.window_start.date()} 晚於結束日期 {self.window_end.date()}"
            )
        # 可標注的「窗口」清單：一列一個原始淨值檔。舊版是一檔基金一列；改成
        # 每窗口一個檔之後，同一檔基金可以有多個窗口，`n`/`b` 與進度都以此為單位。
        self.entries: list[WindowEntry] = raw_entries(self.cfg)
        # 基金清單一律來自 data/non_labelled（有淨值才標得動），不掃舊的
        # fund_analyzer/output：舊目錄可能還有已下市或沒匯出的基金。
        self.funds = sorted({e.fund for e in self.entries}) or dataio.list_raw_funds(
            cfg=self.cfg
        )
        self.autosave = bool(autosave)
        self.autosave_ms = int(max(5.0, float(autosave_seconds)) * 1000)
        self.zoom_pad = int(max(5, zoom_pad))
        # selftest 用 False：種子自動寫檔會污染 data/labelled（驗收要求只有真
        # 正標過的檔），所以測試路徑要能「只載入不落地」。
        self.persist_seeds = bool(persist_seeds)
        # 其他窗口的審核狀態快取（reviewed/seeded），以標注檔路徑為 key。每次編輯
        # 只重算目前這個窗口，否則每按一次方向鍵就要讀 10 個 CSV。存檔/換窗口時清掉。
        self._state_cache: dict[str, str] = {}

        # ---- 目前窗口的狀態 -------------------------------------------- #
        # entry 是「這個窗口」的身分（代碼＋首末交易日＋原始檔路徑）；同一檔基金的
        # 另一個窗口是另一個 entry，兩者的標注檔、草稿、進度都各自獨立。
        self.entry: WindowEntry | None = None
        self.raw_path: Path | None = None
        self.window_name = ""  # 目前窗口對應的檔名（標題列／狀態列顯示）
        # 畫面內容是不是「標注檔裡的那一份」：空白開始時畫面是種子、不是檔案內容，
        # 所以那時即使檔案存在、dirty=False 也不能算已審核（見 _state_of_entry）。
        self.memory_from_file = False
        self.fund: str | None = None
        self.nav: pd.DataFrame | None = None
        self.index: pd.DatetimeIndex | None = None
        self.logy: np.ndarray | None = None
        self.segs: list[L.Segment] = []
        self.sel: int = 0
        self.cursor: pd.Timestamp | None = None
        self.issues: list[Issue] = []
        self.history = L.UndoStack(50)  # 規格要求至少 20 步，這裡給 50
        self.mod_count = 0
        self.dirty = False
        self._extra: pd.DataFrame | None = None  # 非 main 的列（目前是 sub），存檔時原樣寫回
        self._notes: list[str] = []
        self._syncing = False
        self._hint_default = HINT
        self.last_save_ts = ""
        self.last_draft_ts = ""
        # 狀態列第三列要顯示「哪個檔案」：通常是 labelled，但按了 Ctrl+S 之後
        # 要改成 in_progress 的進度檔，否則畫面剛存的東西在哪裡看不出來。
        self.status_target: Path | None = None
        self.last_progress_ts = ""

        # ---- 來源與互動狀態 -------------------------------------------- #
        # 目前畫面是「空白／既有標注／預標候選」哪一種；狀態列要顯示，
        # 存檔決策（空白且沒動過就不寫檔）也靠它。
        self.source_kind = SOURCE_BLANK
        self.has_labelled_file = False
        self.has_candidate_file = False
        self.has_progress_file = False
        # 目前標籤：滑鼠框選新段時用它（1/2/3 會同步改這裡，工具列下拉也可以）
        self.label_mode = "range"
        # 本窗口「至少出現過一次明確的標注動作」了嗎？只由 set_label／框選／
        # p、a 確認、或載入本來就有人工痕跡的檔案設成 True。切分/合併/移邊界
        # 不算：否則空白畫布按一次 `s` 就變成「審核完成」（見 _review_gate）。
        self.decided = False
        # 滑鼠拖曳：{"kind": "pending"|"boundary"|"range", ...}
        self._drag: dict | None = None
        self._band: Rectangle | None = None  # 框選時的半透明矩形
        self._pending_redraw: str | None = None
        self._last_redraw = 0.0
        self._hover_text = None  # 日期提示用的 Annotation（建立一次後重用）
        self._hover_txt: str = ""
        self._hover_flip: tuple[bool, bool] = (False, False)
        self._cursor_shape: dict[int, str] = {}  # 每張圖目前的游標形狀（避免重複 configure）
        # 每張圖「畫完當下」的座標範圍。hover 只讀不寫；萬一被自動縮放
        # 撐開就拿這裡還原（見 _check_limits）。
        self._locked_limits: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        # 只有在 --selftest 或 TRENDSEG_DEBUG=1 時才印 hover 的除錯訊息
        self.hover_debug = os.environ.get("TRENDSEG_DEBUG") == "1"
        # 全歷史圖的時間軸視窗（None = 全歷史）；放大圖不縮放
        self.view: tuple[pd.Timestamp, pd.Timestamp] | None = None
        # 本窗口實際套用的 main 段長下限（短窗口自適應，見 refresh_validation）
        self.min_len_eff = 10
        self._menu: tk.Menu | None = None

        # ---- 版面狀態 -------------------------------------------------- #
        # chart_zoom：隱藏右側表格與驗證區，讓兩張圖撐滿整個寬度（工具列鈕切換）
        # fullscreen：F11。兩個是獨立狀態，可以同時開。
        self.chart_zoom = False
        self.fullscreen = False
        self._help_win: tk.Toplevel | None = None
        self._resize_job: str | None = None  # 節流重繪的 after id
        self._last_geom: tuple[int, int] | None = None  # 上一次的視窗尺寸

        # 圖高是「請求高度」的主要來源：窗口比請求矮時，grid 會把最下面的驗證區
        # 擠到視窗外（高 DPI 的 744 px 視窗就會發生），所以基準高度取小一點，
        # 多出來的空間再由 rowconfigure 的 weight 分給兩張圖。
        self.fig_full = Figure(figsize=(8.8, 3.5), dpi=100, constrained_layout=True)
        self.fig_zoom = Figure(figsize=(8.8, 1.8), dpi=100, constrained_layout=True)

        self._build_ui()
        self._install_keytag(self.root)
        self.root.bind_class(KEYTAG, "<KeyPress>", self._on_key)

        if self.autosave:
            self.root.after(self.autosave_ms, self._autosave_tick)
        self._refresh_all()

    # ------------------------------------------------------------------ #
    # 介面
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        self.root.title("趨勢分段標注工具")
        # 目標尺寸 1400x900，但小螢幕上硬套會讓視窗超出畫面、右側欄位被切掉，
        # 所以以實際螢幕為上限，並置中（工具列與進度文字才不會跑到畫面外）。
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width = min(1400, max(1024, screen_w - 80))
        height = min(900, max(680, screen_h - 120))
        self.root.geometry(f"{width}x{height}+{max(0, (screen_w - width) // 2)}+{max(0, (screen_h - height) // 3)}")
        self.root.minsize(min(1180, width), min(720, height))
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)

        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        # 中文介面需要 CJK 字型，否則會出現方塊字。
        self.root.option_add("*Font", ("Microsoft JhengHei UI", 10))
        style.configure("Treeview", rowheight=21, font=("Consolas", 9))
        style.configure("Treeview.Heading", font=("Microsoft JhengHei UI", 9))

        self.root.rowconfigure(1, weight=3, minsize=200)
        self.root.rowconfigure(2, weight=2, minsize=140)
        self.root.rowconfigure(3, weight=0)
        self.root.columnconfigure(0, weight=1)

        # ---- 工具列 ---------------------------------------------------- #
        # 三列：①基金＋來源三鍵 ②目前標籤＋看圖工具 ③檔名與存檔狀態。
        # 原本全部擠在同一列，1280 寬時「目前標籤」和右邊的進度文字會把左邊
        # 兩顆按鈕壓到互相遮蓋；拆列之後每一列的需求寬度只剩一半左右（實際
        # 數字見 labeler_logic.TOOLBAR_ROWS 與 toolbar_required_width_px）。
        bar = ttk.Frame(self.root, padding=(8, 6, 8, 4))
        bar.grid(row=0, column=0, sticky="ew")

        if self.conflict_note:
            ttk.Label(
                bar, text=self.conflict_note, foreground="#b00020", anchor="w"
            ).pack(fill="x", pady=(0, 2))

        row1 = ttk.Frame(bar)
        row1.pack(fill="x")
        ttk.Label(row1, text="基金").pack(side="left")
        self.cbo_fund = ttk.Combobox(
            row1, values=self.funds, width=L.TOOLBAR_ITEM_WIDTH["fund_combo"],
            state="readonly",
        )
        self.cbo_fund.pack(side="left", padx=(4, 6))
        self.cbo_fund.bind("<<ComboboxSelected>>", self._on_combo_select)
        self.btn_load = ttk.Button(
            row1, text="載入", width=L.TOOLBAR_ITEM_WIDTH["load"], command=self._on_load_click
        )
        self.btn_load.pack(side="left")

        # 來源三鍵：空白開始／載入既有標注／載入預標候選。使用者抱怨「一打開
        # 就有灰灰的預劃分」，所以預設是空白，要載入什麼由這三個按鈕決定。
        ttk.Separator(row1, orient="vertical").pack(side="left", fill="y", padx=8)
        self.btn_blank = ttk.Button(
            row1, text="空白開始", width=L.TOOLBAR_ITEM_WIDTH["blank"],
            command=self._on_blank_click,
        )
        self.btn_blank.pack(side="left")
        self.btn_labelled = ttk.Button(
            row1, text="載入既有標注", width=L.TOOLBAR_ITEM_WIDTH["labelled"],
            command=self._on_load_labelled,
        )
        self.btn_labelled.pack(side="left", padx=(4, 0))
        self.btn_candidates = ttk.Button(
            row1, text="載入預標候選", width=L.TOOLBAR_ITEM_WIDTH["candidates"],
            command=self._on_load_candidates,
        )
        self.btn_candidates.pack(side="left", padx=(4, 0))

        # 第二列：「目前標籤」（滑鼠框選要用的）＋「圖表放大」與「操作說明」。
        # 這三個都是「看畫面」而不是「選資料」的工具，跟第一列的來源鍵分開放。
        row2 = ttk.Frame(bar)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Label(row2, text="目前標籤").pack(side="left")
        self.var_label = tk.StringVar(value="區間")
        self.cbo_label = ttk.Combobox(
            row2, textvariable=self.var_label, values=list(LABEL_TEXT.values()),
            width=L.TOOLBAR_ITEM_WIDTH["label_combo"], state="readonly",
        )
        self.cbo_label.pack(side="left", padx=(4, 0))
        self.cbo_label.bind("<<ComboboxSelected>>", self._on_label_combo)

        # 存進度（Ctrl+S）與完成並關閉（Ctrl+E）：兩顆都在「目前標籤」右邊、
        # 「圖表放大」左邊。寬度用 labeler_logic 的模型（中文字要兩倍寬），
        # 不然「完成並關閉」會被裁成「完成並關…」。
        self.btn_save = ttk.Button(
            row2, text="存進度", width=L.TOOLBAR_ITEM_WIDTH["save"],
            command=self.save_progress,
        )
        self.btn_save.pack(side="left", padx=(14, 0))
        self.btn_finish = ttk.Button(
            row2, text="完成並關閉", width=L.TOOLBAR_ITEM_WIDTH["finish"],
            command=self.finish,
        )
        self.btn_finish.pack(side="left", padx=(4, 0))

        self.btn_chart_zoom = ttk.Button(
            row2, text="圖表放大", width=L.TOOLBAR_ITEM_WIDTH["zoom"],
            command=self.toggle_chart_zoom,
        )
        self.btn_chart_zoom.pack(side="left", padx=(14, 0))
        self.btn_help = ttk.Button(
            row2, text="操作說明", width=L.TOOLBAR_ITEM_WIDTH["help"],
            command=self.show_help,
        )
        self.btn_help.pack(side="left", padx=(4, 0))

        # 進度靠右：它會隨載入的窗口變長，靠右才不會把左邊的按鈕推歪。
        # 顯示用的是裁短版（var_progress_disp），完整字串留在 var_progress 給
        # 測試與程式用——不然一個長進度字串就會把視窗最小寬度撐大，窄視窗下
        # 右邊的表格會被推出畫面。
        self.var_progress = tk.StringVar(value="")
        self.var_progress_disp = tk.StringVar(value="")
        self.var_progress.trace_add("write", self._sync_progress_disp)
        ttk.Label(row2, textvariable=self.var_progress_disp, foreground="#555").pack(side="right")

        # 第三列：檔名、來源、存檔狀態。存檔狀態先靠右擺——視窗變窄時被裁掉
        # 的應該是路徑，不是「● 未存檔」。
        row3 = ttk.Frame(bar)
        row3.pack(fill="x", pady=(4, 0))
        self.lbl_save = ttk.Label(row3, text="")
        self.lbl_save.pack(side="right")
        self.var_file = tk.StringVar(value="(未載入)")
        self.var_file_disp = tk.StringVar(value="(未載入)")
        self.var_file.trace_add("write", self._sync_file_disp)
        ttk.Label(row3, textvariable=self.var_file_disp, foreground=LINE_COLOR).pack(side="left")
        # 來源一定要看得見：同樣的圖，可能是空白畫布、既有標注或機器預標，
        # 沒講清楚使用者會以為自己的標注不見了。
        self.lbl_source = ttk.Label(row3, text="", foreground="#8a4b00")
        self.lbl_source.pack(side="left", padx=(14, 0))

        # selftest／除錯用：這兩列是「不能重疊」的範圍（見 toolbar_problems）
        self._bar_rows = (row1, row2)

        # ---- 中段：整段歷史圖 + 段落表格 ------------------------------- #
        mid = ttk.Frame(self.root)
        mid.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 4))
        mid.rowconfigure(0, weight=1)
        mid.columnconfigure(0, weight=1)

        left = ttk.Frame(mid)
        left.grid(row=0, column=0, sticky="nsew")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.canvas_full = FigureCanvasTkAgg(self.fig_full, master=left)
        # 需求尺寸設成 1x1：matplotlib 的畫布會跟 Figsize（吋xDPI）要固定像素，
        # 兩張圖加起來就把視窗的最小寬度撐到 1311px，1280 的視窗只好把右邊的
        # 表格推出畫面。設小之後「要多大」由 grid 的 weight 決定，圖會跟著視窗長。
        self.canvas_full.get_tk_widget().configure(width=1, height=1)
        self.canvas_full.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.ax_full = self.fig_full.add_subplot(111)
        self._connect_canvas(self.canvas_full, "full")

        right = ttk.Frame(mid, padding=(6, 0, 0, 0))
        right.grid(row=0, column=1, sticky="ns")
        right.rowconfigure(1, weight=1)
        # 記下來給「圖表放大」用：隱藏右欄時 column 1 沒有 weight，多出來的
        # 寬度會全部給左邊的圖（column 0 的 weight=1）。
        self.right_panel = right

        cols = ("idx", "start", "end", "days", "label", "source")
        heads = {"idx": "#", "start": "start", "end": "end", "days": "days", "label": "label", "source": "source"}
        # 右欄盡量貼近 320px，但日期與 source 值不能截斷（截斷會讓人看錯段），
        # 所以欄寬以「10 碼日期」「12 碼 source」能完整顯示為下限。
        widths = {"idx": 30, "start": 86, "end": 86, "days": 40, "label": 48, "source": 100}
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=8, selectmode="browse")
        for col in cols:
            self.tree.heading(col, text=heads[col])
            self.tree.column(col, width=widths[col], minwidth=widths[col] - 10, stretch=False, anchor="w")
        for name, bg in LABEL_BG.items():
            self.tree.tag_configure(name, background=bg)
        self.tree.grid(row=0, column=0, rowspan=2, sticky="nsew")
        sb = ttk.Scrollbar(right, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.grid(row=0, column=1, rowspan=2, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        ttk.Label(
            right, text="本檔 source 統計：", foreground="#666", font=("Microsoft JhengHei UI", 8)
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.var_sources = tk.StringVar(value="")
        ttk.Label(
            right, textvariable=self.var_sources, foreground="#666", font=("Consolas", 8)
        ).grid(row=3, column=0, columnspan=2, sticky="w")

        # ---- 放大圖 ---------------------------------------------------- #
        zoom = ttk.Frame(self.root)
        zoom.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 4))
        zoom.rowconfigure(0, weight=1)
        zoom.columnconfigure(0, weight=1)
        self.canvas_zoom = FigureCanvasTkAgg(self.fig_zoom, master=zoom)
        self.canvas_zoom.get_tk_widget().configure(width=1, height=1)
        self.canvas_zoom.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.ax_zoom = self.fig_zoom.add_subplot(111)
        self._connect_canvas(self.canvas_zoom, "zoom")

        # ---- 驗證訊息區 ------------------------------------------------ #
        vf = ttk.LabelFrame(self.root, text="驗證訊息", padding=(4, 2))
        vf.grid(row=3, column=0, sticky="nsew", padx=8, pady=(0, 4))
        # 「圖表放大」時整塊收起來（grid_remove），把高度讓給兩張圖。
        self.val_frame = vf
        vf.rowconfigure(0, weight=1)
        vf.columnconfigure(0, weight=1)
        self.txt_val = tk.Text(
            vf, height=6, wrap="none", state="disabled", relief="flat",
            background="#fbfbfb", font=("Microsoft JhengHei UI", 9),
        )
        vsb = ttk.Scrollbar(vf, orient="vertical", command=self.txt_val.yview)
        self.txt_val.configure(yscrollcommand=vsb.set)
        self.txt_val.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.txt_val.tag_configure("error", foreground="#b00020")
        self.txt_val.tag_configure("warn", foreground="#b26a00")
        self.txt_val.tag_configure("ok", foreground="#1b5e20")
        self.txt_val.tag_configure("head", foreground="#111", font=("Microsoft JhengHei UI", 9, "bold"))
        self.txt_val.tag_configure("note", foreground="#666")

        # ---- 快捷鍵提示 ------------------------------------------------ #
        # 只有一行：完整的按鍵表在 F1 視窗，這裡只負責「記得有這些鍵」。
        self.var_hint = tk.StringVar(value=self._hint_default)
        self.lbl_hint = ttk.Label(
            self.root, textvariable=self.var_hint, foreground="#777",
            font=("Microsoft JhengHei UI", 8), padding=(8, 0, 8, 4),
        )
        self.lbl_hint.grid(row=4, column=0, sticky="ew")

        # ---- 滑鼠提示（tooltip） --------------------------------------- #
        # 停 450 ms 才出現、同一時間只有一個（見 tools/tooltip.py）。
        # 文案全部放在 labeler_logic.TOOLTIPS，改文字不必動版面程式。
        self._tooltips = [
            Tooltip(
                self.cbo_fund,
                "基金：這裡列出這台電腦已有原始淨值檔的基金。\n"
                "選一個再按「載入」；也可以按 n / b 直接跳下一個／上一個基金。",
            ),
            Tooltip(self.btn_load, L.tooltip_for("load")),
            Tooltip(self.btn_blank, L.tooltip_for("blank")),
            Tooltip(self.btn_labelled, L.tooltip_for("labelled")),
            Tooltip(self.btn_candidates, L.tooltip_for("candidates")),
            Tooltip(self.cbo_label, L.tooltip_for("label_mode")),
            Tooltip(self.btn_save, L.tooltip_for("save")),
            Tooltip(self.btn_finish, L.tooltip_for("finish")),
            Tooltip(self.btn_chart_zoom, self._zoom_tooltip),
            Tooltip(self.btn_help, L.tooltip_for("help")),
            Tooltip(self.lbl_hint, L.HINT_TOOLTIP),
        ]

        # 視窗大小一變（縮放、F11、圖表放大）就排一次節流重繪：matplotlib 的
        # canvas 會自己跟著 grid 長大，但刻度、標題、hover 快取要重畫才正確。
        self.root.bind("<Configure>", self._on_root_configure, add="+")

    def _install_keytag(self, widget) -> None:
        """把自訂 bindtag 插到最前面。

        為什麼不用 root.bind("<KeyPress>")：Treeview 的 class 綁定會先跑，
        ↑/↓ 會先移動表格焦點/選取，造成一次按鍵動兩段。自訂 tag 排在
        widget/class 之前，處理完回傳 "break" 就能完全接管。
        """
        try:
            tags = widget.bindtags()
            if KEYTAG not in tags:
                widget.bindtags((KEYTAG,) + tags)
        except tk.TclError:
            return
        for child in widget.winfo_children():
            self._install_keytag(child)

    # ------------------------------------------------------------------ #
    # 版面：縮放重繪、圖表放大、全螢幕、操作說明
    # ------------------------------------------------------------------ #
    def _on_root_configure(self, event) -> None:
        """視窗大小變了就排一次節流重繪。

        只認 root 自己的事件：子控件的 Configure 會一直往上冒，不擋掉會變成
        無限重繪。尺寸沒變也直接跳過——移動視窗同樣會送 Configure。
        """
        if event.widget is not self.root:
            return
        size = (int(event.width), int(event.height))
        if size == self._last_geom:
            return
        self._last_geom = size
        self._schedule_redraw()

    def _schedule_redraw(self, *, delay: int = RESIZE_REDRAW_MS) -> None:
        """排一次延遲重繪；期間又變尺寸就取消前一個，只留最後一次。

        為什麼要節流：拖著視窗邊框縮放時 Configure 一秒會來幾十次，每次都
        重畫兩張圖（各數十毫秒）會讓視窗跟不上滑鼠。
        """
        if self._resize_job is not None:
            try:
                self.root.after_cancel(self._resize_job)
            except tk.TclError:
                pass
            self._resize_job = None
        self._resize_job = self.root.after(max(0, int(delay)), self._resize_redraw)

    def _resize_redraw(self) -> None:
        """節流到期後真的重畫：matplotlib 只改了 canvas 尺寸，刻度與標題
        要重畫才會重新排版（不然字會疊在一起）。"""
        self._resize_job = None
        if self.index is None or not self.segs:
            return
        self._draw_full()
        self._draw_zoom()

    def toggle_chart_zoom(self) -> None:
        """圖表放大：收起右側表格與驗證訊息，兩張圖撐滿整個寬度。

        再按一次還原。收起來而不是另開視窗，是因為使用者要的常常是「一邊看
        全歷史、一邊修放大圖的邊界」，另開視窗反而看不到表格。
        """
        self.chart_zoom = not self.chart_zoom
        if self.chart_zoom:
            self.right_panel.grid_remove()
            self.val_frame.grid_remove()
            self.btn_chart_zoom.configure(text="還原版面")
            self.flash("圖表放大：表格與驗證訊息已收起，再按一次還原")
        else:
            self.right_panel.grid()
            self.val_frame.grid()
            self.btn_chart_zoom.configure(text="圖表放大")
            self.flash("已還原版面：表格與驗證訊息回來了")
        self._schedule_redraw(delay=20)  # 版面剛變，等幾毫秒讓 grid 算完再畫

    def toggle_fullscreen(self) -> None:
        """F11：全螢幕切換，再按一次還原。"""
        self.fullscreen = not self.fullscreen
        try:
            self.root.attributes("-fullscreen", self.fullscreen)
        except tk.TclError:  # 某些視窗管理員不支援：維持原狀，不要卡在 True
            self.fullscreen = False
            return
        self._schedule_redraw()
        self.flash("全螢幕：F11 再按一次還原")

    def show_help(self) -> tk.Toplevel | None:
        """F1：操作說明視窗。不 modal，可以一邊看一邊標注。"""
        if self._help_win is not None:
            try:
                if self._help_win.winfo_exists():
                    self._help_win.deiconify()
                    self._help_win.lift()
                    self._help_win.focus_set()
                    return self._help_win
            except tk.TclError:
                pass
            self._help_win = None

        win = tk.Toplevel(self.root)
        win.title("操作說明")
        win.geometry(HELP_SIZE)
        win.transient(self.root)  # 跟著主視窗縮放/最小化，但沒有 grab → 不 modal
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)

        head = tk.Frame(win, background="#1f2733")
        head.grid(row=0, column=0, sticky="ew")
        tk.Label(
            head, text="趨勢分段標注工具 · 操作說明", background="#1f2733",
            foreground="#f2f4f7", font=("Microsoft JhengHei UI", 13, "bold"),
            anchor="w", padx=16, pady=10,
        ).pack(fill="x")
        tk.Label(
            head, text="視窗不會鎖住主畫面：邊看邊按鍵標注，Esc 或關閉鈕結束。",
            background="#1f2733", foreground="#9fb3c8",
            font=("Microsoft JhengHei UI", 9), anchor="w", padx=16, pady=0,
        ).pack(fill="x", pady=(0, 8))

        body = ttk.Frame(win, padding=(12, 10, 12, 10))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        txt = tk.Text(
            body, wrap="word", relief="flat", background="#fcfbf7",
            font=("Microsoft JhengHei UI", 10), padx=14, pady=10,
            spacing1=1, spacing3=6, cursor="arrow",
        )
        sb = ttk.Scrollbar(body, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        txt.tag_configure("cat", foreground="#0b6e99", font=("Microsoft JhengHei UI", 10, "bold"))
        txt.tag_configure("act", foreground="#1f2733")
        txt.tag_configure("dim", foreground="#777")

        current = None
        for cat, desc in L.HELP_LINES:
            if cat != current:
                current = cat
                lead = "" if txt.index("end-1c") == "1.0" else "\n"
                txt.insert("end", f"{lead}{cat}\n", "cat")
            txt.insert("end", f"    {desc}\n", "act")
        txt.insert("end", "\n底部那一行只放最常用的鍵；完整清單就是這一頁。\n", "dim")
        txt.configure(state="disabled")  # 唯讀，但滾輪／PgUp／PgDn 仍可捲動

        win.bind("<Escape>", lambda _e: self._close_help(win))
        win.protocol("WM_DELETE_WINDOW", lambda: self._close_help(win))
        self._help_win = win
        return win

    def _close_help(self, win: tk.Toplevel) -> None:
        if self._help_win is win:
            self._help_win = None
        try:
            win.destroy()
        except tk.TclError:
            pass

    def _zoom_tooltip(self) -> str:
        """「圖表放大／還原版面」是同一顆鈕，說明也要跟著目前狀態換。"""
        if self.chart_zoom:
            return "還原版面：把右邊的段落表格與驗證訊息叫回來。\n再按一次這顆鈕即可（不是 F11，F11 是全螢幕）。"
        return L.tooltip_for("zoom")

    def _sync_progress_disp(self, *_args) -> None:
        """把完整的進度字串裁成工具列放得下的一行（資料本體不動）。"""
        if hasattr(self, "var_progress_disp"):
            self.var_progress_disp.set(
                L.fit_label(self.var_progress.get(), L.STATUS_PROGRESS_LIMIT)
            )

    def _sync_file_disp(self, *_args) -> None:
        """檔名路徑保留尾端（檔名才是重點），前面裁掉。"""
        if hasattr(self, "var_file_disp"):
            self.var_file_disp.set(
                L.fit_label(self.var_file.get(), L.STATUS_FILE_LIMIT, keep_tail=True)
            )

    def toolbar_problems(self) -> list[str]:
        """量測工具列每一列：按鈕有沒有被裁切、有沒有互相重疊、有沒有超出邊界。

        為什麼用「量」而不是「算」：Tk 的 width= 單位是字元數，實際像素受字型、
        主題、DPI 影響。這裡直接讀每個 widget 配置到的寬度與位置，所以換主題
        或高 DPI 也抓得到。--selftest 會把它印出來（正常應該是空的）。

        重要：只有「列內比對」不夠。如果一列的需求寬度本身就超過視窗，Tk 會把
        整列撐到視窗外面，列內每個元件看起來都乖乖排好，但右邊的表格已經被推出
        畫面。所以這裡也拿每一列的寬度去比視窗扣掉內距之後的可用寬度。
        """
        problems: list[str] = []
        win_w = self.root.winfo_width()
        avail = win_w - 16 if win_w > 200 else 0  # 工具列左右各 8px 內距
        for idx, row in enumerate(self._bar_rows, start=1):
            row_w = row.winfo_width() or row.winfo_reqwidth()
            if avail and row_w > avail:
                problems.append(
                    f"第 {idx} 列需要 {row_w}px，超過可用寬度 {avail}px（視窗 {win_w}px）"
                )
            boxes: list[tuple[int, int, object]] = []
            for child in row.winfo_children():
                try:
                    if not child.winfo_ismapped():
                        continue
                    x = child.winfo_x()
                    w = child.winfo_width()
                    need = child.winfo_reqwidth()
                except tk.TclError:
                    continue
                # 分隔線的 reqwidth 只有 1~2 px，比它寬沒有意義
                if need > 4 and w < need:
                    problems.append(
                        f"第 {idx} 列 {self._widget_text(child)} 被裁切（{w} < {need} px）"
                    )
                boxes.append((x, x + w, child))
            boxes.sort(key=lambda b: b[0])
            for (a0, a1, aw), (b0, _b1, bw) in zip(boxes, boxes[1:]):
                if b0 < a1:
                    problems.append(
                        f"第 {idx} 列 {self._widget_text(aw)} 與 {self._widget_text(bw)}"
                        f" 重疊 {a1 - b0} px"
                    )
            limit = min(row_w, avail) if avail else row_w
            if boxes and boxes[-1][1] > limit + 1:
                problems.append(
                    f"第 {idx} 列右界超出（{boxes[-1][1]} > {limit} px）"
                )
        return problems

    @staticmethod
    def _widget_text(widget) -> str:
        """取 widget 的文字／類別名，讓 toolbar_problems 的訊息看得懂。"""
        try:
            return str(widget.cget("text") or widget.winfo_class())
        except tk.TclError:
            return widget.winfo_class()

    # ------------------------------------------------------------------ #
    # 載入（窗口層級）
    # ------------------------------------------------------------------ #
    def _window_of(self, fund: str) -> WindowEntry | None:
        """這檔基金現在該載入哪個窗口。

        有明確給 `--start/--end` 時拿它去新命名裡找對應的原始檔；沒給就挑該檔
        「第一個還沒審核的窗口」，全部審完才退回最新窗口——整批標注時最常做的
        動作是「標完一個窗口換下一個」。
        """
        if self.window_start is not None or self.window_end is not None:
            return find_raw_window(fund, self.window_start, self.window_end, self.cfg)
        mine = [e for e in self.entries if e.fund == fund]
        if not mine:
            return None
        for e in mine:
            if review_state_of(e.label_file(self.cfg)) != REVIEWED:
                return e
        return mine[-1]

    def load_fund(
        self, fund: str, *, force: bool = False, source: str = SOURCE_BLANK
    ) -> bool:
        """載入一檔基金目前該標的窗口（實際載入見 `load_entry`）。"""
        if not fund:
            return False
        entry = self._window_of(fund)
        if entry is None:
            msg = f"找不到基金 {fund} 的原始淨值檔（窗口 {fmt_window(self.window_start, self.window_end)}）"
            print(f"[labeler] {msg}", file=sys.stderr)
            messagebox.showerror("載入失敗", msg)
            return False
        return self.load_entry(entry, source=source)

    # 載入窗口會動到的所有狀態。load_entry 是「全有或全無」：任何一步失敗
    # （檔案不見、CSV 壞掉、段解析不出來）就把這組值原樣還原，絕不留半切換。
    _VIEW_STATE = (
        "entry",
        "raw_path",
        "fund",
        "nav",
        "index",
        "logy",
        "window_name",
        "has_labelled_file",
        "has_candidate_file",
        "has_progress_file",
        "_extra",
        "view",
        "segs",
        "sel",
        "cursor",
        "history",
        "mod_count",
        "dirty",
        "memory_from_file",
        "_notes",
        "source_kind",
        "label_mode",
        "status_target",
        "decided",
    )

    def _snapshot_view(self) -> dict:
        snap: dict = {}
        for name in self._VIEW_STATE:
            try:
                snap[name] = getattr(self, name)
            except AttributeError:
                snap[name] = _MISSING
        return snap

    def _restore_view(self, snap: dict) -> None:
        for name, val in snap.items():
            if val is _MISSING:
                try:
                    delattr(self, name)
                except AttributeError:
                    pass
            else:
                setattr(self, name, val)

    def load_entry(self, entry: WindowEntry, *, source: str = SOURCE_AUTO) -> bool:
        """載入一個窗口（一個原始淨值檔）。

        `source` 決定畫面內容：
        * `auto`（預設）：依 labelled → in_progress → candidates → 空白 自動挑。
        * `blank`：不讀任何檔案，只有一條走勢線的空白畫布。
        * `labelled`：讀該窗口的完成標注 `<code>_<s>_<e>.csv`。
        * `progress`：讀 Ctrl+S 存下來的進行中進度（同格式，另外一個目錄）。
        * `candidates`：讀同名預標候選（機器預標）。

        窗口是原子的：檔案涵蓋哪些交易日就標哪些。`--start/--end` 只用來「選
        窗口」（交給 `find_raw`），不在窗口內部再裁一刀——一裁下去檔名（＝窗口）
        和檔案內容就不一致，`--list` 也會對不起來。

        也是**全有或全無**的：檔案不存在／CSV 壞掉／段解析失敗時，畫面上的
        段、選取、來源、驗證全部留在原本那個窗口，不會出現「基金換了、段還是
        上一個窗口」的半切換狀態（那種狀態下按 Ctrl+E 會把 A 窗口的段寫成
        B 窗口的 labelled）。
        """
        snap = self._snapshot_view()
        try:
            ok = self._load_entry_apply(entry, source=source)
        except Exception as exc:  # noqa: BLE001 - 壞檔要顯示，不能讓半切換狀態留著
            self._restore_view(snap)
            print(f"[labeler] 載入 {entry.name} 失敗：{exc}", file=sys.stderr)
            try:
                messagebox.showerror("載入失敗", f"{entry.name}\n{exc}")
            except tk.TclError:
                pass
            self.flash(f"載入 {entry.name} 失敗，維持原窗口（{exc}）")
            return False
        if not ok:
            self._restore_view(snap)
            return False
        return True

    def _load_entry_apply(self, entry: WindowEntry, *, source: str = SOURCE_AUTO) -> bool:
        fund = entry.fund
        try:
            nav_full = read_raw_file(entry.path)
        except Exception as exc:  # noqa: BLE001 - 顯示給使用者看，不吞掉
            print(f"[labeler] 載入 {entry.name} 失敗：{exc}", file=sys.stderr)
            messagebox.showerror("載入失敗", f"{entry.name}\n{exc}")
            return False
        index = pd.DatetimeIndex(nav_full.index)
        index = index[(index >= entry.start) & (index <= entry.end)]
        if len(index) < 2:
            msg = f"窗口 {entry.window} 內只有 {len(index)} 個交易日，無法分段"
            print(f"[labeler] {entry.name}：{msg}", file=sys.stderr)
            messagebox.showerror("載入失敗", f"{entry.name}\n{msg}")
            return False
        nav = nav_full.loc[index]

        self.entry = entry
        self.raw_path = entry.path
        self.fund = fund
        self.nav = nav
        self.index = index
        # dataio 現在會直接給 log_nav 欄；沒有就自己算（欄位增減不影響這裡）。
        if "log_nav" in nav.columns:
            self.logy = nav["log_nav"].to_numpy(dtype=float)
        else:
            self.logy = np.log(nav["nav"].to_numpy(dtype=float))

        notes: list[str] = []
        self._extra = None
        self.view = None
        # 標注檔與候選檔都跟著「窗口」命名：同一檔基金的另一個窗口不會互相蓋掉。
        lp = entry.label_file(self.cfg)
        cp = entry.candidate_file(self.cfg)
        pp = entry.progress_file(self.cfg)
        self.window_name = lp.name
        self.has_labelled_file = lp.exists()
        self.has_candidate_file = cp.exists()
        self.has_progress_file = pp.exists()
        if source not in SOURCE_TEXT:
            raise ValueError(f"source={source!r} 不是有效來源")
        if source == SOURCE_AUTO:
            # 開檔時自動挑種子：labelled → in_progress → candidates → 空白
            source = auto_source(entry, self.cfg)

        # 預設（blank）不讀任何檔案：使用者要的是一條走勢線的空白畫布。
        # labelled / progress / candidates 只有明確按下按鈕、按 L 或自動命中才載入。
        df = None
        if source == SOURCE_LABELLED:
            if not self.has_labelled_file:
                self.flash(f"沒有既有標注：{self._rel(lp)}")
                print(f"[labeler] {fund} 沒有既有標注：{lp}", file=sys.stderr)
                return False
            df = load_labels(lp)
            notes.append(f"來源 labelled：{self._rel(lp)}")
        elif source == SOURCE_PROGRESS:
            if not self.has_progress_file:
                self.flash(f"沒有進行中的進度：{self._rel(pp)}")
                print(f"[labeler] {fund} 沒有進行中的進度：{pp}", file=sys.stderr)
                return False
            # 進度檔與標注檔同格式（7 欄），所以讀法完全一樣。
            df = load_labels(pp)
            notes.append(f"載入進行中的進度：{self._rel(pp)}")
        elif source == SOURCE_CANDIDATES:
            if not self.has_candidate_file:
                self.flash(f"沒有預標候選：{self._rel(cp)}")
                print(f"[labeler] {fund} 沒有預標候選：{cp}", file=sys.stderr)
                return False
            # 候選是 8 欄（多 confidence/method）；load_labels 只留 COLUMNS 的 7 欄，
            # 所以 8→7 在這裡自動完成，缺 source 的檔也會被補成空字串 → model。
            df = load_labels(cp)
            notes.append(f"來源 candidates：{self._rel(cp)}（source=model）")
        kind = source

        outside = clipped = 0
        if df is not None and len(df):
            # 窗口外的段：完全在外面的不顯示，跨越邊界的裁到窗口端點。兩者都
            # 要講，否則使用者會以為檔案裡那些段「不見了」。
            outside, clipped = outside_counts(df, self.index)
            self._extra = self._clip_extra(df[df["scale"].astype(str) != L.MAIN])
            segs = L.clip_to_index(
                L.from_frame(df, scale=L.MAIN, default_source=L.MODEL), self.index
            )
            bad_before = L.check_tiling(segs, self.index) if segs else ["沒有 main 段"]
        else:
            segs, bad_before = [], []

        segs = L.normalize(segs, self.index)
        had_main = bool(segs)
        who = SOURCE_TEXT.get(kind, "既有標注")
        if not segs:
            # 空白開始（或檔案裡的段全落在窗口外）：一個整段、source=blank。
            # 段本身是必要的（沒有段就沒東西可切），但 source=blank 讓繪圖層
            # 知道「這不是使用者標的顏色」，所以畫面上只有一條線。
            if kind == SOURCE_BLANK:
                notes.append("空白開始：只有走勢線；拖曳框選或雙擊即可開始標注")
            else:
                if outside:
                    notes.append(f"{who}的 {outside} 段全落在本窗口之外（資料窗口不同），改為空白開始")
                else:
                    notes.append("檔案裡沒有可用的 main 段，改為空白開始")
                kind = SOURCE_BLANK
            segs = L.seed_blank(self.index)
            bad_before = []
        if bad_before:
            notes.append(f"載入時自動接合 {len(bad_before)} 處（空隙/重疊/非交易日）")
        if outside and had_main:
            notes.append(f"{who}有 {outside} 段落在窗口外，本次不顯示")
        if clipped and had_main:
            notes.append(f"{who}有 {clipped} 段跨越窗口邊界，已裁到窗口端點")

        self.segs = segs
        self.sel = 0
        self.cursor = segs[0].start if segs else None
        self.history = L.UndoStack(50)
        self.mod_count = 0
        self.dirty = False
        self.memory_from_file = kind != SOURCE_BLANK
        # 檔案裡本來就有人工痕跡（labelled/progress 的人工段）＝這一窗已經有
        # 人的判斷，重開後直接完成是合理的；只有 model/blank 才要重新確認。
        self.decided = L.human_touched(segs) or kind == SOURCE_LABELLED
        self._notes = notes
        self.source_kind = kind
        self.label_mode = "range"
        self.set_label_mode("range")

        # 換窗口要講清楚的兩件事（都不彈窗）：有沒有沒載入的草稿、這個窗口是不是
        # 還沒逐段確認。狀態快取以「標注檔路徑」為 key，同檔不同窗口才不會互相
        # 蓋掉（以前的 key 是基金代碼）。
        self._state_cache.pop(str(lp), None)
        has_model = any(s.source == L.MODEL for s in segs) or (
            self._extra is not None
            and len(self._extra)
            and bool((self._extra["source"].astype(str).str.strip() == L.MODEL).any())
        )
        draft = draft_path(fund, entry.start, entry.end, self.cfg)
        if draft.exists():
            notes.append(f"有未載入的草稿：{self._rel(draft)}（Ctrl+D 載入）")
        elif kind == SOURCE_CANDIDATES:
            notes.append("已由候選載入（尚未逐段確認）")
        elif has_model:
            notes.append("仍有未確認的候選段（source=model，尚未逐段確認）")
        if kind != SOURCE_PROGRESS and self.has_progress_file:
            notes.append(f"已有進行中的進度：{self._rel(pp)}（開檔會自動載入）")
        if kind == SOURCE_BLANK and self.has_labelled_file:
            # 空白開始時特別提醒：檔案還在，只是沒載入，按 L 就能回來。
            notes.append(f"已有既有標注：{self._rel(lp)}（按 L 載入）")
        if kind == SOURCE_BLANK and self.has_candidate_file:
            notes.append(f"已有預標候選：{self._rel(cp)}（可按「載入預標候選」）")

        if self.fund in self.funds:
            self.cbo_fund.set(self.fund)
        self.status_target = None  # 剛載入：狀態列回到「這個窗口的標注檔」
        self._refresh_all()
        self._set_status_saved("載入")
        # 標題列直接寫出「現在標的是哪個窗口」：同檔不同窗口來回切時，這是唯一
        # 一眼看得出來的線索（狀態列另有完整路徑）。
        try:
            self.root.title(f"趨勢分段標注工具 ｜ {self.window_name}")
        except tk.TclError:
            pass
        # 選窗口用的 --start/--end 到此為止：之後從下拉選單／n／b 再進來時要挑
        # 「這檔還沒審的窗口」，而不是永遠回到同一個。
        self.window_start = None
        self.window_end = None
        # 草稿提示最優先，因為 autosave 一編輯就會蓋掉草稿內容
        if draft.exists():
            self.flash("有未載入的草稿（Ctrl+D 載入）")
        elif kind == SOURCE_PROGRESS:
            self.flash("載入進行中的進度（Ctrl+E 完成、Ctrl+S 再存一次）")
        elif kind == SOURCE_CANDIDATES:
            self.flash("已由候選載入（尚未逐段確認）")
        elif has_model:
            self.flash("尚有未確認的候選段：按 a 全部接受，或逐段 p")
        elif kind == SOURCE_BLANK and self.has_labelled_file:
            self.flash("空白開始；這檔已有既有標注（按 L 載入）")
        if outside:
            # 這條刻意蓋掉上面的提示：畫面段數和檔案內容不一致時先講清楚
            # 「有段沒顯示」，否則使用者會以為檔案被砍了。
            self.flash(f"既有標注有 {outside} 段落在窗口外，本次不顯示")
        # 載入只「看」，不寫檔：空白畫布沒動過就什麼都不該落地（舊版會把均分
        # 種子直接存成 labelled 檔，等於替使用者蓋章，已經移除）。
        self._autosave_now()
        self._grab_focus()
        return True

    def _rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(path)

    def _grab_focus(self) -> None:
        """把焦點移出下拉選單，讓按鍵一定進到標注流程。"""
        try:
            self.tree.focus_set()
        except tk.TclError:
            pass

    def _on_load_click(self) -> None:
        fund = self.cbo_fund.get().strip()
        if not fund:
            self.flash("先選一檔基金")
            return
        if not self._save_before_switch():
            return
        self.load_fund(fund, force=True)

    def _on_combo_select(self, _event=None) -> None:
        fund = self.cbo_fund.get().strip()
        if fund and fund != self.fund:
            if not self._save_before_switch():
                # 取消切換：把下拉選單還原成目前基金
                self.cbo_fund.set(self.fund or "")
                return
            self.load_fund(fund, force=True)

    # ---- 來源三鍵 ------------------------------------------------------ #
    def _on_blank_click(self) -> None:
        if not self.fund:
            self.flash("先選一檔基金")
            return
        if self.segs and any(s.source != L.BLANK for s in self.segs):
            ok = messagebox.askyesno(
                "空白開始",
                "重新開始會丟棄目前畫面上未存的標注（已存的檔案不受影響），確定嗎？",
            )
            if not ok:
                return
        self.load_fund(self.fund, force=True, source=SOURCE_BLANK)

    def _on_load_labelled(self) -> None:
        self._load_source(SOURCE_LABELLED)

    def _on_load_candidates(self) -> None:
        self._load_source(SOURCE_CANDIDATES)

    def _load_source(self, source: str) -> None:
        if not self.entry:
            self.flash("先選一個窗口")
            return
        path = (
            self.entry.label_file(self.cfg)
            if source == SOURCE_LABELLED
            else self.entry.candidate_file(self.cfg)
        )
        if not path.exists():
            # 候選檔本來就可能還沒產；找不到就照「空白開始」走（不擋人）。
            self.flash(f"沒有{SOURCE_TEXT[source]}：{self._rel(path)}")
            return
        if not self._save_before_switch():
            return
        if source == SOURCE_LABELLED:
            self.flash(f"載入既有標注：{self._rel(path)}")
        else:
            self.flash(f"載入預標候選：{self._rel(path)}")
        self.load_entry(self.entry, source=source)

    def _on_label_combo(self, _event=None) -> None:
        label = LABEL_BY_TEXT.get(self.var_label.get(), "range")
        self.label_mode = label
        self.flash(f"目前標籤：{LABEL_TEXT[label]}（拖曳框選會套用這個標籤）")

    def _save_before_switch(self) -> bool:
        if not self.dirty or not self.fund:
            return True
        where = self.window_name or self.fund
        ans = messagebox.askyesnocancel(
            "尚未存檔", f"{where} 有未存檔的變更，要先存檔嗎？"
        )
        if ans is None:
            return False
        if ans:
            return self.save()
        return True

    # ------------------------------------------------------------------ #
    # 刷新
    # ------------------------------------------------------------------ #
    def _frame(self) -> pd.DataFrame:
        df = L.to_frame(self.segs, self.fund or "")
        if self._extra is not None and len(self._extra):
            extra = self._extra.reindex(columns=COLUMNS).copy()
            df = pd.concat([df, extra], ignore_index=True)
        return df

    def _clip_extra(self, extra: pd.DataFrame) -> pd.DataFrame | None:
        """把非 main 的列裁到目前窗口；整段在窗口外的直接丟掉。

        存檔語意是「目前窗口的完整版本」：`self.segs` 本來就只含窗口內的 main
        段，所以 sub 段也必須只留窗口內的部分。否則 Ctrl+S 會把別的時段的列
        原樣寫回去，看起來像那些時段也被標過，但畫面上根本看不到它們。
        """
        if extra is None or len(extra) == 0 or self.index is None or len(self.index) == 0:
            return None
        lo, hi = self.index[0], self.index[-1]
        starts = pd.to_datetime(extra["start_date"], errors="coerce")
        ends = pd.to_datetime(extra["end_date"], errors="coerce")
        keep = ((ends >= lo) & (starts <= hi)).fillna(False).to_numpy(dtype=bool)
        if not keep.any():
            return None
        out = extra.loc[keep].copy()
        out["start_date"] = pd.to_datetime(out["start_date"]).clip(lower=lo)
        out["end_date"] = pd.to_datetime(out["end_date"]).clip(upper=hi)
        return out.reset_index(drop=True)

    def _refresh_all(self) -> None:
        self._draw_full()
        self._draw_zoom()
        self._refresh_tree()
        self.refresh_validation()
        self._refresh_progress()

    def _state_of_entry(self, entry: WindowEntry) -> str:
        """一個窗口的標注狀態（記憶體優先，其餘讀檔並快取）。

        為什麼分開：使用者按了 `a` 之後記憶體裡已經沒有 model 行，但檔案還是舊的
        （尚未 Ctrl+S）。進度要看「使用者現在看到的狀態」，所以目前這個窗口走記憶體；
        但「看記憶體」不等於「已審核」——還要檔案真的存在、沒有 model 行、也沒有未存的改動。
        快取 key 用標注檔路徑——同檔不同窗口是不同檔案，用代碼當 key 會互相蓋掉。
        """
        if self.entry is not None and entry.fund == self.entry.fund and (
            entry.start == self.entry.start and entry.end == self.entry.end
        ) and self.segs:
            if any(s.source == L.MODEL for s in self.segs):
                return SEEDED
            if self._extra is not None and len(self._extra):
                src = self._extra["source"].astype(str).str.strip()
                if bool((src == L.MODEL).any()):
                    return SEEDED
            if self.dirty or not self.memory_from_file:
                # 有沒存的改動、或「空白開始」（畫面上不是檔案裡那一份）→ 還不算已審核；
                # 存檔成功（dirty=False 且 memory_from_file=True）才會轉成 REVIEWED。
                return SEEDED
            if not entry.label_file(self.cfg).exists():
                return NO_LABEL
            return REVIEWED
        key = str(entry.label_file(self.cfg))
        state = self._state_cache.get(key)
        if state is None:
            state = review_state_of(entry.label_file(self.cfg))
            self._state_cache[key] = state
        return state

    def _refresh_progress(self) -> None:
        total = len(self.segs)
        pos = (self.sel + 1) if total else 0
        states = [self._state_of_entry(e) for e in self.entries]
        reviewed = sum(1 for s in states if s == REVIEWED)
        seeded = sum(1 for s in states if s == SEEDED)
        where = self.window_name or "（未載入）"
        self.var_progress.set(
            f"{where}｜第 {pos} / {total} 段，已審核 {reviewed} / 共 {len(self.entries)} 窗口"
            f"（另 {seeded} 個已開啟），本窗口已修改 {self.mod_count} 次"
        )
        self.var_sources.set(
            "  ".join(f"{k}={v}" for k, v in sorted(L.summary_by_source(self.segs).items()))
        )

    def _refresh_tree(self) -> None:
        self._syncing = True
        try:
            self.tree.delete(*self.tree.get_children())
            if self.index is None:
                return
            for i, seg in enumerate(self.segs):
                self.tree.insert(
                    "",
                    "end",
                    iid=str(i),
                    values=(
                        i + 1,
                        seg.start.strftime("%Y-%m-%d"),
                        seg.end.strftime("%Y-%m-%d"),
                        L.seg_days(self.index, seg),
                        seg.label,
                        seg.source,
                    ),
                    tags=(seg.label,),
                )
            if self.segs:
                iid = str(min(self.sel, len(self.segs) - 1))
                self.tree.selection_set(iid)
                self.tree.see(iid)
        finally:
            self._syncing = False

    def refresh_validation(self) -> None:
        txt = self.txt_val
        txt.configure(state="normal")
        txt.delete("1.0", "end")
        self.issues = []
        if self.index is None or not self.segs:
            txt.insert("end", "尚未載入基金\n", "head")
            txt.configure(state="disabled")
            return

        # 空白畫布（只有一段、而且沒被標過）不需要驗證：整段 range 的
        # 「range_wide / segment_long」是對「已標注資料」的評論，在這裡只是
        # 噪音，反而讓使用者以為一打開就有問題。
        if all(seg.source == L.BLANK for seg in self.segs):
            self.min_len_eff = L.effective_min_len(
                len(self.index), int(cfg_get(self.cfg, "scale", "main", "min_len", default=10))
            )
            txt.insert("end", "空白畫布：目前只有一條走勢線", "head")
            txt.insert("end", f"   本窗口最短段 {self.min_len_eff} 日", "note")
            txt.insert("end", "\n")
            # 空白畫布時沒有 error/warn 可看，乾脆把「兩張圖各要幹嘛」寫清楚，
            # 新使用者一打開就知道上圖看全局、下圖修邊界。
            txt.insert(
                "end",
                "上圖＝全歷史走勢（縮放/平移用）；下圖＝選中段放大（前後各 30 交易日，修邊界用）。\n",
                "ok",
            )
            txt.insert(
                "end",
                "切分：雙擊圖面或按 s｜移動邊界：拖曳虛線或 [ ] Shift+[ ]｜"
                "框選建段：Shift+拖曳｜右鍵：改標籤/合併/刪除。\n",
                "ok",
            )
            txt.insert("end", "先按 s 切一段、雙擊圖面、或拖曳框選一個區間，這裡就會出現驗證訊息。\n", "note")
            txt.configure(state="disabled")
            return

        # 短窗口自適應：164 個交易日切成 10 段（每段 13–17 日）是合理的，
        # 用 config 的 10 日硬下限對更短的窗口還是太嚴。這裡改用本窗口的下限，
        # 並把 too_short 降級成 warn（只在標注器裡、且只在下限真的被放寬時；config 不動）。
        # 10–19 日的 up/down 只會拿到 short_advice 這個 warn，本來就不擋存檔。
        self.issues, self.min_len_eff = L.validate_window(
            self._frame(), self.index, self.cfg, nav=self.nav["nav"]
        )
        errs = [i for i in self.issues if i.is_error]
        warns = [i for i in self.issues if not i.is_error]
        txt.insert("end", f"驗證 {len(errs)} error / {len(warns)} warn", "head")
        txt.insert("end", f"   本窗口最短段 {self.min_len_eff} 日", "note")
        if self._notes:
            # 分隔字用 ASCII：「·」在某些中文字型下會變成方塊。
            txt.insert("end", "   | " + "   | ".join(self._notes), "note")
        txt.insert("end", "\n")
        for issue in errs + warns:
            txt.insert("end", str(issue) + "\n", "error" if issue.is_error else "warn")
        if not self.issues:
            txt.insert("end", "沒有問題，可以存檔（Ctrl+S）\n", "ok")
        elif not errs:
            txt.insert("end", "沒有 error，可以存檔（Ctrl+S）\n", "ok")
        txt.see("1.0")
        txt.configure(state="disabled")

    def _set_status_saved(self, how: str = "存檔", target: Path | None = None) -> None:
        """更新第三列狀態（存檔／進度／載入共用）。

        `target` 是「剛剛寫下去的那個檔」：存進度時狀態列要是指到
        `data/in_progress/...`，不然使用者會以為資料已經進 labelled 了。
        """
        if target is not None:
            self.status_target = Path(target)
        if how in ("存檔", "進度"):
            self.last_save_ts = _now()
        tail = f"草稿 {self.last_draft_ts}" if self.last_draft_ts else ""
        shown = self.status_target
        if shown is None and self.entry is not None:
            shown = self.entry.label_file(self.cfg)
        if self.entry is not None and shown is not None:
            # 狀態列顯示的是「這個窗口的標注檔」完整路徑，不是基金代碼：
            # 同檔不同窗口來回切時，光看代碼分不出自己在標哪一段。
            self.var_file.set(f"{self.window_name}  →  {self._rel(shown)}")
        else:
            self.var_file.set("(未載入)")
        # 來源一定要寫出來：同一張圖可能是空白、既有標注、進行中進度或預標候選。
        src = SOURCE_TEXT.get(self.source_kind, "-")
        note = f"本窗口最短段 {self.min_len_eff} 日"
        if self.source_kind == SOURCE_BLANK and self.has_labelled_file:
            note += "（已有既有標注，按 L 載入）"
        # 太長的來源說明會把第三列撐寬，於是整排右邊的東西被推出視窗。
        self.lbl_source.configure(
            text=L.fit_label(f"來源：{src}   |   {note}", L.STATUS_SOURCE_LIMIT)
        )
        errs = sum(1 for i in self.issues if i.is_error)
        warns = len(self.issues) - errs
        # 驗證數字直接寫進狀態列：存檔後不用低頭看底部面板就知道這檔乾不乾淨。
        mark = f"驗證 {errs} error / {warns} warn" if self.issues else "驗證通過"
        saved_ts = self.last_save_ts or _now()
        # 只有「存進度」才把路徑擺進這一格：labelled 的路徑已經在最左邊，
        # 重複寫一次只會把驗證數字擠掉。
        where = f" → {self._rel(shown)}" if how == "進度" and shown is not None else ""
        label = "已存進度" if how == "進度" else how
        if self.dirty:
            self.lbl_save.configure(text=f"● 未存檔  {mark}  {tail}", foreground="#b00020")
        elif errs:
            # 允許存半成品，但狀態列保持紅字，避免誤以為這檔已經乾淨。
            self.lbl_save.configure(
                text=f"⚠ {label} {saved_ts}{where}，仍有 {errs} error  {tail}",
                foreground="#b00020",
            )
        else:
            self.lbl_save.configure(
                text=f"✓ {label} {saved_ts}{where}  {mark}  {tail}",
                foreground="#1b5e20",
            )

    def flash(self, msg: str) -> None:
        """在提示列短暫顯示訊息；不彈視窗，避免打斷連續標注。

        提示列現在只有一行，所以 flash 也只寫一行——視窗底部不會再因為訊息
        長短而縮高，畫布也就不會跟著跳。2.6 秒後還原成短句。
        """
        if not msg:
            return
        self.var_hint.set(f"⚠ {msg}")
        self.root.after(2600, lambda: self.var_hint.set(self._hint_default))

    # ------------------------------------------------------------------ #
    # 畫圖
    # ------------------------------------------------------------------ #
    def _draw_full(self) -> None:
        ax = self.ax_full
        ax.clear()
        self._band = None
        self._hover_text = None
        self._hover_txt = ""
        if self.index is None or self.nav is None or not self.segs:
            ax.set_title("尚未載入基金", fontsize=9, loc="left")
            self.canvas_full.draw_idle()
            return

        # 「空白開始」時整段都是 source=blank：不畫色塊、不畫分界虛線，
        # 畫面上只留一條走勢線（使用者要的空白畫布）。
        visible = [i for i, s in enumerate(self.segs) if s.source != L.BLANK]
        for i in visible:
            seg = self.segs[i]
            ax.axvspan(seg.start, seg.end, color=LABEL_COLORS[seg.label], alpha=0.22, lw=0, zorder=1)
        for i in visible:
            seg = self.segs[i]
            if seg.start == self.index[0]:
                continue  # 窗口第一天不是「分界」，不需要畫線
            ax.axvline(seg.start, color="#606060", ls=(0, (3, 2)), lw=0.7, alpha=0.65, zorder=2)
        ax.plot(self.index, self.logy, color=LINE_COLOR, lw=1.05, zorder=3)

        if visible:
            sel = self.segs[self.sel]
            if sel.source != L.BLANK:
                ax.axvspan(sel.start, sel.end, color=LABEL_COLORS[sel.label], alpha=0.30, lw=0, zorder=1)
                ax.axvline(sel.start, color=LINE_COLOR, lw=1.3, zorder=4)
                ax.axvline(sel.end, color=LINE_COLOR, lw=0.9, zorder=4)

        # 游標：有標注時是一條時間參考線；空白畫布上只畫一個小圈，
        # 因為一條直線看起來就「像」已經切好一段了。
        if self.cursor is not None:
            if visible:
                ax.axvline(
                    self.cursor, color=CURSOR_COLOR, lw=0.9, ls=(0, (4, 3)),
                    alpha=0.85, zorder=4,
                )
            else:
                cpos = L.day_pos(self.index, self.cursor)
                if cpos >= 0:
                    ax.scatter(
                        [self.cursor], [self.logy[cpos]], s=28, facecolors="none",
                        edgecolors=CURSOR_COLOR, linewidths=1.2, zorder=5,
                    )

        # 時間軸視窗：滾輪縮放只動這裡，資料本身不動。右界一律夾回
        # index[-1]：matplotlib 預設會為了 5% 邊距把 xlim 撐到最後一天之後，
        # 看起來就像「滑鼠移到右邊，圖往左縮」。
        right_edge = self.index[-1]
        if self.view is None:
            ax.set_xlim(self.index[0], right_edge)
        else:
            ax.set_xlim(self.view[0], min(self.view[1], right_edge))
        ax.set_ylabel("log(NAV)", fontsize=8)
        ax.grid(True, color=GRID_COLOR, lw=0.6, zorder=0)
        ax.tick_params(labelsize=8)
        loc = mdates.AutoDateLocator(minticks=4, maxticks=9)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        win = fmt_window(self.index[0], self.index[-1])
        ax.set_title(
            f"{self.fund}   {win}（{len(self.index)} 交易日）   "
            f"{len(self.segs)} segments（selected #{self.sel + 1}）"
            "｜全歷史：縮放/平移、看整體位置",
            fontsize=9,
            loc="left",
            color="#222",
        )
        if visible:
            handles = [Patch(color=LABEL_COLORS[k], alpha=0.45, label=k) for k in ("up", "down", "range")]
            ax.legend(
                handles=handles, loc="upper left", fontsize=7, ncol=3,
                framealpha=0.85, borderpad=0.3, handlelength=1.1,
            )
        self._lock_limits(ax)
        self.canvas_full.draw_idle()

    def _zoom_window(self) -> tuple[int, int]:
        assert self.index is not None
        sel = self.segs[self.sel]
        lo = max(0, L.day_pos(self.index, sel.start) - self.zoom_pad)
        hi = min(len(self.index) - 1, L.day_pos(self.index, sel.end) + self.zoom_pad)
        # 游標若被 ←/→ 推到視窗外，把視窗撐到看得到它；游標在視窗內時
        # 視窗不隨游標移動，避免滑鼠移動造成畫面抖動。
        if self.cursor is not None:
            cpos = L.day_pos(self.index, self.cursor)
            if cpos >= 0:
                lo = min(lo, max(0, cpos - 5))
                hi = max(hi, min(len(self.index) - 1, cpos + 5))
        return lo, hi

    def _draw_zoom(self) -> None:
        ax = self.ax_zoom
        ax.clear()
        # clear() 之後舊的日期提示已經不在圖上，參考留著會讓 hover 以為提示
        # 還在，之後就再也不顯示了。
        self._hover_text = None
        self._hover_txt = ""
        if self.index is None or self.nav is None or not self.segs:
            ax.set_title("尚未載入基金", fontsize=9, loc="left")
            self.canvas_zoom.draw_idle()
            return

        lo, hi = self._zoom_window()
        view = self.index[lo : hi + 1]
        sel = self.segs[self.sel]
        # 空白段同樣不上色：放大圖也要維持「只有一條線」。
        visible = [(i, s) for i, s in enumerate(self.segs) if s.source != L.BLANK]
        ax.plot(view, self.logy[lo : hi + 1], color=LINE_COLOR, lw=1.0, marker="o", ms=2.4, zorder=3)

        for i, seg in visible:
            if seg.end < view[0] or seg.start > view[-1]:
                continue
            alpha = 0.32 if i == self.sel else 0.18
            ax.axvspan(seg.start, seg.end, color=LABEL_COLORS[seg.label], alpha=alpha, lw=0, zorder=1)
        if visible:
            for edge in (sel.start, sel.end):
                ax.axvline(edge, color=LINE_COLOR, lw=1.2, zorder=4)
        if self.cursor is not None:
            if visible:
                ax.axvline(self.cursor, color=CURSOR_COLOR, lw=1.4, ls="--", zorder=5)
            else:
                cpos = L.day_pos(self.index, self.cursor)
                if lo <= cpos <= hi:
                    ax.scatter(
                        [self.cursor], [self.logy[cpos]], s=34, facecolors="none",
                        edgecolors=CURSOR_COLOR, linewidths=1.3, zorder=5,
                    )

        ax.set_xlim(view[0], min(view[-1], self.index[-1]))
        ax.grid(True, color=GRID_COLOR, lw=0.6, zorder=0)
        ax.tick_params(labelsize=8)
        loc = mdates.AutoDateLocator(minticks=3, maxticks=8)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        cursor_txt = self.cursor.strftime("%Y-%m-%d") if self.cursor is not None else "-"
        one_seg = len(self.segs) == 1
        ax.set_title(
            f"zoom #{self.sel + 1}  {sel.start.strftime('%Y-%m-%d')} ~ "
            f"{sel.end.strftime('%Y-%m-%d')}（{L.seg_days(self.index, sel)}d, {sel.label}）"
            f"｜選中段放大：修邊界用 · cursor {cursor_txt}"
            + ("（只有一段，此圖等於全段）" if one_seg else ""),
            fontsize=8,
            loc="left",
            color="#222",
        )
        self._lock_limits(ax)
        self.canvas_zoom.draw_idle()

    # ------------------------------------------------------------------ #
    # 座標軸鎖定（hover 不能改變範圍）
    # ------------------------------------------------------------------ #
    def _lock_limits(self, ax) -> None:
        """畫完一張圖後鎖住座標範圍。

        為什麼要鎖：hover 提示框（Annotation）、色塊、游標線都會被
        matplotlib 算進 dataLim；只要 autoscale 還開著，任何一次重繪都可能
        把 xlim/ylim 撐開，使用者看到的就是「滑鼠移到右邊，整張圖往左縮」。
        鎖住之後，範圍只由 load_fund／滾輪縮放／Shift 平移決定。
        """
        ax.set_xmargin(0)
        ax.set_ymargin(0.05)
        ax.set_autoscale_on(False)
        self._locked_limits[id(ax)] = (ax.get_xlim(), ax.get_ylim())

    def _limits_of(self, ax):
        return self._locked_limits.get(id(ax), ((None, None), (None, None)))

    def _check_limits(self, ax, tag: str) -> None:
        """hover 之後比對範圍；被撐開就還原（並在除錯模式下說明原因）。"""
        want_x, want_y = self._limits_of(ax)
        if want_x[0] is None:
            return
        got_x, got_y = ax.get_xlim(), ax.get_ylim()
        if got_x == want_x and got_y == want_y:
            return
        ax.set_xlim(*want_x)
        ax.set_ylim(*want_y)
        if self.hover_debug:
            print(
                f"[hover] {tag} 座標範圍被自動縮放改動，已還原："
                f"xlim {got_x} → {want_x} / ylim {got_y} → {want_y}",
                file=sys.stderr,
            )

    # ------------------------------------------------------------------ #
    # 滑鼠：鍵盤全部保留，這裡是「只用手」也能標完的另一條路
    # ------------------------------------------------------------------ #
    def _connect_canvas(self, canvas, chart: str) -> None:
        """四種滑鼠事件接同一個處理函式；`chart` 決定座標要對哪張圖。"""
        canvas.mpl_connect("button_press_event", lambda e: self._on_press(chart, e))
        canvas.mpl_connect("button_release_event", lambda e: self._on_release(chart, e))
        canvas.mpl_connect("motion_notify_event", lambda e: self._on_motion(chart, e))
        if chart == "full":
            canvas.mpl_connect("scroll_event", self._on_scroll)

    def _chart(self, chart: str):
        if chart == "full":
            return self.ax_full, self.canvas_full
        return self.ax_zoom, self.canvas_zoom

    def _day_at(self, ax, event) -> pd.Timestamp | None:
        """滑鼠位置 → 最近的交易日（不在圖內或視窗外就 None）。"""
        if self.index is None or event.xdata is None:
            return None
        inaxes = getattr(event, "inaxes", None)
        if inaxes is not None and inaxes is not ax:
            return None
        ts = _num2stamp(event.xdata)
        if ts is None:
            return None
        pos = L.nearest_pos(self.index, ts)
        return self.index[pos] if pos >= 0 else None

    def _boundary_at(self, ax, event) -> tuple[int, float] | None:
        """離哪一條段界最近？回傳 (左段索引, 邊界的 x 座標)，±6 px 才算抓到。

        為什麼用像素而不是日期：段界在放大圖上只差一個交易日，用日期比較會
        變成「一定要點到那一天」，手感很差；使用者要的是「點在線附近」。
        """
        if self.index is None or len(self.segs) < 2 or event.inaxes is not ax:
            return None
        y = ax.get_ylim()[0]
        for i in range(len(self.segs) - 1):
            for day in (self.segs[i].end, self.segs[i + 1].start):
                x = mdates.date2num(day)
                px = ax.transData.transform((x, y))[0]
                if abs(px - event.x) <= BOUNDARY_TOL_PX:
                    return i, x
        return None

    def _on_press(self, chart: str, event) -> None:
        if self.index is None or not self.segs or event.inaxes is None:
            return
        ax, _canvas = self._chart(chart)
        if event.inaxes is not ax:
            return
        day = self._day_at(ax, event)
        if day is None:
            return

        if event.button == 3:  # 右鍵：先定位再開選單
            self._select_day(day)
            self._popup_menu(chart, event)
            return
        if event.button != 1:
            return

        if event.dblclick:  # 雙擊：在該日切分
            self.set_cursor(day)
            self.split_at_day(day)
            return

        hit = self._boundary_at(ax, event)
        if hit is not None:
            # 命中邊界優先拖邊界（與框選互斥），拖曳中先不進 undo，
            # 放開才 push，這樣「拖歪了」只是一個 undo。
            self._drag = {
                "kind": "boundary",
                "chart": chart,
                "i": hit[0],
                "before": ([s.copy() for s in self.segs], self.sel),
                "moved": False,
            }
            return

        # 還不知道是「點一下」還是「拖一段」：記下按下的位置，放開時看位移。
        self._drag = {
            "kind": "pending",
            "chart": chart,
            "x": event.x,
            "y": event.y,
            "day": day,
            "before": ([s.copy() for s in self.segs], self.sel),
        }

    def _on_motion(self, chart: str, event) -> None:
        if self.index is None or not self.segs:
            return
        ax, canvas = self._chart(chart)
        drag = self._drag
        if drag is not None and drag.get("chart") == chart:
            if drag["kind"] == "pending":
                if event.inaxes is not ax or abs(event.x - drag["x"]) < CLICK_SLOP_PX:
                    return
                # 位移夠大 → 這是框選，不是點擊
                drag["kind"] = "range"
                drag["end"] = self._day_at(ax, event) or drag["day"]
                self._update_band(ax, drag["day"], drag["end"])
                return
            if drag["kind"] == "range":
                day = self._day_at(ax, event)
                if day is not None:
                    drag["end"] = day
                    self._update_band(ax, drag["day"], day)
                return
            if drag["kind"] == "boundary":
                day = self._day_at(ax, event)
                if day is not None:
                    self._drag_boundary(drag, day)
                return
        self._hover(ax, canvas, event)

    def _drag_boundary(self, drag: dict, day: pd.Timestamp) -> None:
        i = drag["i"]
        if i >= len(self.segs) - 1:
            return
        res = L.move_boundary(self.segs, self.index, i, day)
        if not res.changed:
            return
        drag["moved"] = True
        self.segs = res.segs
        if not (self.segs[self.sel].start <= self.cursor <= self.segs[self.sel].end):
            self.cursor = self.segs[self.sel].start
        self._throttled_drag_draw()

    def _throttled_drag_draw(self) -> None:
        """拖曳時限流重繪：25 fps 對人手來說是連續的，又不會把 CPU 吃滿。"""
        now = time.monotonic()
        gap = now - self._last_redraw
        if gap * 1000 >= DRAG_REDRAW_MS:
            self._last_redraw = now
            self._draw_full()
            self._draw_zoom()
        elif self._pending_redraw is None:
            self._pending_redraw = self.root.after(
                max(1, int(DRAG_REDRAW_MS - gap * 1000)), self._flush_drag_draw
            )

    def _flush_drag_draw(self) -> None:
        self._pending_redraw = None
        self._last_redraw = time.monotonic()
        self._draw_full()
        self._draw_zoom()

    def _update_band(self, ax, day1, day2) -> None:
        lo, hi = (day1, day2) if day1 <= day2 else (day2, day1)
        x0, x1 = mdates.date2num(lo), mdates.date2num(hi)
        y0, y1 = ax.get_ylim()
        width = max(x1 - x0, 0.4)
        if self._band is None or self._band.axes is not ax:
            self._band = Rectangle(
                (x0, y0), width, y1 - y0, facecolor=BAND_COLOR, alpha=0.18,
                edgecolor=BAND_COLOR, lw=1.0, zorder=2.5,
            )
            self._band.set_in_layout(False)  # 選取框不參與佈局，免得拖曳時圖縮放
            ax.add_patch(self._band)
        else:
            self._band.set_xy((x0, y0))
            self._band.set_width(width)
            self._band.set_height(y1 - y0)
        ax.figure.canvas.draw_idle()

    def _remove_band(self) -> None:
        if self._band is not None:
            try:
                self._band.remove()
            except (ValueError, AttributeError):
                pass
            self._band = None

    def _hover_note(self, ax):
        """日期提示框：每張圖只建一次，之後只改文字與位置。

        兩個關鍵設定：
        * `annotation_clip=False`：貼近右邊緣時不要被裁掉而反覆重畫；
        * `set_in_layout(False)`：不要算進 tight bbox。這個視窗用
          constrained_layout，提示框一旦進了佈局，貼右邊就會把 axes 往左擠。
        """
        if self._hover_text is not None and self._hover_text.axes is not ax:
            try:
                self._hover_text.remove()
            except (ValueError, AttributeError):
                pass
            self._hover_text = None
        if self._hover_text is None:
            self._hover_text = ax.annotate(
                "", xy=(self.index[0], float(self.logy[0])),
                xytext=(8, 10), textcoords="offset points",
                fontsize=8, color="#333", zorder=6,
                annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fffbe8", ec="#c9b458", lw=0.6, alpha=0.95),
            )
            self._hover_text.set_in_layout(False)
            self._hover_text.set_clip_on(False)
            self._hover_txt = ""
            self._hover_flip = (False, False)
        return self._hover_text

    def _hover(self, ax, canvas, event) -> None:
        """hover 只顯示日期提示，不移動游標（游標改成點擊才定位）。

        這裡**不碰座標範圍**：不呼叫 relim()/autoscale_view()/set_xlim()。
        提示框是佈局外的既有物件，座標軸在 _draw_full/_draw_zoom 結尾
        已經鎖住（_lock_limits），所以滑鼠掃過右緣也不會把圖撐開。
        """
        widget = canvas.get_tk_widget()
        hit = self._boundary_at(ax, event)
        want = "sb_h_double_arrow" if hit is not None else ""
        if self._cursor_shape.get(id(widget)) != want:
            try:
                widget.configure(cursor=want)
            except tk.TclError:
                pass
            self._cursor_shape[id(widget)] = want

        note = self._hover_note(ax)
        day = self._day_at(ax, event)
        if day is None:
            if note.get_visible():
                note.set_visible(False)
                ax.figure.canvas.draw_idle()
            self._check_limits(ax, "hover-leave")
            return
        pos = L.day_pos(self.index, day)
        if pos < 0:
            return
        y = float(self.logy[pos])
        nav = float(self.nav["nav"].iloc[pos]) if "nav" in self.nav.columns else float("nan")
        txt = f"{day.strftime('%Y-%m-%d')}  NAV {nav:.4f}"
        # 貼近右緣／上緣時把提示框翻到另一側，否則文字會被圖框切掉。
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        fx = (float(mdates.date2num(day)) - x0) / (x1 - x0) if x1 > x0 else 0.5
        fy = (y - y0) / (y1 - y0) if y1 > y0 else 0.5
        flip_x = fx > 0.78
        flip_y = fy > 0.82
        note.set_ha("right" if flip_x else "left")
        note.xyann = (-8 if flip_x else 8, -14 if flip_y else 10)
        if self._hover_txt != txt or self._hover_flip != (flip_x, flip_y) or not note.get_visible():
            note.set_text(txt)
            note.xy = (day, y)
            note.set_visible(True)
            self._hover_txt = txt
            self._hover_flip = (flip_x, flip_y)
            ax.figure.canvas.draw_idle()
        self._check_limits(ax, "hover")

    def _on_release(self, chart: str, event) -> None:
        drag, self._drag = self._drag, None
        if drag is None or drag.get("chart") != chart:
            return
        kind = drag["kind"]
        if kind == "boundary":
            if drag.get("moved"):
                before_segs, before_sel = drag["before"]
                self.history.push(before_segs, before_sel)
                self.mod_count += 1
                self.dirty = True
                seg = self.segs[drag["i"]]
                self._notes = [f"拖曳邊界 → {seg.end.strftime('%Y-%m-%d')}"]
                self._refresh_all()
                self._set_status_saved("載入")
                self._autosave_now()
            return
        if kind == "range":
            self._remove_band()
            day2 = drag.get("end") or drag["day"]
            lo, hi = (drag["day"], day2) if drag["day"] <= day2 else (day2, drag["day"])
            res = L.apply_range(self.segs, self.index, lo, hi, label=self.label_mode)
            new_sel = None
            if res.changed:
                # 框選＝人明確指定了這塊的標籤：這是「看過這個窗口」的證據。
                self.decided = True
                j = L.segment_at(res.segs, lo)
                new_sel = j if j is not None else None
            self._commit(res, new_sel=new_sel)
            return
        # pending：位移沒超過門檻 → 當成點擊，定位游標並選中該段
        self._select_day(drag["day"])

    # 舊名稱保留（外部/測試可能直接呼叫）
    def _on_full_click(self, event) -> None:
        self._on_press("full", event)

    def _on_zoom_motion(self, event) -> None:
        self._on_motion("zoom", event)

    def _on_zoom_click(self, event) -> None:
        self._on_press("zoom", event)

    def _select_day(self, day: pd.Timestamp) -> None:
        i = L.segment_at(self.segs, day)
        if i is not None:
            self.set_sel(i)
        self.set_cursor(day)

    def split_at_day(self, day: pd.Timestamp) -> bool:
        """在 `day` 切一刀；`day` 已經是段首時不做事（切不出 0 天的段）。"""
        i = L.segment_at(self.segs, day)
        if i is None:
            return False
        if self.segs[i].start == day:
            self.flash("這裡已經是段首，往後一天再切")
            return False
        return self._commit(L.split_at(self.segs, self.index, i, day), new_sel=i + 1)

    def _popup_menu(self, chart: str, event) -> None:
        # 先讓「選取段＋游標」對準按下去的那一天：選單裡的動作都作用在目前
        # 選取段上，若選取段還停在別處，使用者會覺得選單動錯了人。
        day = self._day_at(self.ax_full if chart == "full" else self.ax_zoom, event)
        if day is not None:
            self._select_day(day)
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="設為上漲", accelerator="1", command=lambda: self.set_label("up"))
        menu.add_command(label="設為下跌", accelerator="2", command=lambda: self.set_label("down"))
        menu.add_command(label="設為區間", accelerator="3", command=lambda: self.set_label("range"))
        menu.add_separator()
        menu.add_command(label="在此切分（游標處）", accelerator="s", command=self.split)
        menu.add_command(label="與下一段合併", accelerator="m", command=self.merge_next)
        menu.add_separator()
        menu.add_command(label="刪除此段…", accelerator="x", command=self._menu_delete)
        try:
            gui = getattr(event, "guiEvent", None)
            if gui is not None:
                menu.tk_popup(int(gui.x_root), int(gui.y_root))
            else:
                x, y = self.root.winfo_pointerxy()
                menu.tk_popup(x, y)
        finally:
            try:
                menu.grab_release()
            except tk.TclError:
                pass
        # 保留參考：選單被 GC 掉會一閃就消失
        self._menu = menu

    def _menu_delete(self) -> None:
        if not self.segs:
            return
        if len(self.segs) <= 1:
            self.flash("只剩一段，不能刪除")
            return
        seg = self.segs[self.sel]
        ok = messagebox.askyesno(
            "刪除此段",
            f"刪除第 {self.sel + 1} 段 {seg.start:%Y-%m-%d} ~ {seg.end:%Y-%m-%d}？",
        )
        if ok:
            self.delete()

    # ---- 時間軸縮放（只動全歷史圖的視窗，不動資料） -------------------- #
    def _on_scroll(self, event) -> None:
        if self.index is None or self.nav is None or len(self.index) < 2:
            return
        if event.inaxes is not self.ax_full:
            return
        n = len(self.index)
        lo = L.day_pos(self.index, self.view[0]) if self.view else 0
        hi = L.day_pos(self.index, self.view[1]) if self.view else n - 1
        lo, hi = max(0, lo), min(n - 1, hi)
        span = max(2, hi - lo + 1)
        state = (getattr(event, "key", "") or "").lower()
        up = event.button in ("up", "scrollup")

        if "shift" in state:  # Shift+滾輪 = 平移
            step = max(1, int(span * 0.2))
            shift = -step if up else step
            a = max(0, min(n - span, lo + shift))
            b = a + span - 1
        else:  # 滾輪 = 以游標日為中心縮放
            anchor = self._day_at(self.ax_full, event)
            center = L.day_pos(self.index, anchor) if anchor is not None else (lo + hi) // 2
            if center < 0:
                center = (lo + hi) // 2
            new_span = int(round(span * (0.8 if up else 1.25)))
            new_span = max(MIN_VISIBLE_BARS, min(n, new_span))
            a = max(0, min(n - new_span, center - new_span // 2))
            b = a + new_span - 1

        self.view = None if (b - a + 1) >= n else (self.index[a], self.index[b])
        self._draw_full()
        self.flash(
            f"時間軸 {self.view[0]:%Y-%m-%d} ~ {self.view[1]:%Y-%m-%d}（{b - a + 1} 交易日）"
            if self.view
            else "時間軸：全歷史"
        )

    def zoom_reset(self) -> None:
        if self.view is None:
            return
        self.view = None
        self._draw_full()
        self.flash("時間軸：全歷史")

    # ------------------------------------------------------------------ #
    # 選取與游標
    # ------------------------------------------------------------------ #
    def set_sel(self, i: int) -> None:
        if not self.segs:
            return
        i = max(0, min(i, len(self.segs) - 1))
        changed = i != self.sel
        self.sel = i
        self._syncing = True
        try:
            iid = str(i)
            self.tree.selection_set(iid)
            self.tree.see(iid)
        except tk.TclError:
            pass
        finally:
            self._syncing = False
        if changed:
            # 游標留在原處若已不在本段，改放到本段起點（可預期的位置）
            seg = self.segs[i]
            if self.cursor is None or not (seg.start <= self.cursor <= seg.end):
                self.cursor = seg.start
            self._draw_full()
            self._draw_zoom()
            self._refresh_progress()

    def set_cursor(self, day: pd.Timestamp) -> None:
        self.cursor = day
        self._draw_full()
        self._draw_zoom()

    def set_label_mode(self, label: str) -> None:
        """設定「目前標籤」：滑鼠框選新段時用它，工具列下拉與 1/2/3 都走這裡。"""
        if label not in L.LABELS:
            return
        self.label_mode = label
        try:
            self.var_label.set(LABEL_TEXT[label])
        except (tk.TclError, KeyError):
            pass

    def move_cursor(self, delta: int) -> None:
        if self.index is None:
            return
        pos = L.day_pos(self.index, self.cursor) if self.cursor is not None else -1
        if pos < 0:
            pos = L.day_pos(self.index, self.segs[self.sel].start)
        pos = max(0, min(len(self.index) - 1, pos + delta))
        self.cursor = self.index[pos]
        self._draw_full()
        self._draw_zoom()
        self._refresh_progress()

    def _on_tree_select(self, _event=None) -> None:
        if self._syncing:
            return
        picked = self.tree.selection()
        if not picked:
            return
        try:
            i = int(picked[0])
        except (TypeError, ValueError):
            return
        if i != self.sel:
            self.set_sel(i)

    # ------------------------------------------------------------------ #
    # 編輯：全部經由 _commit，確保 undo / 驗證 / 草稿都不會被漏掉
    # ------------------------------------------------------------------ #
    def _commit(self, result: L.Result, *, new_sel: int | None = None) -> bool:
        segs, changed, msg = result
        if not changed:
            if msg:
                self.flash(msg)
            return False
        self.history.push(self.segs, self.sel)  # 先存「改之前」的狀態
        self.segs = segs
        if new_sel is not None:
            self.sel = new_sel
        self.sel = max(0, min(self.sel, len(self.segs) - 1))
        self.mod_count += 1
        self.dirty = True
        if self.segs:
            seg = self.segs[self.sel]
            if self.cursor is None or not (seg.start <= self.cursor <= seg.end):
                self.cursor = seg.start
        self._refresh_all()
        self._set_status_saved("載入")
        self._autosave_now()
        return True

    def nudge_start(self, delta: int) -> None:
        if not self.segs:
            return
        res = L.nudge_start(self.segs, self.index, self.sel, delta)
        if not res.changed:
            # 首段起點釘在窗口第一天、或已經貼著前一段，再推也不動。靜靜沒反應
            # 會讓人以為按鍵壞了，給一句提示。
            self.flash("起點已到極限（首段起點釘在窗口第一天，或已貼著前一段）")
            return
        self._commit(res)

    def nudge_end(self, delta: int) -> None:
        if not self.segs:
            return
        res = L.nudge_end(self.segs, self.index, self.sel, delta)
        if not res.changed:
            self.flash("終點已到極限（末段終點釘在窗口最後一天，或已貼著下一段）")
            return
        self._commit(res)

    def set_label(self, label: str) -> None:
        # 目前標籤跟著改：之後用滑鼠框選的新段才會套到同一個標籤。
        self.set_label_mode(label)
        if not self.segs:
            return
        # 按 1/2/3 本身就是一次明確判斷（即使 label 沒變也是「我看過這一段」）。
        self.decided = True
        self._commit(L.set_label(self.segs, self.index, self.sel, label))

    def accept(self) -> None:
        if not self.segs:
            return
        self.decided = True  # p ＝ 逐段確認 model 段
        self._commit(L.accept_one(self.segs, self.sel))

    def accept_all(self) -> None:
        if not self.segs:
            return
        self.decided = True  # a ＝ 整窗確認
        self._commit(L.accept_all(self.segs))

    def split(self) -> None:
        if not self.segs:
            return
        if self.cursor is None:
            self.flash("先在放大圖上把游標移到切分日（或按 ← →）")
            return
        # 以「游標所在的段」為準：滑鼠點過的地方不見得等於選取段（例如先點
        # 別段再按 s），切在游標處比切在選取段更符合直覺。
        self.split_at_day(self.cursor)

    def merge_next(self) -> None:
        if not self.segs:
            return
        res = L.merge_next(self.segs, self.index, self.sel)
        if not res.changed:
            self.flash("已經是最後一段，沒有下一段可以合併")
            return
        self._commit(res)

    def delete(self) -> None:
        if not self.segs:
            return
        if len(self.segs) <= 1:
            self.flash("只剩一段，沒有東西可以刪（要清空重來請按「空白開始」）")
            return
        # 刪除後選取「吸收它的那一段」（前一段），游標跟著落地
        self._commit(L.delete_at(self.segs, self.index, self.sel), new_sel=max(0, self.sel - 1))

    def undo(self) -> None:
        state = self.history.undo()
        if state is None:
            self.flash("沒有可復原的操作")
            return
        self.segs, self.sel = state
        self.sel = max(0, min(self.sel, len(self.segs) - 1))
        if self.segs:
            seg = self.segs[self.sel]
            if self.cursor is None or not (seg.start <= self.cursor <= seg.end):
                self.cursor = seg.start
        self.mod_count += 1
        self.dirty = True
        self._refresh_all()
        self._set_status_saved("載入")
        self._autosave_now()

    # ------------------------------------------------------------------ #
    # 窗口切換
    # ------------------------------------------------------------------ #
    def _next_unreviewed(self, cur: int, delta: int) -> int | None:
        """從 cur 出發（不含 cur）找第一個尚未審核的「窗口」index；繞回開頭。

        為什麼優先跳未審核：整批評量時最常做的動作是「審完一個窗口 → 換下一個」。
        「已開啟但全是 model」的窗口（seeded）仍算未審核，因為使用者還沒逐段確認，
        這正是要靠 `n` 帶他回去的地方。同一檔的另一個窗口是**不同項目**，也在
        這條序列裡。
        """
        n = len(self.entries)
        for k in range(1, n):
            j = (cur + k * delta) % n
            if self._state_of_entry(self.entries[j]) != REVIEWED:
                return j
        return None

    def _entry_index(self) -> int:
        """目前窗口在 entries 裡的位置；沒載入或找不到就 -1。"""
        if self.entry is None:
            return -1
        for i, e in enumerate(self.entries):
            if e.fund == self.entry.fund and e.start == self.entry.start and e.end == self.entry.end:
                return i
        return -1

    def next_window(self, delta: int) -> None:
        if not self.entries:
            self.flash("data/non_labelled 下沒有任何原始淨值檔")
            return
        cur = self._entry_index()
        if cur >= 0:
            i = self._next_unreviewed(cur, delta)
            if i is None:
                # 其他窗口都審核完了 → 退回「相鄰一個窗口」，讓使用者還是能回頭修。
                i = (cur + delta) % len(self.entries)
        else:
            # 還沒載入任何窗口：直接落到第一個未審核的窗口（沒有就第一個）。
            i = next(
                (
                    k
                    for k, e in enumerate(self.entries)
                    if self._state_of_entry(e) != REVIEWED
                ),
                0,
            )
        target = self.entries[i]
        if cur >= 0 and i == cur:
            self.flash("只剩這個窗口還沒審核")
            return
        if not self._save_before_switch():
            return
        self.load_entry(target)

    # 舊名稱保留：`--next` 的語意已經改成窗口層級，但呼叫點還在用 `next_fund`。
    def next_fund(self, delta: int) -> None:
        self.next_window(delta)

    # ------------------------------------------------------------------ #
    # 存檔 / 草稿
    # ------------------------------------------------------------------ #
    def _review_gate(self) -> L.ReviewGate:
        """唯一的審核閘門：存檔與完成都只認這一個判斷。

        `data/labelled/` 是「已完成」的檔案，`review_state_of()` 只看它有沒有
        model 行。所以「能不能寫 labelled」必須跟「能不能完成」用同一套判斷，
        否則存檔就變成繞過驗證的後門（半成品也會被算成已審核）。
        """
        self.refresh_validation()
        nav = None
        if self.nav is not None:
            nav = self.nav.get("nav") if hasattr(self.nav, "get") else None
        gate = L.window_review_gate(
            self.segs,
            self.index,
            self.cfg,
            nav=nav,
            fund=self.entry.fund if self.entry else "",
            issues=self.issues,
            decided=bool(getattr(self, "decided", False)),
        )
        if not gate.ok or not self.entry:
            return gate
        # 預檢：能不能退休原始檔。存檔也要問，不然會留下「labelled 已審核、
        # 原始檔還在」的窗口——`--next` 會跳過它，那個 raw 就永遠沒人清。
        blockers = dataio.retire_blockers(
            self.entry.fund,
            self.entry.start,
            self.entry.end,
            self.cfg,
            segments=[(seg.start, seg.end) for seg in self.segs],
        )
        if blockers:
            return gate.rejected("原始檔還不能退休（尚未刪除）", blockers)
        return gate

    def save(self) -> bool:
        """Ctrl+S：能通過審核閘門才寫 `data/labelled/`，否則只寫進度。

        「存檔」與「完成」共用 `_review_gate()`：有 error、還是空白畫布、
        沒有任何人工判斷時一律只寫 `data/in_progress/`，狀態列說明為什麼，
        這樣 `--list` 不會把半成品算成已審核。
        """
        if not self.entry or not self.segs:
            self.flash("尚無可存的標注")
            return False
        if len(self.segs) == 1 and self.segs[0].source == L.BLANK:
            # 空白畫布原封不動就存檔，等於替使用者宣告「整段都是 range」，
            # 這種檔案比沒有檔案更糟（會被當成已標注）。不寫。
            self.flash("空白畫布尚未標注，未寫檔（先切一段或框選再存）")
            return False
        gate = self._review_gate()
        if not gate.ok:
            return self._save_in_progress_only(f"尚未完成：{gate.reason}")
        target = self.entry.label_file(self.cfg)
        # 存檔是覆寫：同一個窗口重存時，先留一份 `<code>_<s>_<e>.csv.bak`
        # （單一代，只保留上一次的內容）；備份失敗不該擋存檔。
        bak = target.with_name(target.name + ".bak")
        try:
            if target.exists():
                bak.write_bytes(target.read_bytes())
        except OSError:
            bak = None
        try:
            save_labels(self._frame(), target)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("存檔失敗", f"{target}\n{exc}")
            return False
        self.dirty = False
        self.memory_from_file = True  # 畫面內容＝剛寫進檔案的那一份
        # 存檔後重新讀檔判斷 reviewed/seeded；key 是標注檔路徑（窗口層級）。
        self._state_cache.pop(str(target), None)
        self._set_status_saved("存檔", target)
        self._refresh_progress()
        warns = [i for i in self.issues if not i.is_error]
        if warns:
            self.flash(f"已存檔 {self._rel(target)}（{len(warns)} 個 warn）")
        else:
            self.flash(f"已存檔 {self._rel(target)}")
        return True

    def _save_in_progress_only(self, reason: str) -> bool:
        """閘門沒過時的存檔落點：只寫 `data/in_progress/`，並說明原因。"""
        target = in_progress_path(
            self.entry.fund, self.entry.start, self.entry.end, self.cfg, create=True
        )
        try:
            save_labels(self._frame(), target)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("存進度失敗", f"{target}\n{exc}")
            return False
        # 畫面已經落地（在 in_progress）→ 未存檔紅點可以清掉；但 memory_from_file
        # 不動：進度檔不是 labelled，不能因此算「已審核」。
        self.dirty = False
        self.last_progress_ts = _now()
        self._set_status_saved("進度", target)
        self._refresh_progress()
        self.flash(f"已存進度（{reason}）→ {self._rel(target)}")
        return True

    def save_progress(self) -> bool:
        """Ctrl+S：把目前編輯寫進 `data/in_progress`（可反覆覆蓋）。

        刻意只寫進度目錄：`data/labelled/` 是「已完成」的檔案，`data/non_labelled/`
        的原始淨值也只有按下「完成並關閉」才會被刪。所以這裡存幾次都不會動到
        真正的資料，關掉視窗再回來也不會丟掉剛才的判斷。
        """
        if not self.entry or not self.segs:
            self.flash("尚無可存的進度")
            return False
        if len(self.segs) == 1 and self.segs[0].source == L.BLANK:
            # 空白畫布原封不動存成進度，等於宣告「整段都是 range」，還是不要寫。
            self.flash("空白畫布尚未標注，未存進度（先切一段或框選再存）")
            return False
        target = in_progress_path(
            self.entry.fund, self.entry.start, self.entry.end, self.cfg, create=True
        )
        # 驗證一起更新：狀態列的 error/warn 數字要和剛寫下去的內容一致。
        self.refresh_validation()
        try:
            save_labels(self._frame(), target)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("存進度失敗", f"{target}\n{exc}")
            return False
        # 畫面內容已經落地（在 in_progress），所以「未存檔」紅點可以清掉；
        # 但 memory_from_file 不動——進度檔不是 labelled，不能因此算「已審核」。
        self.dirty = False
        self.last_progress_ts = _now()
        self._set_status_saved("進度", target)
        self._refresh_progress()
        self.flash(f"已存進度 {self.last_progress_ts} → {self._rel(target)}")
        return True

    def finish(self) -> bool:
        """Ctrl+E：驗證 → 確認原始檔能退休 → 寫 labelled → 刪原始檔與進度草稿 → 關窗。

        驗證有任何 error 就停在原地（只彈「無法完成」），絕不寫 labelled、
        也絕不刪 non_labelled 的原始檔——否則一個手誤就把半成品變成「已完成」，
        原始淨值還沒了，連重標的機會都沒有。

        驗證過了也不算完：先用 `dataio.retire_blockers()` 問「這個窗口的原始檔
        到底能不能退休」。判斷用的是**即將寫入的段**（不是磁片上舊的 labelled），
        所以第一次完成也查得到；有問題就當場列出來並留在原地，不會等到關窗後
        才印一行「未刪除：…」——那時使用者已經離開，問題也沒得修。
        """
        if not self.entry or not self.segs:
            self.flash("尚無可完成的標注")
            return False
        if len(self.segs) == 1 and self.segs[0].source == L.BLANK:
            self.flash("空白畫布尚未標注，無法完成（先切一段或框選）")
            return False
        # 唯一的閘門（存檔也走同一個）：驗證 → 有沒有人的判斷 → 原始檔能不能退休。
        # 用該窗口的交易日索引重算驗證（NAV 也是這個窗口的），不是拿全歷史去驗；
        # 否則端點/區間誤差會全部誤報。
        gate = self._review_gate()
        if gate.blockers:
            # 預檢：任何寫入之前先確認原始檔能退休（不寫 labelled、不刪檔、不關窗）。
            self._panel_retire_blockers(list(gate.blockers))
            self._show_finish_blockers(list(gate.blockers))
            return False
        if gate.errors:
            self._show_finish_errors(list(gate.errors))
            return False
        if not gate.ok:
            # 空白畫布／完全沒有標注動作：不是 error，卻也還沒審核。講清楚原因，
            # 不要靜默把 model 段寫成 labelled。
            self.flash(f"無法完成：{gate.reason}")
            return False
        try:
            report = commit_window(
                self.entry.fund, self.entry.start, self.entry.end, self._frame(), self.cfg
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("完成失敗", f"{self.window_name}\n{exc}")
            return False
        self.dirty = False
        self.memory_from_file = True
        self._state_cache.pop(str(report.labelled), None)
        print(f"[labeler] 完成 {self.window_name}：{self._rel(report.labelled)}")
        print(f"[labeler] 原始檔：{report.raw_message}")
        if report.progress_removed:
            print("[labeler] 已刪除 in_progress 進度檔")
        if report.draft_removed:
            print("[labeler] 已刪除 .autosave 草稿")
        elif report.draft_kept is not None:
            print(f"[labeler] 草稿比匯出的標注新，保留為 {report.draft_kept}")
            self.flash(f"草稿比標注新，已保留為 {self._rel(report.draft_kept)}")
        self.root.destroy()
        return True

    def _show_finish_errors(self, errs) -> None:
        """「無法完成」對話框；selftest 會換掉它，避免真的彈窗卡住。"""
        messagebox.showerror("無法完成", finish_error_message(errs))

    def _show_finish_blockers(self, blockers) -> None:
        """「無法完成（原始檔不能退休）」對話框；測試／selftest 會換掉它。"""
        messagebox.showerror("無法完成", retire_blocker_message(blockers))

    def _panel_retire_blockers(self, blockers) -> None:
        """把不能完成的原因寫進底部驗證面板：關掉對話框後還看得到、還改得動。"""
        txt = getattr(self, "txt_val", None)
        if txt is None:
            return
        try:
            txt.configure(state="normal")
            txt.insert("end", "\n無法完成：原始檔不能退休（尚未刪除）\n", "head")
            for blocker in list(blockers)[:8]:
                txt.insert("end", f"{blocker}\n", "error")
            txt.insert(
                "end",
                f"共 {len(blockers)} 個問題，請修正後再完成（原始檔尚未被刪除）\n",
                "head",
            )
            txt.see("end")
            txt.configure(state="disabled")
        except tk.TclError:
            pass  # 視窗已經關掉（或 selftest 的替身）就不寫了

    def _autosave_now(self) -> None:
        """每次編輯後寫一份草稿，靜默；失敗只改狀態列，不打斷標注。"""
        if not self.autosave or not self.entry or not self.segs or self.index is None:
            return
        if not self.dirty:
            # 沒改過就不寫草稿：只是打開看一眼不應該留下任何檔案。
            return
        path = draft_path(self.entry.fund, self.entry.start, self.entry.end, self.cfg)
        try:
            save_labels(L.to_frame(self.segs, self.entry.fund), path)
            self.last_draft_ts = _now()
        except Exception as exc:  # noqa: BLE001
            self.lbl_save.configure(text=f"⚠ 草稿失敗：{exc}", foreground="#b26a00")
            return
        if not self.dirty:
            return
        self._set_status_saved("載入")

    def _autosave_tick(self) -> None:
        self._autosave_now()
        if self.autosave:
            self.root.after(self.autosave_ms, self._autosave_tick)

    def load_draft(self) -> None:
        """以 `data/.autosave/<code>_<s>_<e>.csv` 覆蓋目前編輯（可 u 復原）。"""
        if not self.entry:
            return
        path = draft_path(self.entry.fund, self.entry.start, self.entry.end, self.cfg)
        if not path.exists():
            self.flash(f"沒有草稿：{self._rel(path)}")
            return
        if not messagebox.askyesno("載入草稿", f"以草稿取代目前編輯？\n{self._rel(path)}"):
            return
        try:
            segs = L.from_frame(load_labels(path), scale=L.MAIN, default_source=L.MODEL)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("草稿讀取失敗", str(exc))
            return
        if not segs:
            self.flash("草稿是空的")
            return
        self.history.push(self.segs, self.sel)
        self.segs = L.normalize(segs, self.index)
        # 草稿裡只要有人的判斷，就算「這一窗已經被看過」；全是 model 的草稿
        # 仍然要重新確認（否則載入舊候選草稿就能直接完成）。
        self.decided = L.human_touched(self.segs)
        self.sel = 0
        self.cursor = self.segs[0].start
        self.mod_count += 1
        self.dirty = True
        self._refresh_all()
        self._set_status_saved("載入")
        self.flash(f"已載入草稿 {self.last_draft_ts}")

    # ------------------------------------------------------------------ #
    # 離開
    # ------------------------------------------------------------------ #
    def quit_app(self) -> None:
        if self.dirty:
            ans = messagebox.askyesnocancel(
                "離開",
                "有未存檔的變更，要先存檔嗎？\n\n是＝存檔後離開　否＝不存檔離開　取消＝留下",
            )
            if ans is None:
                return
            if ans and not self.save():
                return
        self.root.destroy()

    # ------------------------------------------------------------------ #
    # 按鍵
    # ------------------------------------------------------------------ #
    def _on_key(self, event):
        # F1／F11 跟標注狀態無關：還沒載入基金、甚至焦點在驗證區也要能用，
        # 所以放在 index 檢查之前。
        if event.keysym == "F1":
            self.show_help()
            return "break"
        if event.keysym == "F11":
            self.toggle_fullscreen()
            return "break"
        if self.index is None:
            return None
        ctrl = bool(event.state & 0x4)
        key = event.keysym
        ch = event.char or ""

        if ctrl:
            low = key.lower()
            if low == "s":  # Ctrl+S：只寫 in_progress（不寫 labelled、不刪原始檔）
                self.save_progress()
                return "break"
            if low == "e":  # Ctrl+E：驗證通過才寫 labelled、刪原始檔，然後關窗
                self.finish()
                return "break"
            if low == "q":
                self.quit_app()
                return "break"
            if low == "z":
                self.undo()
                return "break"
            if low == "d":
                self.load_draft()
                return "break"
            if key == "0" or low == "0":  # Ctrl+0：時間軸回到全歷史
                self.zoom_reset()
                return "break"
            # Ctrl+←/→：切換選取的段落（與 ↑↓ 相同，但方向符合「前後段」的直覺；
            # 純 ←/→ 是移動游標，兩者不衝突）
            if low == "left":
                self.set_sel(self.sel - 1)
                return "break"
            if low == "right":
                self.set_sel(self.sel + 1)
                return "break"
            return None

        focus = self.root.focus_get()
        if isinstance(focus, (ttk.Combobox, tk.Entry, ttk.Entry, tk.Text)):
            return None  # 下拉/文字框有焦點時不搶按鍵

        if key == "Up":
            self.set_sel(self.sel - 1)
            return "break"
        if key == "Down":
            self.set_sel(self.sel + 1)
            return "break"
        if key == "Left":
            self.move_cursor(-1)
            return "break"
        if key == "Right":
            self.move_cursor(1)
            return "break"

        # 用 event.char 判斷，才能同時吃到 Shift 後的 { } 與數字鍵
        if ch == "[" or key == "bracketleft":
            self.nudge_start(-1)
            return "break"
        if ch == "]" or key == "bracketright":
            self.nudge_start(1)
            return "break"
        if ch == "{" or key == "braceleft":
            self.nudge_end(-1)
            return "break"
        if ch == "}" or key == "braceright":
            self.nudge_end(1)
            return "break"

        if ch in ("1", "2", "3"):
            self.set_label({"1": "up", "2": "down", "3": "range"}[ch])
            return "break"

        low = ch.lower()
        if low == "p":
            self.accept()
            return "break"
        if low == "a":
            self.accept_all()
            return "break"
        if low == "s":
            self.split()
            return "break"
        if low == "m":
            self.merge_next()
            return "break"
        if low == "x":
            self.delete()
            return "break"
        if low == "u":
            self.undo()
            return "break"
        if low == "n":
            self.next_fund(1)
            return "break"
        if low == "b":
            self.next_fund(-1)
            return "break"
        if low == "l":  # L：載入這檔的既有標注
            self._on_load_labelled()
            return "break"
        return None


# --------------------------------------------------------------------------- #
# 啟動 / selftest
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="labeler.py",
        description="趨勢分段標注工具（tkinter，滑鼠＋鍵盤）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "按鍵：↑↓ 或 Ctrl+←/→ 選段  [ ] 起點  Shift+[ ] 終點  1/2/3 標籤  p 接受  a 全部接受\n"
            "      s 切分  m 合併  x 刪除  u 復原  Ctrl+S 儲存進度  Ctrl+E 完成並關閉\n"
            "      n/b 換窗口  L 載入既有標注  Ctrl+0 全覽  Ctrl+Q 離開  F11 全螢幕\n"
            "      F1 操作說明（完整按鍵與滑鼠用法）\n"
            "滑鼠：點圖定位  拖段界虛線移動邊界  雙擊切分  右鍵選單  拖曳框選區間  滾輪縮放"
        ),
    )
    ap.add_argument(
        "--fund",
        help="啟動時載入的基金代碼（用 --start/--end 指定要哪個窗口）",
    )
    ap.add_argument(
        "--raw",
        metavar="PATH",
        help=(
            "直接指定原始淨值檔（優先於 --fund），例如 "
            "data/non_labelled/024973_20250801_20261204.csv"
        ),
    )
    ap.add_argument(
        "--start",
        metavar="YYYY-MM-DD",
        help=(
            "要標的窗口起點（含當日）：用來選窗口，會用 dataio.find_raw 找涵蓋這一天的"
            "原始檔。窗口是原子的，選到哪個檔就標那個檔涵蓋的全部交易日"
        ),
    )
    ap.add_argument(
        "--end",
        metavar="YYYY-MM-DD",
        help="標注窗口終點（含當日）：用來選窗口；不給＝該檔最新交易日",
    )
    ap.add_argument(
        "--next",
        action="store_true",
        help="從第一個還沒有標注檔的窗口開始（預設行為；n/b 也在窗口層級切換）",
    )
    ap.add_argument(
        "--list",
        action="store_true",
        help="不開視窗：一列一個窗口列出交易日數 / 標注狀態 / 段數後結束",
    )
    ap.add_argument(
        "--selftest", action="store_true",
        help="建立視窗、載入基金、渲染兩張圖、跑一次 validate 後關閉（不進 mainloop）",
    )
    ap.add_argument("--no-autosave", action="store_true", help="關閉 data/.autosave 草稿")
    ap.add_argument("--autosave-seconds", type=float, default=30.0, help="草稿間隔秒數（預設 30）")
    ap.add_argument("--zoom-pad", type=int, default=30, help="放大圖左右各顯示幾個交易日（預設 30）")
    ap.add_argument(
        "--conflicts",
        metavar="PATH",
        help="gt_conflicts.py 產生的矛盾清單 JSON（只影響上方提示，不改資料）",
    )
    ap.add_argument(
        "--conflict-index",
        type=int,
        default=0,
        metavar="N",
        help="提示第 N 筆矛盾（1 起；需搭配 --conflicts）",
    )
    ap.add_argument(
        "--label-dir",
        metavar="PATH",
        help=(
            "標注檔輸出目錄（預設 data/labelled）。盲標／上限抽樣時指到獨立目錄，避免"
            "覆蓋真 GT；載入、草稿與 --list 也以此目錄為準"
        ),
    )
    ap.add_argument(
        "--source",
        choices=(SOURCE_AUTO, SOURCE_BLANK, SOURCE_LABELLED, SOURCE_PROGRESS, SOURCE_CANDIDATES),
        default=SOURCE_AUTO,
        help=(
            "啟動時畫面來源：auto=依 labelled→in_progress→candidates→空白 自動挑（預設）、"
            "blank=空白開始、labelled=既有標注、progress=進行中的進度、candidates=預標候選"
        ),
    )
    return ap.parse_args(argv)


def first_unreviewed(cfg: dict | None = None) -> str | None:
    """回傳第一個還沒有標注檔的「窗口」所屬基金（全審完則回傳第一個窗口）。

    `--next` 的預設起點：seeded（只看過一眼）不算審核，所以會從那裡接著做。
    """
    entries = raw_entries(cfg)
    for entry in entries:
        if entry.status(cfg) != REVIEWED:
            return entry.fund
    return entries[0].fund if entries else None


def resolve_window(
    fund: str,
    start: str | None = None,
    end: str | None = None,
    cfg: dict | None = None,
    raw: str | None = None,
) -> tuple[WindowEntry | None, pd.DatetimeIndex | None, str]:
    """命令列參數 → 一個窗口＋它的交易日索引；失敗回 `(None, None, 繁中訊息)`。

    窗口是原子的：`--start/--end` 只用來「選窗口」（交給 `dataio.find_raw`／新命名），
    不在窗口內部再裁一刀——裁了檔名（＝窗口）就跟內容對不上，`--list` 也會對不起來。
    """
    try:
        lo = parse_day(start, name="--start")
        hi = parse_day(end, name="--end")
    except ValueError as exc:
        return None, None, str(exc)
    if lo is not None and hi is not None and lo > hi:
        return None, None, f"開始日期 {lo.date()} 晚於結束日期 {hi.date()}"
    if raw:
        entry = entry_from_raw_path(raw, cfg)
        if entry is None:
            return None, None, f"找不到原始淨值檔：{raw}"
    else:
        entry = find_raw_window(fund, start, end, cfg)
        if entry is None:
            return None, None, f"找不到基金 {fund} 的原始淨值檔（窗口 {fmt_window(lo, hi)}）"
    try:
        nav = read_raw_file(entry.path)
    except Exception as exc:  # noqa: BLE001 - 翻成使用者看得懂的話
        return None, None, f"{entry.name} 讀取失敗：{exc}"
    index = pd.DatetimeIndex(nav.index)
    index = index[(index >= entry.start) & (index <= entry.end)]
    if not len(index):
        return None, None, f"{entry.window}：窗口內沒有交易日"
    if len(index) < 2:
        return None, None, f"{entry.window}：窗口內只有 {len(index)} 個交易日，無法分段"
    return entry, index, ""


def windowed_index(
    fund: str,
    start: str | None = None,
    end: str | None = None,
    cfg: dict | None = None,
) -> tuple[pd.DatetimeIndex | None, str]:
    """載入「該基金那個窗口」並回傳交易日索引；回傳 `(索引, 繁中錯誤訊息)`。

    跟 `LabelerApp.load_entry` 共用 `find_raw_window`，確保 GUI 內外判定一致；差別是
    這裡在建立 Tk 之前就能擋掉壞窗口／壞日期，所以 `--start`/`--end` 打錯不會先閃
    一個視窗再 exit 1（沒有 display 的機器也驗得動）。
    """
    _entry, index, err = resolve_window(fund, start, end, cfg)
    return index, err


def run_list(cfg: dict | None = None) -> int:
    """`--list`：純 CLI 報表，一列一個窗口（不建立任何 Tk 物件，沒有 display 也能跑）。

    reviewed / seeded 是兩個不同概念：種子一載入就落地成檔案，所以「有檔案」單獨
    不能代表標完了，報表把兩者分開列（中文狀態見 `STATUS_TEXT`）。
    """
    cfg = dataio.load_config() if cfg is None else cfg
    entries = raw_entries(cfg)
    if not entries:
        print(f"{dataio.get_raw_dir(cfg)} 下沒有任何原始淨值檔")
        return 0
    print(f"{'代碼':<8} {'窗口':<25} {'交易日':>5}  {'狀態':<8} {'段數':>4}")
    print("-" * 72)
    counts = {REVIEWED: 0, SEEDED: 0, PROGRESS: 0, CANDIDATE_ONLY: 0, NO_LABEL: 0}
    for entry in entries:
        lp = entry.label_file(cfg)
        bars = entry.days
        if not bars:
            try:
                bars = len(read_raw_file(entry.path))
            except Exception as exc:  # noqa: BLE001 - 報表不該因單檔壞掉而中斷
                bars = -1
                print(f"{entry.fund:<8} {entry.window:<25} {'ERR':>5}  {exc}", file=sys.stderr)
        state = entry.status(cfg)
        counts[state] = counts.get(state, 0) + 1
        n_main = "-"
        if lp.exists():
            try:
                n_main = str(int((load_labels(lp)["scale"].astype(str) == L.MAIN).sum()))
            except Exception:  # noqa: BLE001 - 壞檔不該讓整份報表中斷
                n_main = "ERR"
        print(
            f"{entry.fund:<8} {entry.window:<25} {bars:>5}  "
            f"{STATUS_TEXT[state]:<8} {n_main:>4}"
        )
    print("-" * 72)
    print(
        f"已審核 {counts[REVIEWED]} / 共 {len(entries)} 個窗口"
        f"（已開啟 {counts[SEEDED]}、進行中 {counts[PROGRESS]}、"
        f"只有候選 {counts[CANDIDATE_ONLY]}、未標注 {counts[NO_LABEL]}）"
    )
    print(
        f"窗口＝一個原始淨值檔，標注檔寫成 <code>_<起日>_<迄日>.csv"
        f"（{dataio.get_label_dir(cfg)}）；舊資料只有一整檔時整檔就是一個窗口"
        f"（建議起點 {DEFAULT_START}）"
    )
    return 0


def run_selftest(args: argparse.Namespace) -> int:
    """不進 mainloop 的煙霧測試：視窗、載入、兩張圖、validate、一次編輯+undo。"""
    cfg = dataio.load_config()
    entries = raw_entries(cfg)
    fallback = next(
        (e for e in entries if e.label_file(cfg).exists()),
        entries[0] if entries else None,
    )
    # 預設挑「已經有標注檔」的窗口：selftest 不該替使用者產生新檔案。
    # 有 --raw 就只認那個檔；有 --fund 就按窗口規則找；都沒有才退回預設窗口。
    entry, index, win_err = resolve_window(
        args.fund or (fallback.fund if fallback else ""),
        None if args.raw else args.start,
        None if args.raw else args.end,
        cfg,
        raw=args.raw,
    )
    if win_err:
        print(f"[selftest] {win_err}")
        return 2 if entry is None else 1
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"[selftest] 無法建立視窗（沒有可用 display？）：{exc}")
        return 1

    ok = True
    app: LabelerApp | None = None
    try:
        app = LabelerApp(
            root,
            autosave=False,
            zoom_pad=args.zoom_pad,
            persist_seeds=False,
            window_start=None,
            window_end=None,
        )
        app.hover_debug = True  # 這輪要看 hover 有沒有偷偷動到座標範圍
        # 'auto' 是開檔用的優先序，selftest 要驗「空白畫布」那組行為，所以固定用
        # blank；使用者明確指定其他來源時才照他的。
        sel_source = SOURCE_BLANK if args.source == SOURCE_AUTO else args.source
        loaded = app.load_entry(entry, source=sel_source) if entry is not None else False
        print(f"[selftest] 載入來源：{sel_source}（--source={args.source}）")
        if not loaded:
            print(f"[selftest] 載入 {args.raw or args.fund or (entry.name if entry else '')} 失敗")
            ok = False
        else:
            root.update_idletasks()
            root.update()
            app.canvas_full.draw()
            app.canvas_zoom.draw()
            root.update_idletasks()

            widget = app.canvas_full.get_tk_widget()
            widget_zoom = app.canvas_zoom.get_tk_widget()
            errs = [i for i in app.issues if i.is_error]
            warns = [i for i in app.issues if not i.is_error]
            print(
                f"[selftest] fund={app.fund} bars={len(app.index)} segments={len(app.segs)} "
                f"source={app.source_kind} min_len={app.min_len_eff} "
                f"window={fmt_window(app.index[0], app.index[-1])}"
            )
            print(f"[selftest] validate: {len(errs)} error / {len(warns)} warn")
            for issue in app.issues[:6]:
                print(f"[selftest]   {issue}")
            print(
                f"[selftest] canvas full={widget.winfo_width()}x{widget.winfo_height()} "
                f"zoom={widget_zoom.winfo_width()}x{widget_zoom.winfo_height()} "
                f"tree={app.tree.winfo_width()}x{app.tree.winfo_height()}"
            )

            # (1) 空白開始：只有一個未標注的整段，畫面上沒有色塊也沒有分界虛線
            #     （patches 只會有 axvspan；lines 只會有那一條走勢線）
            blank_ok = no_span_ok = True
            if sel_source == SOURCE_BLANK:
                blank_ok = (
                    app.source_kind == SOURCE_BLANK
                    and len(app.segs) == 1
                    and app.segs[0].source == L.BLANK
                )
                spans = len(app.ax_full.patches)
                lines = len(app.ax_full.lines)
                no_span_ok = spans == 0 and lines == 1
                print(
                    f"[selftest] blank_start: segments={len(app.segs)} "
                    f"spans={spans} lines={lines} ok={blank_ok and no_span_ok}"
                )
            else:
                print(f"[selftest] blank_start: 略過（來源 {app.source_kind}）")

            # (1c) 兩張圖的用途說明、空白畫布的說明文字，而且標題不能超出畫布寬度
            app.canvas_full.draw()
            app.canvas_zoom.draw()
            help_full = app.ax_full.get_title(loc="left")
            help_zoom = app.ax_zoom.get_title(loc="left")
            help_val = app.txt_val.get("1.0", "end")
            # 標題是 `loc="left"`，所以量寬度要拿 left 的 Text（取不到就退回中央的）。
            t_full = getattr(app.ax_full, "_left_title", app.ax_full.title)
            t_zoom = getattr(app.ax_zoom, "_left_title", app.ax_zoom.title)
            fit_full = (
                t_full.get_window_extent(app.canvas_full.get_renderer()).width
                <= app.ax_full.bbox.width
            )
            fit_zoom = (
                t_zoom.get_window_extent(app.canvas_zoom.get_renderer()).width
                <= app.ax_zoom.bbox.width
            )
            # 標題的用途說明：任何來源都必須出現，而且 1400 px 寬也要放得下。
            title_help_ok = (
                "全歷史：縮放/平移、看整體位置" in help_full
                and "｜選中段放大：修邊界用" in help_zoom
                and (len(app.segs) != 1 or "只有一段，此圖等於全段" in help_zoom)
                and fit_full
                and fit_zoom
            )
            # 驗證區的兩行說明只在「空白畫布」出現；載入既有標注時要留給 error/warn。
            blank_canvas = app.source_kind == SOURCE_BLANK and len(app.segs) == 1
            blank_text_ok = (
                not blank_canvas
                or (
                    "上圖＝全歷史走勢（縮放/平移用）" in help_val
                    and "切分：雙擊圖面或按 s" in help_val
                    and "本窗口最短段" in help_val
                )
            )
            blank_help_ok = title_help_ok and blank_text_ok

            # (1b) hover 不能影響座標範圍：滑到最右緣、貼齊邊緣、移出 axes
            #      再回來，xlim/ylim 必須一模一樣，右界也不得超過 index[-1]。
            ax = app.ax_full
            app.canvas_full.draw()
            right = float(mdates.date2num(app.index[-1]))
            last_y = float(app.logy[-1])
            px, py = (float(v) for v in ax.transData.transform((right, last_y)))

            def _fake(inaxes, xdata, ydata):
                return types.SimpleNamespace(
                    inaxes=inaxes, x=px, y=py, xdata=xdata, ydata=ydata,
                    button=None, dblclick=False, guiEvent=None,
                )

            hover_states = [
                ("right-edge", _fake(ax, right, last_y)),
                ("right-outside", _fake(ax, right + 0.4, last_y)),
                ("leave", _fake(None, None, None)),
                ("back", _fake(ax, right, last_y)),
            ]
            stable_x = stable_y = True
            for _tag, fake in hover_states:
                before_x, before_y = ax.get_xlim(), ax.get_ylim()
                app._hover(ax, app.canvas_full, fake)
                stable_x = stable_x and ax.get_xlim() == before_x
                stable_y = stable_y and ax.get_ylim() == before_y
            right_ok = ax.get_xlim()[1] <= right + 1e-6
            hover_ok = stable_x and stable_y and right_ok
            app.hover_debug = False  # 檢查完就安靜，避免 undo 迴圈被還原訊息洗版
            print(
                f"[selftest] hover_autoscale: xlim_stable={stable_x} "
                f"ylim_stable={stable_y} right_edge_ok={right_ok} ok={hover_ok}"
            )

            # 一次完整編輯迴圈：切分 → 移邊界 → 拖曳邊界 → 三次 undo 回到原狀
            before = [(s.start, s.end) for s in app.segs]
            n0 = len(app.segs)
            app.cursor = app.index[min(10, len(app.index) - 1)]
            app.split()
            split_ok = len(app.segs) == n0 + 1
            # 切段後驗證區要回到 error/warn，說明文字只在空白畫布出現。
            seg_help_ok = "上圖＝全歷史走勢" not in app.txt_val.get("1.0", "end")
            help_ok = blank_help_ok and seg_help_ok
            print(
                f"[selftest] help_text: ok={help_ok} "
                f"blank_help={blank_help_ok} segmented_help={seg_help_ok} "
                f"fit={fit_full and fit_zoom}"
            )
            app.nudge_end(-1)
            nudge_ok = [(s.start, s.end) for s in app.segs] != before
            # (2) 拖曳邊界：走與滑鼠完全相同的路徑（_drag_boundary + _on_release），
            #     拖完 tiling 必須仍然連續。
            app._drag = {
                "kind": "boundary",
                "chart": "full",
                "i": 0,
                "before": ([s.copy() for s in app.segs], app.sel),
                "moved": False,
            }
            app._drag_boundary(app._drag, app.index[min(5, len(app.index) - 1)])
            drag_ok = bool(app._drag["moved"]) and L.check_tiling(app.segs, app.index) == []
            app._on_release("full", None)
            print(
                f"[selftest] drag_boundary: moved={drag_ok} "
                f"tiling_ok={L.check_tiling(app.segs, app.index) == []} ok={drag_ok}"
            )
            app.canvas_full.draw()
            app.canvas_zoom.draw()
            app.undo()  # 拖曳
            app.undo()  # 移邊界
            app.undo()  # 切分
            undo_ok = [(s.start, s.end) for s in app.segs] == before
            invariant_ok = L.check_tiling(app.segs, app.index) == []
            print(
                f"[selftest] split={split_ok} nudge={nudge_ok} undo_restored={undo_ok} "
                f"tiling_ok={invariant_ok}"
            )
            print(f"[selftest] progress: {app.var_progress.get()}")

            # (3) 版面：1400x900 與 1280x720 下工具列都不能重疊；圖表放大要
            #     真的變寬變高。這裡量的是「實際配置到的像素」而不是算出來的
            #     估計值——Tk 的 width= 是字元數，只有量像素才知道有沒有被裁切。
            def _resize_to(want_w: int, want_h: int) -> None:
                root.geometry(f"{want_w}x{want_h}")
                for _ in range(10):
                    root.update()
                    if root.winfo_width() >= want_w - 10:
                        break
                    time.sleep(0.03)
                app._resize_redraw()
                root.update_idletasks()

            win_ok = True
            for want_w, want_h in ((1400, 900), (1280, 720)):
                _resize_to(want_w, want_h)
                bar_problems = app.toolbar_problems()
                board_w, board_h = root.winfo_width(), root.winfo_height()
                chart = app.canvas_full.get_tk_widget()
                # req <= 視窗寬才是真正的「不會被推出畫面」：只要有一個元件的
                # 需求寬度超過視窗，Tk 就會把整排東西擠到視窗外面。
                req_w = root.winfo_reqwidth()
                size_ok = (
                    not bar_problems
                    and board_w >= want_w - 10
                    and L.toolbar_fits(board_w)
                    and req_w <= want_w
                )
                win_ok = win_ok and size_ok
                print(
                    f"[selftest] toolbar@{board_w}x{board_h}: problems={len(bar_problems)} "
                    f"needed={L.toolbar_required_width_px()}px req={req_w}px "
                    f"chart={chart.winfo_width()}x{chart.winfo_height()} ok={size_ok}"
                )
                for line in bar_problems:
                    print(f"[selftest]   {line}")

            _resize_to(1280, 720)
            full_w = app.canvas_full.get_tk_widget().winfo_width()
            full_h = app.canvas_full.get_tk_widget().winfo_height()

            app.toggle_chart_zoom()
            root.update_idletasks()
            root.update()
            zoomed_w = app.canvas_full.get_tk_widget().winfo_width()
            zoomed_h = app.canvas_full.get_tk_widget().winfo_height()
            zoom_text = str(app.btn_chart_zoom.cget("text"))
            zoom_ok = (
                app.chart_zoom
                and zoom_text == "還原版面"
                and not app.right_panel.winfo_ismapped()
                and not app.val_frame.winfo_ismapped()
                and zoomed_w > full_w
                and zoomed_h > full_h
            )
            app.toggle_chart_zoom()
            root.update_idletasks()
            root.update()
            restore_ok = (
                not app.chart_zoom
                and str(app.btn_chart_zoom.cget("text")) == "圖表放大"
                and app.right_panel.winfo_ismapped()
                and app.val_frame.winfo_ismapped()
            )
            print(
                f"[selftest] chart_zoom: {full_w}x{full_h} -> {zoomed_w}x{zoomed_h} "
                f"text={zoom_text} restore={restore_ok} ok={zoom_ok and restore_ok}"
            )

            # (4) 按鍵路由：F1/F11 用替身驗證（真的叫 toggle_fullscreen 會把
            #     畫面切成全螢幕，測試不該那樣做）。
            class _Key:  # 假的 Tk 事件：_on_key 只讀 keysym／char／state
                def __init__(self, keysym: str, char: str = "", state: int = 0) -> None:
                    self.keysym = keysym
                    self.char = char
                    self.state = state

            calls: list[str] = []
            saved_help, saved_full = app.show_help, app.toggle_fullscreen
            app.show_help = lambda: calls.append("help")
            app.toggle_fullscreen = lambda: calls.append("fullscreen")
            key_ok = True
            for keysym, expect in (("F1", "help"), ("F11", "fullscreen")):
                calls.clear()
                app._on_key(_Key(keysym))
                key_ok = key_ok and calls == [expect]
            app.show_help, app.toggle_fullscreen = saved_help, saved_full

            # Ctrl+←/→：切換選取段（純 ←/→ 只能移動游標，不能改選取）
            saved_segs, saved_sel = list(app.segs), app.sel
            app.segs = L.seed_evenly(app.index, 3, label="range", source=L.HUMAN)
            app.sel = 1
            app._on_key(_Key("Right", state=0x4))
            right_ok = app.sel == 2
            app._on_key(_Key("Left", state=0x4))
            left_ok = app.sel == 1
            # 夾在邊界不越界
            app._on_key(_Key("Left", state=0x4))
            edge_ok = app.sel == 0
            ctrl_ok = right_ok and left_ok and edge_ok
            app.segs, app.sel = saved_segs, saved_sel
            # 圖表放大／還原會用 flash() 暫時蓋掉底部那一行，所以先把預設短句
            # 放回去再量，否則量到的會是「已還原版面…」這種暫時訊息。
            app.var_hint.set(app._hint_default)
            root.update_idletasks()
            hint_text = str(app.var_hint.get())
            hint_ok = (
                hint_text == L.HINT_SHORT
                and len(hint_text) <= 90
                and "\n" not in hint_text
            )
            print(
                f"[selftest] keys: f1_f11={key_ok} ctrl_arrows={ctrl_ok} "
                f"(right={right_ok} left={left_ok} edge={edge_ok}) "
                f"hint_len={len(hint_text)} hint_ok={hint_ok}"
            )

            # F1 視窗真的建得起來（建完馬上關掉，不留在畫面上）
            help_win = app.show_help()
            help_win_ok = help_win is not None and bool(help_win.winfo_exists())
            app._close_help(help_win)
            print(f"[selftest] help_window: ok={help_win_ok}")

            ok = (
                ok
                and len(app.index) > 0
                and len(app.segs) > 0
                and widget.winfo_width() > 200
                and widget.winfo_height() > 100
                and widget_zoom.winfo_width() > 200
                and widget_zoom.winfo_height() > 80
                and app.tree.winfo_width() > 200
                and split_ok
                and nudge_ok
                and undo_ok
                and invariant_ok
                and blank_ok
                and no_span_ok
                and drag_ok
                and hover_ok
                and help_ok
                and win_ok
                and zoom_ok
                and restore_ok
                and key_ok
                and hint_ok
                and help_win_ok
                and app.dirty  # undo 也算修改，草稿被關掉所以不會寫檔
            )

            # (5) 儲存進度／完成並關閉：全程用臨時目錄模擬，不碰真的 data/。
            #     放在最後是因為「完成」會 destroy 視窗，之後任何 widget 呼叫都會
            #     TclError——上面那些要量 widget 的檢查必須先做完。
            import shutil as _shutil
            import tempfile as _tempfile

            progress_ok = finish_err_ok = finish_ok = False
            tmp_root = Path(_tempfile.mkdtemp(prefix="labeler_selftest_"))
            try:
                tmp_cfg = {
                    "data": {
                        "raw_dir": str(tmp_root / "raw"),
                        "label_dir": str(tmp_root / "label"),
                        "candidate_dir": str(tmp_root / "cand"),
                        "in_progress_dir": str(tmp_root / "in_progress"),
                        # 歸檔目錄也要導到暫存：finish() 會把 raw 搬進 retired_raw/，
                        # 少了這一項就會在真正的 data/retired_raw/ 留下副本。
                        "retired_dir": str(tmp_root / "retired"),
                    }
                }
                for sub in ("raw", "label", "cand", "in_progress", "retired"):
                    (tmp_root / sub).mkdir(parents=True, exist_ok=True)
                # 原始檔複製進暫存 raw/：完成流程真的會刪檔，刪的必須是這一份，
                # 不能是 data/non_labelled/ 底下使用者真正在用的淨值。
                tmp_raw = tmp_root / "raw" / Path(app.raw_path).name
                _shutil.copyfile(app.raw_path, tmp_raw)
                saved_cfg = app.cfg
                app.cfg = tmp_cfg
                fund, lo, hi = app.entry.fund, app.entry.start, app.entry.end
                tmp_label = label_path_for(fund, lo, hi, tmp_cfg)
                tmp_prog = in_progress_path(fund, lo, hi, tmp_cfg)
                tmp_draft = draft_path(fund, lo, hi, tmp_cfg)
                print(f"[selftest] 進度／完成都在臨時目錄演練：{tmp_root}")

                # (5a) Ctrl+S：只寫 in_progress，不寫 labelled、不刪 raw
                #     前面的 undo 已經把畫面還原成「空白畫布」，而空白畫布本來就
                #     不給存進度（save_progress 的 guard）；先鋪一份真的標注。
                app.segs = L.seed_evenly(app.index, 3, label="range", source=L.HUMAN)
                app.sel, app.cursor = 0, app.segs[0].start
                # 兩顆新按鈕：文字／寬度要真的在（中文被裁切就是這裡沒設好）。
                # ttk 的 width 單位是「字元」，一個中文字大約佔兩個字元寬，
                # 所以直接拿它跟 CJK 換算後的字數比，確保留得住整串中文。
                def _char_units(text: str) -> int:
                    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)

                buttons_ok = bool(
                    app.btn_save.cget("text") == "存進度"
                    and app.btn_finish.cget("text") == "完成並關閉"
                    and int(app.btn_save.cget("width")) >= _char_units("存進度")
                    and int(app.btn_finish.cget("width")) >= _char_units("完成並關閉")
                    and app.btn_save.master is app.btn_finish.master
                )
                print(
                    f"[selftest] buttons: save={app.btn_save.cget('text')!r} "
                    f"w={app.btn_save.cget('width')} (need {_char_units('存進度')}) "
                    f"finish={app.btn_finish.cget('text')!r} "
                    f"w={app.btn_finish.cget('width')} (need {_char_units('完成並關閉')}) "
                    f"ok={buttons_ok}"
                )
                saved_dirty = app.dirty
                app.dirty = True
                progress_ok = bool(
                    app.save_progress()
                    and tmp_prog.exists()
                    and not tmp_label.exists()
                    and tmp_raw.exists()
                    and not app.dirty
                    and "已存進度" in str(app.lbl_save.cget("text"))
                )
                print(
                    f"[selftest] progress: saved={tmp_prog.exists()} "
                    f"labelled_written={tmp_label.exists()} raw_kept={tmp_raw.exists()} "
                    f"status={app.lbl_save.cget('text')!r} ok={progress_ok}"
                )

                # (5b) 有 error：彈「無法完成」、不寫 labelled、不刪 raw、不關窗
                real_refresh = app.refresh_validation
                real_dialog = app._show_finish_errors
                shown: list = []

                def _refresh_with_error() -> None:
                    real_refresh()
                    app.issues = list(app.issues) + [
                        Issue("error", "selftest", "測試用 error（不會真的寫檔）")
                    ]

                app.refresh_validation = _refresh_with_error
                app._show_finish_errors = lambda errs: shown.append(errs)
                blocked = app.finish()
                app.refresh_validation = real_refresh
                app._show_finish_errors = real_dialog
                msg = finish_error_message(shown[0]) if shown else ""
                lines = msg.splitlines()
                try:
                    alive = bool(root.winfo_exists())
                except tk.TclError:
                    alive = False
                finish_err_ok = bool(
                    blocked is False
                    and shown
                    and len(shown[0]) >= 1
                    and len(lines) >= 2
                    and lines[-1] == f"共 {len(shown[0])} 個 error，請修正後再完成"
                    and all(ln.startswith("[error] ") for ln in lines[:-1])
                    and not tmp_label.exists()
                    and tmp_raw.exists()
                    and alive
                )
                print(
                    f"[selftest] finish(error): blocked={blocked is False} "
                    f"errors={len(shown[0]) if shown else 0} "
                    f"labelled_written={tmp_label.exists()} raw_kept={tmp_raw.exists()} "
                    f"window_open={alive} ok={finish_err_ok}"
                )
                if lines:
                    print(f"[selftest] finish(error) 對話框末行：{lines[-1]}")

                # (5c) 沒有 error：寫 labelled、刪 raw、清 in_progress 與草稿、關窗
                tmp_draft.parent.mkdir(parents=True, exist_ok=True)
                save_labels(app._frame(), tmp_draft)  # 假草稿：驗證「完成會清掉它」
                app.segs = L.seed_evenly(app.index, 2, label="range", source=L.HUMAN)
                # 種子等於「使用者已經標過」：審核閘門看的是這個旗標（切分不算）。
                app.decided = True
                app.sel, app.cursor = 0, app.segs[0].start
                app.dirty = saved_dirty
                app.refresh_validation()  # 保險：真的沒有 error 才進「完成」
                no_err = not [i for i in app.issues if i.is_error]
                done = app.finish() if no_err else False
                try:
                    closed = not bool(root.winfo_exists())
                except tk.TclError:
                    closed = True
                finish_ok = bool(
                    no_err
                    and done
                    and closed
                    and tmp_label.exists()
                    and not tmp_raw.exists()
                    and not tmp_prog.exists()
                    and not tmp_draft.exists()
                )
                print(
                    f"[selftest] finish(ok): no_error={no_err} done={done} "
                    f"labelled={tmp_label.exists()} raw_deleted={not tmp_raw.exists()} "
                    f"progress_deleted={not tmp_prog.exists()} "
                    f"draft_deleted={not tmp_draft.exists()} closed={closed} ok={finish_ok}"
                )
                app.cfg = saved_cfg
            finally:
                _shutil.rmtree(tmp_root, ignore_errors=True)
            ok = ok and progress_ok and finish_err_ok and finish_ok and buttons_ok
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        ok = False
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass

    print("[selftest] OK" if ok else "[selftest] FAILED")
    return 0 if ok else 1


def _conflict_banner(args: argparse.Namespace, cfg: dict) -> str | None:
    """--conflicts 清單的第 N 筆提示字串；讀不到就回 None（複核是輔助，不該擋開窗）。"""
    if not getattr(args, "conflicts", None):
        return None
    try:
        import json

        from trendseg.conflicts import conflict_note

        payload = json.loads(Path(args.conflicts).read_text(encoding="utf-8"))
        items = payload.get("conflicts") or []
        i = int(getattr(args, "conflict_index", 0) or 0)
        if not 1 <= i <= len(items):
            return f"矛盾清單第 {i} 筆不存在（共 {len(items)} 筆）"
        return conflict_note(items[i - 1], i, len(items))
    except Exception as exc:  # noqa: BLE001
        return f"讀取矛盾清單失敗：{type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    args = _parse_args(argv)
    if args.list:
        return run_list()
    if args.selftest:
        return run_selftest(args)

    cfg = dataio.load_config()
    if args.label_dir:
        # 覆寫 [data].label_dir：盲標/上限抽樣的標注寫到獨立目錄，不動 data/labelled。
        cfg.setdefault("data", {})["label_dir"] = str(
            Path(args.label_dir).expanduser().resolve()
        )
    entries = raw_entries(cfg)
    if not entries and not args.raw:
        print(
            f"錯誤：{dataio.get_raw_dir(cfg)} 下沒有任何原始淨值檔，\n"
            "      請先確認 config.toml 的 [data].raw_dir 或匯出淨值 CSV。",
            file=sys.stderr,
        )
        return 2
    # 日期先驗：格式錯不要變成「找不到窗口」這種看不懂的訊息。
    try:
        lo = parse_day(args.start, name="--start")
        hi = parse_day(args.end, name="--end")
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 2
    if lo is not None and hi is not None and lo > hi:
        print(f"錯誤：開始日期 {lo.date()} 晚於結束日期 {hi.date()}", file=sys.stderr)
        return 2

    if args.raw:
        # --raw 直接指定檔案，優先於 --fund。
        entry = entry_from_raw_path(args.raw, cfg)
        if entry is None:
            print(f"錯誤：找不到原始淨值檔：{args.raw}", file=sys.stderr)
            return 2
    else:
        known = sorted({e.fund for e in entries})
        if args.fund and args.fund not in known:
            print(
                f"錯誤：找不到基金 {args.fund} 的原始淨值檔。\n"
                f"      可用基金（{len(known)} 檔）：{', '.join(known)}",
                file=sys.stderr,
            )
            return 2
        # 不給 --fund 時：--next（預設）＝第一個還沒標注的窗口；全部標完就開第一個。
        fund = args.fund or first_unreviewed(cfg)
        if not fund:
            print(
                f"錯誤：{dataio.get_raw_dir(cfg)} 下沒有可載入的原始淨值檔",
                file=sys.stderr,
            )
            return 2
        entry = find_raw_window(fund, args.start, args.end, cfg)
        if entry is None:
            print(
                f"錯誤：找不到基金 {fund} 的原始淨值檔"
                f"（窗口 {fmt_window(lo, hi)}）",
                file=sys.stderr,
            )
            return 2
    # 窗口先驗一次再開 GUI：讀不到／窗口內沒交易日都直接 exit 2。
    try:
        nav = read_raw_file(entry.path)
    except Exception as exc:  # noqa: BLE001
        print(f"錯誤：{entry.name} 讀取失敗：{exc}", file=sys.stderr)
        return 2
    if len(nav) < 2:
        print(f"錯誤：{entry.name} 只有 {len(nav)} 筆淨值，無法分段", file=sys.stderr)
        return 2

    root = tk.Tk()
    app = LabelerApp(
        root,
        autosave=not args.no_autosave,
        autosave_seconds=args.autosave_seconds,
        zoom_pad=args.zoom_pad,
        window_start=None if args.raw else args.start,
        window_end=None if args.raw else args.end,
        cfg=cfg,
        conflict_note=_conflict_banner(args, cfg),
    )
    app.load_entry(entry, source=args.source)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
