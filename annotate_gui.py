"""趨勢標注入口：單一 Tk 視窗，取代 `annotate.py` 的命令列問答。

核心是「一檔多窗口」：同一檔基金可以同時有多個淨值窗口並存，
    data/non_labelled/<code>_<YYYYMMDD>_<YYYYMMDD>.csv
    data/in_progress/<code>_<YYYYMMDD>_<YYYYMMDD>.csv
    data/labelled/<code>_<YYYYMMDD>_<YYYYMMDD>.csv
    data/candidates/<code>_<YYYYMMDD>_<YYYYMMDD>.csv
清單也照這個粒度列：**一列一個窗口**（代碼 / 窗口 / 交易日數 / 標注狀態）。
清單是「原始窗口 ∪ 進行中窗口」的聯集：同一窗口兩邊都有時只顯示一列，
狀態以「進行中」優先；只有 in_progress 檔、原始淨值已缺失的窗口也會列出來
（狀態加註「原始淨值已缺失」，雙擊不開標注器）。

三種操作：
1. `只抓取`     ：輸入代碼＋起訖日 → 抓累計淨值 → 裁到請求區間 → 備份同名舊檔 →
                  寫 `data/non_labelled/<code>_<實際起>_<實際迄>.csv` → 刷新清單。
                  **不開標注器**（純資料補齊／更新）。
2. `抓取並標注` ：同上，寫完檔直接開該窗口的標注器；關閉後驗證。
3. 雙擊清單任一列：不用抓取，直接開該列窗口的標注器
                  （`tools/labeler.py --source auto --fund <code> --start <s> --end <e>`）。

清單下方的「刪除此窗口」：一般列搬走 `data/non_labelled/` 的原始檔（與候選檔）；
「進行中」列只搬 `data/in_progress/` 的進度檔到 `data/.tmp/deleted_in_progress/`，
原始淨值與 labelled 一律不動。

標注器關閉後的收尾（兩種入口共用）：
    跑 `scripts/validate_labels.py <labelled 檔> --start <s> --end <e>`；
    驗證 0 error 且標注檔存在 → `dataio.retire_raw()` 把對應的 non_labelled
    檔歸檔到 `data/retired_raw/`（日誌印「已歸檔 non_labelled/… → retired_raw/」）；
    有 error → **不歸檔**，印「驗證有 N 個 error，保留 non_labelled 檔以便重標」。

為什麼要 thread + queue
-----------------------
Tk 只有主執行緒能碰元件。抓網路、`subprocess.run()`（標注器會開到使用者關窗
為止）都會卡住事件迴圈，所以一律丟進 `threading.Thread`，結果用
`queue.Queue` 送回，主執行緒的 `after(80, _drain_queue)` 迴圈統一取出並更新
畫面。worker 只呼叫 `self._post()`（queue.put），不碰任何 Tk 物件。

`--selftest` 只建視窗、填欄位、destroy（不抓取、不開標注器），並在臨時目錄
造出四種列（raw＋進行中 / 已標注 / 只有候選 / 只有進度檔）印出狀態與去重結果，
給無頭環境的煙霧測試用；沒有顯示器時印 skip 並 exit 0。

可測邏輯（日期解析、區間交集、Treeview 摘要、窗口去重…）都在
`annotate_gui_logic.py`。
"""

from __future__ import annotations

import argparse
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

# `python <絕對路徑>/annotate_gui.py` 也要 import 得到同目錄的模組
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# 必須最早 import trendseg：它會把 conda env 的 BLAS DLL 路徑加進來，早於任何
# numpy / pandas 匯入；順序顛倒會讓行程無聲消失（見 trendseg/_env.py）。
import trendseg  # noqa: E402,F401
import pandas as pd  # noqa: E402

from trendseg import dataio  # noqa: E402
from trendseg import fetch as navfetch  # noqa: E402
from trendseg import window
from trendseg import navsource  # noqa: E402

import annotate_common as common  # noqa: E402
import annotate_gui_logic as logic  # noqa: E402

import tkinter as tk  # noqa: E402
from tkinter import messagebox, ttk  # noqa: E402

ROOT = dataio.PROJECT_ROOT

# 寫檔前把既有淨值檔備份到這裡（目錄不存在會建立；檔名沿用原檔名＋時間戳）
BACKUP_DIR = ROOT / "data" / ".tmp" / "backup_raw"

# 「刪除此窗口」＝搬到這裡（不是真的刪）：原始檔與候選檔分開存放，檔名加時間戳
DELETED_RAW_DIR = ROOT / "data" / ".tmp" / "deleted_raw"
DELETED_CANDIDATE_DIR = ROOT / "data" / ".tmp" / "deleted_candidate"
# 「進行中」列只搬進度檔到這裡（原始淨值與 labelled 都不動）
DELETED_IN_PROGRESS_DIR = ROOT / "data" / ".tmp" / "deleted_in_progress"

# 主執行緒每隔幾毫秒撈一次 worker 的訊息（Tk 的 after 單位是毫秒）
DRAIN_MS = 80

# 可疑段複核：清單 JSON（scripts/gt_conflicts.py 產生）與該腳本
REVIEW_JSON = ROOT / "data" / ".tmp" / "gt_conflicts.json"
REVIEW_SCRIPT = ROOT / "scripts" / "gt_conflicts.py"

# 寫檔欄序（與 dataio 讀檔契約、fetch.COLUMNS 一致）
CSV_COLUMNS = ("Date", "NAV", "DailyReturn")

# Treeview 欄位：一列一個窗口（與 logic.summarize_raw() 的 tuple 順序一致）
TREE_COLUMNS = (
    ("code", "代碼", 90, "w"),
    ("window", "窗口", 230, "w"),
    ("bars", "交易日數", 90, "e"),
    ("status", "標注狀態", 130, "w"),
)

# 一條流程的兩種模式：只寫檔 / 寫完檔再開標注器
MODE_FETCH = "fetch"
MODE_FETCH_LABEL = "fetch_label"


@dataclass(frozen=True)
class WindowRow:
    """清單的一列＝一個窗口（原始窗口 ∪ 進行中窗口，同一窗口只一列）。

    `raw_path` 有值＝`data/non_labelled/` 還有原始淨值（標注器開得起來）；
    `in_progress_path` 有值＝`data/in_progress/` 有按過 Ctrl+S 的半成品；
    兩者可以同時存在，此時仍只顯示一列，狀態以「進行中」優先。
    欄位與 `logic.merge_window_records()` 的輸出鍵一一對應。
    """

    fund: str
    start: date
    end: date
    raw_path: Path | None = None
    raw_days: int | None = None
    label_segments: int | None = None
    label_has_model: bool = False
    in_progress_path: Path | None = None
    in_progress_segments: int | None = None
    candidate_path: Path | None = None


# --------------------------------------------------------------------------- #
# 與抓取 / 寫檔有關的輔助函式（可在主執行緒或 worker 呼叫，皆不碰 Tk）
# --------------------------------------------------------------------------- #
def nav_pairs(frame) -> list[tuple[date, float]]:
    """把淨值表抽成 `[(日期, NAV)]`（升序、去重、去掉非正值）。

    接受兩種形狀：index 是 Date 的（`fetch_cumulative_nav()`）或含 `Date` 欄的
    （`fetch_range()` / `clip_range()`）。實作在 `trendseg.navsource.nav_pairs`
    （與交易所抓取共用同一套語義）。
    """
    return navsource.nav_pairs(frame)


def clip_pairs(source, start: date | None, end: date | None) -> list[tuple[date, float]]:
    """回 `[start, end]`（兩端含當日）內的所有交易日，升序；沒有就空 list。

    `source` 可以是 fetch 的 DataFrame，也可以是已抽好的 `[(日期, NAV)]`。
    優先走 `fetch.clip_range()`；它不存在、形狀不合或把不足 2 筆的交集裁成空表時，
    退回本地裁切——本地裁切能說出「實際只有 1 筆」，日誌訊息才不會誤導。
    「不足 2 筆要不要改區間」是介面的商業判斷，留給呼叫端。
    """
    rows = nav_pairs(source)
    clip = getattr(navfetch, "clip_range", None)
    if rows and not isinstance(source, list) and callable(clip):
        try:
            clipped = nav_pairs(clip(source, start, end))
        except Exception:  # noqa: BLE001 - 簽名 / 形狀不合就自己裁
            clipped = []
        if len(clipped) >= 2:
            rows = clipped
    return [
        (day, value)
        for day, value in rows
        if (start is None or day >= start) and (end is None or day <= end)
    ]


def build_csv_frame(pairs: list[tuple[date, float]]) -> pd.DataFrame:
    """`[(日期, NAV)]` → 可直接餵給 `fetch.write_nav_csv()` 的 3 欄表。

    `DailyReturn` 一定重算：裁切後第一列沒有前一日可算，填空字串（與既有 raw
    檔一致），不能沿用全歷史算好的報酬。
    """
    nav = pd.Series([value for _, value in pairs], dtype="float64")
    returns = (nav.pct_change() * 100.0).round(4)
    ret_text = returns.astype(object).where(returns.notna(), "")
    if len(ret_text):
        ret_text.iloc[0] = ""
    frame = pd.DataFrame(
        {
            "Date": [day.strftime("%Y-%m-%d") for day, _ in pairs],
            "NAV": nav.round(4).to_numpy(),
            "DailyReturn": ret_text.to_numpy(),
        }
    )
    return frame[list(CSV_COLUMNS)]


def fetch_full_nav(fund: str, *, refresh: bool = False) -> tuple[list[tuple[date, float]], str]:
    """取該檔全歷史，回 `(pairs, 來源說明)`。

    個股／指數（`[assets].stocks`、`SH000001`、`AAPL`）走 `stockfetch`（騰訊／
    Yahoo），其餘走東財累計淨值；分流與快取邏輯都在 `trendseg.navsource.full_nav`。
    兩條路都不裁切，區間交給 `clip_pairs()`。
    """
    return navsource.full_nav(fund, refresh=refresh)


def backup_path(path: Path) -> Path | None:
    """把某個既有淨值檔複製到 `data/.tmp/backup_raw/<原檔名>_<YYYYmmdd_HHMMSS>.csv`。

    實作在 `annotate_common.backup_raw_file()`，與 CLI 共用；`BACKUP_DIR` 仍由
    本模組提供，測試可以照舊覆寫它。
    """
    return common.backup_raw_file(path, BACKUP_DIR)


def labeler_cmd(fund: str, start: date, end: date) -> list[str]:
    """開啟標注器的命令（窗口＝這個 non_labelled 檔的實際首尾交易日）。

    `--source auto`：載入優先序 labelled → in_progress → candidates → 空白均分，
    所以「進行中」的窗口雙擊後會接續原本的進度。
    """
    return common.python_cmd(
        common.LABELER,
        "--source",
        "auto",
        "--fund",
        fund,
        "--start",
        start.isoformat(),
        "--end",
        end.isoformat(),
    )


def validate_cmd(label_path: Path | str, start: date, end: date) -> list[str]:
    """驗證標注檔的命令（窗口與標注時相同，基準才一致）。"""
    return common.python_cmd(
        common.VALIDATE,
        str(label_path),
        "--start",
        start.isoformat(),
        "--end",
        end.isoformat(),
    )


def _looks_like_error(line: str) -> bool:
    """validate 輸出的一行是不是 error（用來決定日誌顏色）。"""
    text = line.lower()
    return "error" in text or "錯誤" in line


# --------------------------------------------------------------------------- #
# 主視窗
# --------------------------------------------------------------------------- #
class AnnotateApp:
    """啟動窗本體：表單 + 窗口清單 + 日誌 + 狀態列。

    執行緒規則（重要）：
    * 只有主執行緒碰 Tk 元件；
    * worker 只做 I/O / 子進程，結果一律 `self._post(...)` 丟進 queue；
    * 主執行緒用 `after(DRAIN_MS, _drain_queue)` 週期性取出並更新畫面。
    """

    def __init__(self, root: tk.Misc) -> None:
        self.root = root
        self.cfg = dataio.load_config()
        self.queue: queue.Queue = queue.Queue()
        self.busy = False
        self._closing = False
        self._child_running = False
        self._child_lock = threading.Lock()
        self._buttons: list[ttk.Button] = []

        # 目前這條流程的參數（worker 之間傳遞用；只有主執行緒寫）
        self._job: dict = {}
        # Treeview iid → WindowRow（一列一個窗口：原始 ∪ 進行中）
        self._rows: dict[str, object] = {}

        self.var_fund = tk.StringVar()
        self.var_start = tk.StringVar(value=str(window.DEFAULT_START))
        self.var_end = tk.StringVar(value=date.today().isoformat())
        self.var_refresh = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="就緒")

        self._build_ui()
        self.refresh_tree()
        self.log(
            "啟動完成。「只抓取」只補資料；「抓取並標注」抓完直接開標注器；"
            "雙擊清單任一列＝直接開該窗口的標注器。"
        )
        self.var_status.set(self._ready_text())
        self.root.after(DRAIN_MS, self._drain_queue)

    # -- 介面 ------------------------------------------------------------- #
    def _build_ui(self) -> None:
        self.root.title("趨勢標注入口")
        self.root.geometry("780x560")
        self.root.minsize(700, 500)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=3)
        self.root.rowconfigure(2, weight=2)

        # 1. 表單
        form = ttk.LabelFrame(self.root, text=" 基金與區間 ")
        form.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        form.columnconfigure(3, weight=1)

        ttk.Label(form, text="基金代碼").grid(row=0, column=0, sticky="w", padx=8, pady=4)
        self.combo_fund = ttk.Combobox(form, textvariable=self.var_fund, width=18)
        self.combo_fund.grid(row=0, column=1, columnspan=3, sticky="w", padx=8, pady=4)
        self.combo_fund.bind("<<ComboboxSelected>>", self._on_pick_fund)

        ttk.Label(form, text="開始日期").grid(row=1, column=0, sticky="w", padx=8, pady=4)
        self.entry_start = ttk.Entry(form, textvariable=self.var_start, width=14)
        self.entry_start.grid(row=1, column=1, sticky="w", padx=8, pady=4)

        ttk.Label(form, text="結束日期").grid(row=1, column=2, sticky="w", padx=8, pady=4)
        self.entry_end = ttk.Entry(form, textvariable=self.var_end, width=14)
        self.entry_end.grid(row=1, column=3, sticky="w", padx=8, pady=4)

        ttk.Label(form, text="快選").grid(row=2, column=0, sticky="w", padx=8, pady=(0, 6))
        quick = ttk.Frame(form)
        quick.grid(row=2, column=1, columnspan=3, sticky="w", padx=8, pady=(0, 6))
        for kind in logic.QUICK_KINDS:
            ttk.Button(
                quick, text=kind, width=8, command=lambda k=kind: self._apply_quick(k)
            ).pack(side="left", padx=(0, 6))

        actions = ttk.Frame(form)
        actions.grid(row=3, column=0, columnspan=4, sticky="w", padx=8, pady=(2, 8))

        # 勾選框放在按鈕列最左：勾了＝抓取時忽略快取
        self.chk_refresh = ttk.Checkbutton(
            actions, text=logic.FORCE_REFRESH_LABEL, variable=self.var_refresh
        )
        self.chk_refresh.pack(side="left", padx=(0, 14))

        def _add_button(text: str, command, side: str = "left") -> ttk.Button:
            btn = ttk.Button(actions, text=text, command=command, width=12)
            btn.pack(side=side, padx=(0, 6))
            self._buttons.append(btn)
            return btn

        # 按鈕順序與 logic.ACTION_BUTTONS 一致
        self.btn_fetch = _add_button("只抓取", lambda: self._begin(MODE_FETCH))
        self.btn_fetch_label = _add_button(
            "抓取並標注", lambda: self._begin(MODE_FETCH_LABEL)
        )
        # 可疑段複核：列出段內越界 >5% 的 up/down 段，逐一開標注器看（不改標註）
        self.btn_conflicts = _add_button("複核可疑段", self._on_review_conflicts)
        self.btn_exit = _add_button("離開", self._on_close, side="right")

        # 2. 窗口清單（一列一個窗口：原始窗口 ∪ 進行中窗口）
        mid = ttk.LabelFrame(self.root, text=" 現有窗口（原始＋進行中） ")
        mid.grid(row=1, column=0, sticky="nsew", padx=10, pady=6)
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(0, weight=1)

        self.tree = ttk.Treeview(
            mid,
            columns=[col for col, *_ in TREE_COLUMNS],
            show="headings",
            height=7,
            selectmode="browse",
        )
        for col, heading, width, anchor in TREE_COLUMNS:
            self.tree.heading(col, text=heading)
            self.tree.column(col, width=width, anchor=anchor, stretch=(col == "window"))
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=6)
        tree_sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_sb.set)
        tree_sb.grid(row=0, column=1, sticky="ns", padx=(0, 6), pady=6)
        self.tree.bind("<Double-1>", self._on_tree_activate)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_delete_button())
        self.tree.bind("<Delete>", self._on_tree_delete)

        # 清單下方：刪除選取的窗口（沒有選取列時 disabled）
        listed = ttk.Frame(mid)
        listed.grid(row=1, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 6))
        self.btn_delete = ttk.Button(
            listed,
            text=logic.DELETE_BUTTON,
            command=self._delete_selected,
            width=12,
            state="disabled",
        )
        self.btn_delete.pack(side="left")
        self._buttons.append(self.btn_delete)
        ttk.Label(
            listed,
            text=(
                "（選取一列後按 Delete 也可刪除；雙擊開標注器；"
                f"{logic.IN_PROGRESS_HINT}）"
            ),
        ).pack(side="left", padx=(8, 0))

        # 3. 日誌
        bottom = ttk.LabelFrame(self.root, text=" 執行日誌 ")
        bottom.grid(row=2, column=0, sticky="nsew", padx=10, pady=6)
        bottom.columnconfigure(0, weight=1)
        bottom.rowconfigure(0, weight=1)

        self.text_log = tk.Text(
            bottom,
            height=8,
            wrap="word",
            state="disabled",
            relief="solid",
            borderwidth=1,
        )
        self.text_log.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=6)
        log_sb = ttk.Scrollbar(bottom, orient="vertical", command=self.text_log.yview)
        self.text_log.configure(yscrollcommand=log_sb.set)
        log_sb.grid(row=0, column=1, sticky="ns", padx=(0, 6), pady=6)
        self.text_log.tag_configure("error", foreground="#b00020")
        self.text_log.tag_configure("warn", foreground="#a15c00")
        self.text_log.tag_configure("ok", foreground="#0a7d24")

        # 4. 狀態列
        ttk.Label(
            self.root, textvariable=self.var_status, relief="sunken", anchor="w", padding=(8, 3)
        ).grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 8))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Return>", lambda _e: self._begin(MODE_FETCH_LABEL))

    # -- 日誌 / 狀態 ------------------------------------------------------- #
    def log(self, msg, level: str = "info") -> None:
        """主執行緒寫一行日誌（帶 HH:MM:SS）；level 決定顏色。"""
        tag = {"error": "error", "warn": "warn", "ok": "ok"}.get(level, "info")
        line = logic.fmt_log_line(datetime.now(), msg)
        self.text_log.configure(state="normal")
        self.text_log.insert("end", line + "\n", tag)
        self.text_log.see("end")
        self.text_log.configure(state="disabled")

    def _set_status(self, text: str) -> None:
        self.var_status.set(text)

    def _post(self, *item) -> None:
        """任何執行緒都可呼叫：把訊息／結果排進 queue，等主執行緒撈。"""
        self.queue.put(item)

    def _drain_queue(self) -> None:
        """主執行緒：把 worker 送來的訊息全部取出並更新畫面，然後排下一次。"""
        if self._closing:
            return
        try:
            while True:
                item = self.queue.get_nowait()
                try:
                    self._dispatch(item)
                except Exception:  # noqa: BLE001 - 單一訊息壞掉不該停掉輪詢
                    self.log(f"處理背景訊息失敗：{traceback.format_exc(limit=2)}", "error")
        except queue.Empty:
            pass
        if not self._closing:
            self.root.after(DRAIN_MS, self._drain_queue)

    def _dispatch(self, item) -> None:
        """依 worker 送來的標籤分派到對應處理函式。"""
        kind = item[0]
        if kind == "log":
            _, level, message = item
            self.log(message, level)
        elif kind == "status":
            self._set_status(item[1])
        elif kind == "fetched":
            self._on_fetched(item[1])
        elif kind == "written":
            self._on_written(item[1])
        elif kind == "label_done":
            self._on_label_done(item[1])
        elif kind == "review_done":
            self._on_review_done(item[1])
        elif kind == "validate_done":
            self._on_validate_done(item[1])
        elif kind == "failed":
            self._finish("就緒（上次動作失敗，詳見日誌）")
        elif kind == "finish":
            self._finish()

    def _set_busy(self, busy: bool) -> None:
        """執行中禁用按鈕與勾選框，避免同時跑兩條流程或中途改設定。"""
        self.busy = busy
        state = "disabled" if busy else "normal"
        for widget in (*self._buttons, self.chk_refresh):
            widget.configure(state=state)
        # 刪除鈕多一層條件：沒有選取列也要 disabled（放開忙碌後由這裡校正）
        self._sync_delete_button()

    def _finish(self, status: str = "就緒") -> None:
        """一條流程結束（不論成敗）都走這裡：放開按鈕、回到就緒。"""
        self._set_busy(False)
        self._set_status(status)

    # -- 清單 ------------------------------------------------------------- #
    def refresh_tree(self) -> None:
        """重讀「原始窗口 ∪ 進行中窗口」，重建 Treeview 與代碼下拉選項。

        同一 `(基金, 起, 迄)` 兩邊都有檔時只插一列（`logic.merge_window_records`
        去重）；只有 `data/in_progress/` 有檔、原始淨值已缺失的窗口也會列出來，
        但狀態會加註「原始淨值已缺失」，雙擊時不開標注器。
        """
        try:
            raw_entries = dataio.list_raw_entries(self.cfg)
        except OSError as exc:
            self.log(f"讀取 data/non_labelled 失敗：{type(exc).__name__}: {exc}", "error")
            raw_entries = []
        try:
            progress_entries = dataio.list_in_progress_entries(self.cfg)
        except OSError as exc:
            self.log(f"讀取 data/in_progress 失敗：{type(exc).__name__}: {exc}", "error")
            progress_entries = []

        # 一窗口一筆來源記錄：raw 與 in_progress 各自補值，重複的鍵留給 merge 去重
        records: dict[tuple[str, str, str], dict] = {}

        def _record(fund, start, end) -> dict:
            key = logic.row_key(fund, start, end)
            data = records.get(key)
            if data is None:
                data = logic.blank_record(fund, start, end)
                records[key] = data
            return data

        for raw in raw_entries:
            data = _record(raw.fund, raw.start, raw.end)
            data["raw_path"] = raw.path
            data["raw_days"] = raw.days
        for progress in progress_entries:
            data = _record(progress.fund, progress.start, progress.end)
            data["in_progress_path"] = progress.path
            data["in_progress_segments"] = progress.days

        for data in records.values():
            # labelled 段數 / 是否仍含 model 列 / 候選檔：每一列都要顯示，掃一次就好
            data["label_segments"] = self._label_segments(data)
            data["label_has_model"] = self._label_has_model(data)
            candidate = dataio.candidate_path_for(
                data["fund"], data["start"], data["end"], cfg=self.cfg
            )
            data["candidate_path"] = candidate if candidate.is_file() else None

        rows = logic.merge_window_records(records.values())
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._rows = {}
        for row in rows:
            entry = WindowRow(**row)
            iid = self.tree.insert("", "end", values=self._entry_row(entry))
            self._rows[iid] = entry
        funds = sorted({entry.fund for entry in self._rows.values()})
        try:
            self.combo_fund.configure(values=["", *funds])
        except tk.TclError:  # 視窗已 destroy（收尾階段）
            pass
        self._sync_delete_button()

    def _entry_row(self, entry) -> tuple[str, str, str, str]:
        """單一窗口的 Treeview 一列（代碼 / 窗口 / 交易日數 / 標注狀態）。

        `entry` 是 `WindowRow`；狀態優先序與「原始淨值已缺失」的加註都在
        `logic.row_status()`，這裡只負責把欄位湊齊。
        """
        segments = entry.label_segments
        if segments is None:
            # 收集時讀不到（壞檔／剛好被改）→ 現讀一次，仍讀不到就顯示未標注
            segments = self._label_segments(entry)
        info = {
            "fund": entry.fund,
            "first": entry.start,
            "last": entry.end,
            "bars": logic.row_days_text(entry),
            "status": logic.row_status(
                {
                    "label_segments": segments,
                    "label_has_model": entry.label_has_model,
                    "raw_path": entry.raw_path,
                    "in_progress_path": entry.in_progress_path,
                    "in_progress_segments": entry.in_progress_segments,
                    "candidate_path": entry.candidate_path,
                }
            ),
        }
        return logic.summarize_raw([info])[0]

    @staticmethod
    def _row_field(entry, name):
        """`WindowRow` 或 dict 都取得到欄位（`_collect_records()` 傳的是 dict）。"""
        if isinstance(entry, dict):
            return entry.get(name)
        return getattr(entry, name, None)

    def _label_segments(self, entry) -> int | None:
        """該窗口的已標注段數＝`data/labelled/<同窗口>.csv` 的列數。

        沒有標注檔回 0（＝未標注）；檔案壞掉回 None（顯示未標注，不讓清單爆掉）。
        解析在 `annotate_common.label_segment_count()`，CLI 用的是同一份。
        """
        path = dataio.label_path_for(
            self._row_field(entry, "fund"),
            self._row_field(entry, "start"),
            self._row_field(entry, "end"),
            cfg=self.cfg,
        )
        return common.label_segment_count(path)

    def _label_has_model(self, entry) -> bool:
        """labelled 檔是否仍含 `source="model"` 的列（＝已開啟、還沒審完）。

        判定在 `annotate_common.label_has_model()`：與 CLI `--list` 的審核狀態
        共用同一份 predicate，壞檔一律回 False（段數會是 None，仍不算審核過）。
        """
        path = dataio.label_path_for(
            self._row_field(entry, "fund"),
            self._row_field(entry, "start"),
            self._row_field(entry, "end"),
            cfg=self.cfg,
        )
        return common.label_has_model(path)

    def _ready_text(self, prefix: str = "就緒") -> str:
        """底部狀態列：`就緒（N 個窗口，進行中 M）`。"""
        return logic.status_bar(self._rows.values(), prefix)

    def _raw_span(self, fund: str) -> tuple[date, date] | None:
        """該檔最新窗口的實際首尾（date, date）；沒有檔或讀不到回 None。"""
        if not fund:
            return None
        entry = dataio.find_entry(fund, cfg=self.cfg)
        if entry is None:
            return None
        return entry.start, entry.end

    def _on_tree_activate(self, _event=None) -> None:
        """雙擊清單某一列＝直接開**該窗口**的標注器（不需要先抓取）。

        只有 in_progress 進度檔、原始淨值已缺失的列不開標注器（開了也沒資料可
        標注）：只印一行日誌，請使用者先重新抓取。
        """
        if self.busy:
            return
        selection = self.tree.selection()
        if not selection:
            return
        entry = self._rows.get(selection[0])
        if entry is None:
            return
        if not logic.row_has_raw(entry):
            message = logic.missing_raw_log(entry.fund, entry.start, entry.end)
            self.log(message, "warn")
            self._set_status(
                f"{entry.fund} {logic.window_text(entry.start, entry.end)}：缺原始淨值，略過"
            )
            return
        # 該列自帶窗口，但一樣走 label_window()：有實際區間就以它為準，
        # 這樣「雙擊」與「表單送抓取」決定窗口的規則永遠只有一份。
        window_days = logic.label_window(
            (entry.start, entry.end), self.var_start.get(), self.var_end.get()
        )
        self.var_fund.set(entry.fund)
        self.var_start.set(window_days[0].isoformat())
        self.var_end.set(window_days[1].isoformat())
        self.log(logic.double_click_log(entry.fund, window_days), "ok")
        self._set_busy(True)
        self._set_status("標注器執行中（關閉後會自動驗證）")
        self._launch_labeler(entry.fund, window_days[0], window_days[1])

    # -- 動作：刪除選取的窗口 --------------------------------------------- #
    def _sync_delete_button(self) -> None:
        """有選取列才啟用「刪除此窗口」；忙碌中一律 disabled。"""
        button = getattr(self, "btn_delete", None)
        if button is None:
            return
        try:
            selected = bool(self.tree.selection())
            button.configure(state="normal" if selected and not self.busy else "disabled")
        except tk.TclError:  # 視窗已 destroy（收尾階段）
            pass

    def _selected_entry(self):
        """Treeview 目前選取列對應的窗口（`WindowRow`）；沒有選取＝None。"""
        selection = self.tree.selection()
        if not selection:
            return None
        return self._rows.get(selection[0])

    def _on_tree_delete(self, _event=None):
        """清單按 Delete：與按鈕同一條流程（一樣有確認框）。"""
        self._delete_selected()
        return "break"

    def _delete_selected(self) -> None:
        """確認 → 搬走檔案 → 刷新清單。

        一般列：搬 `data/non_labelled/` 的原始檔（與候選檔）；**絕不碰** `data/labelled/`。
        進行中列（清單狀態顯示「進行中」）：只搬 `data/in_progress/` 的進度檔到
        `data/.tmp/deleted_in_progress/`，原始淨值與 labelled 一律不動。
        """
        if self.busy:
            return
        entry = self._selected_entry()
        if entry is None:
            return
        where = logic.window_text(entry.start, entry.end)

        # 進行中列：只刪進度檔，raw 與 labelled 都不動
        if logic.is_in_progress_row(entry):
            # 預設焦點在「否」：誤按 Enter 不會刪檔
            if not messagebox.askyesno(
                logic.DELETE_TITLE,
                logic.describe_delete_in_progress(entry),
                default=messagebox.NO,
            ):
                self.log(f"已取消刪除 {entry.fund} {where} 的進行中進度")
                self._set_status(self._ready_text())
                return
            progress_path = Path(entry.in_progress_path)
            self.log(f"刪除進行中進度 {entry.fund} {where}：{progress_path}")
            self._set_busy(True)
            self._set_status(f"刪除 {entry.fund} {where} 的進行中進度 ...")
            try:
                progress = logic.delete_in_progress_file(
                    progress_path, datetime.now(), backup_root=DELETED_IN_PROGRESS_DIR
                )
            except OSError as exc:  # 權限／目錄問題：回報但不要讓視窗炸掉
                self.log(f"刪除失敗：{type(exc).__name__}: {exc}", "error")
                self._finish("就緒（刪除失敗，詳見日誌）")
                return
            for message in progress["messages"]:
                self.log(message, "warn" if progress["in_progress_missing"] else "ok")
            # 只有進度檔被搬走；原始淨值與 labelled 從頭到尾沒被碰過
            self.refresh_tree()
            if progress["in_progress_missing"]:
                self._finish("就緒（進度檔已不存在）")
            else:
                self._finish(self._ready_text())
            return

        # 一般列：搬原始檔（與候選檔）
        if not messagebox.askyesno(
            logic.DELETE_TITLE, logic.describe_delete(entry), default=messagebox.NO
        ):
            self.log(f"已取消刪除 {entry.fund} {where}")
            self._set_status(self._ready_text())
            return

        raw_path = Path(entry.raw_path)
        candidate_path = dataio.candidate_path_for(
            entry.fund, entry.start, entry.end, cfg=self.cfg
        )
        label_path = dataio.label_path_for(entry.fund, entry.start, entry.end, cfg=self.cfg)
        self.log(f"刪除窗口 {entry.fund} {where}：{raw_path}")
        self._set_busy(True)
        self._set_status(f"刪除 {entry.fund} {where} ...")
        try:
            result = logic.delete_raw_files(
                raw_path,
                candidate_path,
                datetime.now(),
                backup_root=DELETED_RAW_DIR,
                candidate_backup_root=DELETED_CANDIDATE_DIR,
            )
        except OSError as exc:  # 權限／目錄問題：回報但不要讓視窗炸掉
            self.log(f"刪除失敗：{type(exc).__name__}: {exc}", "error")
            self._finish("就緒（刪除失敗，詳見日誌）")
            return
        for message in result["messages"]:
            self.log(message, "warn" if result["raw_missing"] else "ok")
        if label_path.exists():
            # 標注檔存在只提醒；檔案本身不搬不動
            self.log(logic.labelled_warning(label_path.name), "warn")
        self.refresh_tree()
        if result["raw_missing"]:
            self._finish(f"就緒（原始檔已不存在；{len(self._rows)} 個窗口）")
        else:
            self._finish(self._ready_text())

    def _on_pick_fund(self, _event=None) -> None:
        """選定基金後把該檔實際區間印到日誌（不改使用者已填的日期）。"""
        fund = self.var_fund.get().strip()
        if not fund:
            return
        span = self._raw_span(fund)
        if span is None:
            self.log(f"選定 {fund}：data/non_labelled 尚無該檔淨值，會從網路抓取。")
            return
        self.log(f"選定 {fund}：最新窗口 {span[0].isoformat()}..{span[1].isoformat()}")

    # -- 快選 ------------------------------------------------------------- #
    def _apply_quick(self, kind: str) -> None:
        """近1年 / 近3年 / 資料起點：直接改兩個日期欄。"""
        if self.busy:
            return
        fund = self.var_fund.get().strip()
        first = None
        if fund:
            span = self._raw_span(fund)
            first = None if span is None else span[0]
        try:
            start, end = logic.quick_dates(kind, date.today(), first)
        except ValueError as exc:
            self.log(str(exc), "error")
            return
        self.var_start.set(start)
        self.var_end.set(end)
        self.log(f"快選「{kind}」：{start}..{end}")
        self._set_status(f"區間 {start}..{end}")

    # -- 動作：抓取（＋標注） --------------------------------------------- #
    def _form_input(self) -> tuple[str, tuple[date, date]] | None:
        """驗證表單；有問題就提示並回 None。成功回 `(代碼, (起, 迄))`。"""
        fund = self.var_fund.get().strip()
        if not fund:
            messagebox.showwarning("缺少代碼", "請先輸入或選擇基金／指數／股票代碼。")
            self.log("未輸入代碼。", "error")
            return None
        try:  # 正規化（US.AAPL → AAPL、sh600519 → SH600519）；形狀不合就擋
            fund = navsource.canonical_code(fund)
        except Exception as exc:  # noqa: BLE001 - FetchError：格式不合
            messagebox.showwarning("代碼格式", str(exc))
            self.log(f"代碼格式不對：{exc}", "error")
            return None
        if not common.is_valid_fund_code(fund):
            messagebox.showwarning(
                "代碼格式",
                f"代碼需為純數字、SH000001 這類指數碼或美股 ticker：{fund!r}",
            )
            self.log(f"代碼格式不對：{fund!r}", "error")
            return None
        try:
            window_days = logic.parse_window(self.var_start.get(), self.var_end.get())
        except ValueError as exc:
            messagebox.showwarning("日期格式", str(exc))
            self.log(str(exc), "error")
            return None
        # 正規化回欄位：使用者打「2024-1-1」也被 parse_day 擋掉，這裡只補空白預設值
        self.var_start.set(window_days[0].isoformat())
        self.var_end.set(window_days[1].isoformat())
        return fund, window_days

    def _begin(self, mode: str = MODE_FETCH_LABEL) -> None:
        """按下「只抓取」或「抓取並標注」：驗證 → 開 worker 抓全歷史。"""
        if self.busy:
            return
        form = self._form_input()
        if form is None:
            return
        fund, (start, end) = form
        refresh = bool(self.var_refresh.get())
        self._job = {"fund": fund, "requested": (start, end), "refresh": refresh, "mode": mode}
        self._set_busy(True)
        self._set_status(f"抓取 {fund} 歷史資料 ...")
        label = "只抓取" if mode == MODE_FETCH else "抓取並標注"
        self.log(f"[{label}] {fund}，請求區間 {start.isoformat()}..{end.isoformat()}", "ok")
        if refresh:
            self.log("已忽略快取，重新抓取", "warn")
        threading.Thread(
            target=self._worker_fetch,
            args=(fund, refresh),
            name="fetch-nav",
            daemon=True,
        ).start()

    def _worker_fetch(self, fund: str, refresh: bool = False) -> None:
        """worker：抓全歷史（不裁切；`refresh=True` 時無視快取重抓）。"""
        self._post("log", "info", "正在抓取歷史資料（全歷史），請稍候 ...")
        try:
            pairs, note = fetch_full_nav(fund, refresh=refresh)
        except Exception as exc:  # noqa: BLE001 - FetchError 或任何來源例外
            self._post("log", "error", f"抓取失敗：{type(exc).__name__}: {exc}")
            self._post("failed")
            return
        first, last = pairs[0][0], pairs[-1][0]
        source = f"，來源 {note}" if note else ""
        self._post(
            "log",
            "info",
            f"該檔實際區間 {first.isoformat()}..{last.isoformat()}"
            f"（{len(pairs)} 筆{source}）",
        )
        self._post(
            "fetched",
            {"fund": fund, "pairs": pairs, "actual": (first, last)},
        )

    def _on_fetched(self, payload: dict) -> None:
        """主執行緒：算交集 → 交集不足 2 筆就問；夠就丟去寫檔。"""
        fund = payload["fund"]
        pairs = payload["pairs"]
        actual = payload["actual"]
        requested = self._job.get("requested") or (actual[0], actual[1])
        req_text = f"{requested[0].isoformat()}..{requested[1].isoformat()}"
        act_text = f"{actual[0].isoformat()}..{actual[1].isoformat()}"
        self.log(f"請求區間 {req_text}")

        lo, hi, adjusted = logic.pick_range(requested, actual)
        if lo is None or hi is None:
            # 交集空：對話框說明實際區間；日誌只留一行結論（不重複「沒有交集」）
            if not self._ask_use_actual(fund, actual):
                self.log(f"{fund}：請求 {req_text} 與資料 {act_text} 無交集，已取消", "warn")
                self._finish("就緒（已取消）")
                return
            lo, hi = actual
            self.log(
                f"{fund}：請求 {req_text} 與資料 {act_text} 無交集，已改用實際區間",
                "warn",
            )
        elif adjusted:
            self.log(
                f"請求區間超出資料範圍，已夾到 {lo.isoformat()}..{hi.isoformat()}", "warn"
            )

        clipped = clip_pairs(pairs, lo, hi)
        if len(clipped) < 2:
            self.log(
                f"{fund}：請求 {lo.isoformat()}..{hi.isoformat()} 內只有 "
                f"{len(clipped)} 筆（至少需 2 筆）",
                "error",
            )
            if not self._ask_use_actual(fund, actual):
                self.log("已取消（未改用實際區間）。", "warn")
                self._finish("就緒（已取消）")
                return
            lo, hi = actual
            clipped = clip_pairs(pairs, lo, hi)
            if len(clipped) < 2:
                self.log(f"{fund}：可用資料不足 2 筆，無法標注", "error")
                self._finish("就緒（資料不足）")
                return
            self.log(f"{fund}：已改用實際區間 {act_text}", "warn")

        self._start_write(fund, clipped, lo, hi)

    def _ask_use_actual(self, fund: str, actual: tuple[date, date]) -> bool:
        """問「改用該檔實際區間嗎？」（主執行緒才能跳對話框）。"""
        return bool(
            messagebox.askyesno(
                "區間不足",
                f"基金 {fund} 的可標注區間是\n"
                f"{actual[0].isoformat()}..{actual[1].isoformat()}\n\n"
                "要用這個實際區間繼續嗎？",
            )
        )

    def _start_write(
        self, fund: str, clipped: list[tuple[date, float]], lo: date, hi: date
    ) -> None:
        """備份 → 寫檔，交給 worker（寫檔也走背景，避免大檔卡畫面）。"""
        self._job.update({"fund": fund, "start": lo, "end": hi})
        self._set_status(f"寫入 {fund} {lo.isoformat()}..{hi.isoformat()} ...")
        threading.Thread(
            target=self._worker_write,
            args=(fund, clipped, lo, hi),
            name="write-nav",
            daemon=True,
        ).start()

    def _worker_write(
        self, fund: str, clipped: list[tuple[date, float]], lo: date, hi: date
    ) -> None:
        """worker：備份同名舊檔 → 寫 `<code>_<起>_<迄>.csv`（一檔一窗口一個檔）。"""
        target = dataio.get_raw_dir(self.cfg) / dataio.raw_filename(fund, lo, hi)
        try:
            backup = backup_path(target)
        except OSError as exc:
            self._post("log", "error", f"備份既有檔失敗：{exc}")
            self._post("failed")
            return
        if backup is not None:
            self._post("log", "info", f"已備份既有檔 → {backup}")
        else:
            self._post("log", "info", "沒有同名舊檔，不需備份")

        try:
            frame = build_csv_frame(clipped)
            path = navfetch.write_nav_csv(frame, target)
        except Exception as exc:  # noqa: BLE001 - 寫檔失敗一律回報，不留半個檔
            self._post("log", "error", f"寫入失敗：{type(exc).__name__}: {exc}")
            self._post("failed")
            return

        self._post("log", "ok", logic.written_log(path, len(clipped), lo, hi))
        self._post(
            "written",
            {
                "fund": fund,
                "start": lo,
                "end": hi,
                "path": str(path),
                "mode": self._job.get("mode", MODE_FETCH_LABEL),
            },
        )

    def _on_written(self, payload: dict) -> None:
        """主執行緒：刷新清單；「抓取並標注」才接著開標注器。"""
        self.refresh_tree()
        self._set_status(self._ready_text())
        if payload.get("mode") == MODE_FETCH:
            # 只抓取：到此為止，不開標注器
            self.log("只抓取完成（未開啟標注器）。", "ok")
            self._finish(self._ready_text())
            return
        self._launch_labeler(payload["fund"], payload["start"], payload["end"])

    # -- 動作：標注器 / 驗證 ----------------------------------------------- #
    def _on_review_conflicts(self) -> None:
        """掃描可疑 GT 段並開標注器複核下一筆（第一次先掃描，之後沿用清單）。"""
        if getattr(self, "busy", False):
            self.log("目前有動作在跑，稍後再按。", "warn")
            return
        index = int(getattr(self, "_review_index", 0)) + 1
        cmd = common.python_cmd(
            REVIEW_SCRIPT,
            "--out",
            str(REVIEW_JSON),
            "--mode",
            "leak",
            "--min-overshoot",
            "0.05",
            "--open",
            str(index),
        )
        if index > 1:
            cmd.append("--no-scan")
        self._set_busy(True)
        self._set_status(f"掃描可疑段（段內越界 >5%），開啟第 {index} 筆 ...")
        self.log(f"複核可疑段：{' '.join(cmd)}")
        threading.Thread(
            target=self._worker_review, args=(cmd,), name="review", daemon=True
        ).start()

    def _worker_review(self, cmd: list[str]) -> None:
        """worker：跑 gt_conflicts（掃描＋開標注器會停到使用者關窗）。"""
        rc: int | None = None
        try:
            rc = subprocess.run(cmd, cwd=ROOT).returncode
        except OSError as exc:
            self._post("log", "error", f"無法開啟矛盾複核：{type(exc).__name__}: {exc}")
        self._post("review_done", {"rc": rc})

    def _on_review_done(self, payload: dict) -> None:
        """主執行緒：更新「已看到第幾筆」與狀態列。"""
        self._set_busy(False)
        total = 0
        try:
            from trendseg.conflicts import load_conflicts

            total = len(load_conflicts(REVIEW_JSON).get("conflicts", []))
        except Exception:  # noqa: BLE001 - 清單缺失只影響提示
            total = 0
        if total == 0:
            self._review_index = 0
            self._set_status("可疑段：0 段（沒有需要複核的段）")
            self.log("可疑段掃描完成：0 段。")
            return
        idx = min(int(getattr(self, "_review_index", 0)) + 1, total)
        self._review_index = idx
        self._set_status(
            f"可疑段：已開第 {idx}/{total} 筆（再按「複核可疑段」看下一筆）"
        )
        self.log(f"可疑段清單共 {total} 段；目前第 {idx} 筆。")

    def _launch_labeler(self, fund: str, start: date, end: date) -> None:
        """開標注器（背景執行，關窗前不卡主視窗）。"""
        cmd = labeler_cmd(fund, start, end)
        self._job.update({"fund": fund, "start": start, "end": end})
        self._set_status("標注器執行中（關閉標注視窗後會自動驗證）")
        self.log(f"開啟標注器：{' '.join(cmd)}")
        threading.Thread(
            target=self._worker_label,
            args=(cmd, fund, start, end),
            name="labeler",
            daemon=True,
        ).start()

    def _worker_label(
        self, cmd: list[str], fund: str, start: date, end: date
    ) -> None:
        """worker：跑標注器（`subprocess.run` 會停到使用者關窗），再回報 exit code。"""
        with self._child_lock:
            self._child_running = True
        self._post("log", "info", "標注器已開啟，請在標注視窗完成後關閉。")
        rc: int | None = None
        try:
            rc = subprocess.run(cmd, cwd=ROOT).returncode
        except OSError as exc:
            self._post("log", "error", f"無法開啟標注器：{type(exc).__name__}: {exc}")
        finally:
            with self._child_lock:
                self._child_running = False
        self._post(
            "label_done",
            {"rc": rc, "fund": fund, "start": start, "end": end},
        )

    def _on_label_done(self, payload: dict) -> None:
        """主執行緒：標注器關閉後接著驗證。"""
        rc = payload.get("rc")
        fund = payload.get("fund", "")
        if rc is None:
            self._finish("就緒（標注器未啟動）")
            return
        self.log(f"標注器結束（exit {rc}）。")
        self._start_validate(fund, payload["start"], payload["end"])

    def _start_validate(self, fund: str, start: date, end: date) -> None:
        """跑 validate_labels.py（背景），摘要印進日誌。"""
        label_path = dataio.label_path_for(fund, start, end, cfg=self.cfg)
        cmd = validate_cmd(label_path, start, end)
        self._set_status("驗證標注檔 ...")
        self.log(f"驗證標注檔：{' '.join(cmd)}")
        threading.Thread(
            target=self._worker_validate,
            args=(cmd, {"fund": fund, "start": start, "end": end, "label_path": label_path}),
            name="validate",
            daemon=True,
        ).start()

    def _worker_validate(self, cmd: list[str], ctx: dict) -> None:
        """worker：跑 validate，把 stdout / stderr / exit code 一起送回。"""
        try:
            proc = common.run_capture(cmd, cwd=ROOT)
        except OSError as exc:
            self._post("log", "error", f"驗證失敗：{type(exc).__name__}: {exc}")
            self._post("failed")
            return
        self._post(
            "validate_done",
            {
                "rc": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
                **ctx,
            },
        )

    def _on_validate_done(self, payload: dict) -> None:
        """主執行緒：驗證輸出逐行印出（error 紅字），再決定要不要回收 non_labelled。"""
        text = f"{payload.get('stdout', '')}{payload.get('stderr', '')}"
        for line in text.splitlines():
            if line.strip():
                self.log(line, "error" if _looks_like_error(line) else "info")

        parsed = logic.parse_validate_summary(text)
        rc = payload.get("rc")
        errors: int | None
        if parsed is not None:
            segments, errors, warns = parsed
            seg_text = "?" if segments is None else str(segments)
            self.log(
                f"驗證完成：{seg_text} 段，error {errors} / warn {warns}（exit {rc}）",
                "error" if errors else "ok",
            )
        else:
            # 解析不到合計行：只能靠 exit code，err≥1 視為未知 → 不刪檔
            errors = 0 if rc == 0 else None
            self.log(
                f"驗證完成（exit {rc}），無法解析合計行。",
                "ok" if rc == 0 else "error",
            )

        deleted, message = common.post_label_retire(
            payload["fund"],
            payload["start"],
            payload["end"],
            payload.get("label_path"),
            errors,
            self.cfg,
        )
        self.log(message, "ok" if deleted else "warn")
        self.refresh_tree()
        if errors:
            self._finish(self._ready_text() + "，有 error 請修正")
        else:
            self._finish(self._ready_text())

    # -- 關窗 ------------------------------------------------------------- #
    def _on_close(self) -> None:
        """關窗前確認：有 worker 在跑或標注器還開著就先問。"""
        with self._child_lock:
            child = self._child_running
        if child or self.busy:
            what = "標注器" if child else "抓取／驗證"
            if not messagebox.askyesno(
                "離開",
                f"{what}還在執行中，要離開嗎？\n（標注器視窗不會被關閉）",
            ):
                return
        self._closing = True
        try:
            self.root.destroy()
        finally:
            self._closing = True


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def _write_demo_csv(path: Path, lines: list[str]) -> Path:
    """在臨時目錄寫一個小 CSV（只是要造出「真的有檔案」的列）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def selftest_demo_rows(base: Path) -> list[tuple[str, str, str, str]]:
    """在臨時目錄 `base` 造出四種列，回傳去重後的 Treeview 四欄值。

    四種列（同一個窗口 raw 與 in_progress 都有時，只留一列、狀態以進行中優先）：
    1. raw ＋ in_progress  → `進行中 2 段`（交易日數取自 raw）
    2. raw ＋ labelled     → `已標注 3 段`
    3. raw ＋ candidates   → `只有候選`
    4. 只有 in_progress    → `進行中 1 段（原始淨值已缺失）`、交易日數 `-`

    另外實際搬一次進行中的進度檔，確認原始淨值與 labelled 都沒有被動到。
    """
    nav_rows = [
        "Date,NAV,DailyReturn",
        "2024-01-02,10.0000,",
        "2024-01-03,10.1000,1.0",
    ]
    label_header = "fund,start_date,end_date,label,scale,source,note"
    start, end = date(2024, 1, 2), date(2025, 1, 31)
    code_a, code_b, code_c, code_d = "022222", "033333", "044444", "055555"
    name = "{}_{:%Y%m%d}_{:%Y%m%d}.csv"

    records: list[dict] = []
    # 1~3：三個有原始淨值的窗口
    for code in (code_a, code_b, code_c):
        raw_path = _write_demo_csv(
            base / "non_labelled" / name.format(code, start, end), nav_rows
        )
        record = logic.blank_record(code, start, end)
        record["raw_path"] = raw_path
        record["raw_days"] = 320
        records.append(record)

    # 2：labelled 3 段、全部 human_edited → 已標注（不是「已開啟」）
    labelled = _write_demo_csv(
        base / "labelled" / name.format(code_b, start, end),
        [
            label_header,
            f"{code_b},2024-01-02,2024-05-31,up,main,human_edited,",
            f"{code_b},2024-06-01,2024-09-30,down,main,human_edited,",
            f"{code_b},2024-10-01,2025-01-31,range,main,human_edited,",
        ],
    )
    assert labelled.is_file(), "labelled 示範檔沒寫成功"
    records[1]["label_segments"] = 3
    records[1]["label_has_model"] = False

    # 3：只有 candidates
    records[2]["candidate_path"] = _write_demo_csv(
        base / "candidates" / name.format(code_c, start, end), nav_rows
    )

    # 1：同一個窗口再有 in_progress（2 段）→ 只留一列，狀態以進行中優先
    progress = _write_demo_csv(
        base / "in_progress" / name.format(code_a, start, end),
        [
            label_header,
            f"{code_a},2024-01-02,2024-05-31,up,main,human,",
            f"{code_a},2024-06-01,2024-11-30,down,main,human,",
        ],
    )
    record = logic.blank_record(code_a, start, end)
    record["in_progress_path"] = progress
    record["in_progress_segments"] = 2
    records.append(record)

    # 4：只有 in_progress、原始淨值已缺失
    orphan = _write_demo_csv(
        base / "in_progress" / name.format(code_d, start, end),
        [label_header, f"{code_d},2024-01-02,2024-11-30,down,main,human,"],
    )
    record = logic.blank_record(code_d, start, end)
    record["in_progress_path"] = orphan
    record["in_progress_segments"] = 1
    records.append(record)

    merged = logic.merge_window_records(records)
    print(
        f"[selftest] 臨時目錄四種列（來源記錄 {len(records)} 筆 → 去重 {len(merged)} 列）："
    )
    for row in merged:
        code, where, bars, status = logic.row_values(row)
        print(f"[selftest]   {code} | {where} | 交易日數 {bars} | {status}")

    # 進行中列刪除：只搬進度檔，原始淨值與 labelled 都不能動
    raw_path = base / "non_labelled" / name.format(code_a, start, end)
    label_path = base / "labelled" / name.format(code_b, start, end)
    result = logic.delete_in_progress_file(
        progress, datetime.now(), backup_root=base / "deleted_in_progress"
    )
    assert result["in_progress_removed"], f"進度檔沒有被搬走：{result['messages']}"
    assert not progress.exists(), "進度檔搬走後原檔必須不存在"
    assert result["in_progress_backup"].is_file(), "進度檔備份不存在"
    assert raw_path.is_file(), "刪除進行中進度不該動到原始淨值檔"
    assert label_path.is_file(), "刪除進行中進度不該動到 labelled 檔"
    print(
        f"[selftest] 刪除進行中進度 → {result['in_progress_backup']}"
        "（原始淨值與 labelled 未動）"
    )
    return [logic.row_values(row) for row in merged]


def run_selftest() -> int:
    """煙霧測試：建視窗、填欄位、寫一行日誌、destroy；不抓取、不開子進程。

    另外在臨時目錄造出四種列（raw＋進行中 / 已標注 / 只有候選 / 只有進度檔），
    印出每列狀態與去重結果，並實際搬一次進行中進度確認 raw 與 labelled 未動。
    """
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"[selftest] 略過：沒有可用的顯示環境（{exc}）")
        return 0
    try:
        app = AnnotateApp(root)
        app.var_fund.set("000369")
        app.var_start.set("2024-01-01")
        app.var_end.set(date.today().isoformat())
        app.log("自我測試：視窗建立成功")
        app._set_status("自我測試")
        root.update_idletasks()
        columns = tuple(app.tree["columns"])
        assert columns == (
            "code",
            "window",
            "bars",
            "status",
        ), f"Treeview 欄位不對：{columns}"
        assert app.text_log.cget("state") == "disabled", "日誌框必須是 disabled"
        action_labels = tuple(
            btn.cget("text") for btn in (app.btn_fetch, app.btn_fetch_label, app.btn_exit)
        )
        assert action_labels == logic.ACTION_BUTTONS, f"動作列按鈕不對：{action_labels}"
        assert app.btn_delete.cget("text") == logic.DELETE_BUTTON, "缺少「刪除此窗口」按鈕"
        assert str(app.btn_delete.cget("state")) == "disabled", (
            "沒有選取列時「刪除此窗口」必須 disabled"
        )
        assert app.tree.bind("<Delete>"), "清單要綁 Delete 鍵"
        assert app.chk_refresh is not None, "缺少「強制重新抓取」勾選框"
        assert app.var_refresh.get() is False, "勾選框預設必須不勾"
        labels = [btn.cget("text") for btn in app._buttons]
        visible = int(app.tree.cget("height"))
        assert visible >= 6, f"清單至少要看得到 6 列，目前 height={visible}"
        assert root.winfo_width() <= 1280 and root.winfo_height() <= 720, (
            "視窗在 1280x720 下必須完整顯示"
        )
        print(
            f"[selftest] 視窗 {root.winfo_width()}x{root.winfo_height()}，"
            f"Treeview {len(app.tree.get_children())} 列（可見 {visible} 列）"
        )
        print(f"[selftest] {logic.button_summary(labels)}")
        print(f"[selftest] 狀態列：{app.var_status.get()}")
    finally:
        root.destroy()

    demo_dir = Path(tempfile.mkdtemp(prefix="annotate_gui_selftest_"))
    try:
        selftest_demo_rows(demo_dir)
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)
    print("[selftest] OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """命令列參數（正常使用不需要任何參數）。"""
    return argparse.ArgumentParser(
        prog="annotate_gui.py",
        description="趨勢標注入口：單一視窗完成 抓取 → 標注 → 驗證（一檔多窗口）",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="只建立視窗、填欄位後關閉（煙霧測試；無顯示器時跳過）",
    )
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"無法建立視窗：{exc}", file=sys.stderr)
        return 1
    AnnotateApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
