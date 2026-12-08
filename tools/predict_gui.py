"""趨勢識別 — 推論：桌面版（tkinter + matplotlib）。

兩種輸入共用同一個畫面：

1. 基金代碼＋日期區間：走 `dataio.load_window_nav()`（精確窗口 → 歸檔 → 快取）。
2. 載入 CSV：欄名寬鬆解析，建出專案契約的 `DatetimeIndex` / `nav` / `log_nav`。

推論在背景執行緒跑，完成後才回主執行緒更新圖表；`--selftest` 會自動載入
001092 的固定窗口、跑一次 Stage 2 推論、把結果套進畫面，印出一行摘要後關窗。
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import predict_logic as L  # noqa: E402
from trendseg import dataio as dataio_mod  # noqa: E402
from trendseg.dataio import load_config  # noqa: E402

# --------------------------------------------------------------------------- #
# 視覺常數
# --------------------------------------------------------------------------- #
BG = "#F2EFE8"
PANEL = "#FFFFFF"
PANEL_SOFT = "#FBF9F4"
INK = "#22303D"
MUTED = "#6F7780"
LINE = "#E4DED2"
NAVY = "#1F2C39"
ACCENT = "#B53D4C"
ACCENT_DARK = "#94313E"
GOLD = "#9A7433"
GREEN = "#257445"
AMBER_BG = "#FBF1DD"
AMBER_INK = "#835415"

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei UI",
    "Microsoft JhengHei",
    "Noto Sans CJK TC",
    "Segoe UI",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

SOURCE_FUND = "fund"
SOURCE_CSV = "csv"


def _enable_windows_dpi() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001 - 純美化，不影響功能
        pass


class PredictApp:
    def __init__(self, root: tk.Tk, cfg: dict):
        self.root = root
        self.cfg = cfg
        self._busy = False
        self._current_result: dict | None = None
        self._run_entry_calls = 0
        self._csv_df: pd.DataFrame | None = None
        self._csv_path: Path | None = None
        self._worker_queue: queue.Queue = queue.Queue()

        self.ui_font = self._pick_font(
            "Microsoft JhengHei UI", "Microsoft JhengHei", "Noto Sans CJK TC", "Segoe UI"
        )
        self.mono_font = self._pick_font(
            "Cascadia Mono", "Consolas", "JetBrains Mono", "Courier New"
        )
        self._configure_window()
        self._configure_styles()
        self._make_variables()
        self._build_header()
        self._build_body()
        self._build_statusbar()
        self.root.report_callback_exception = self._on_tk_exception
        # 綁在 root（toplevel）而不是某個輸入框；焦點在子元件時事件仍會
        # 冒泡到 root。Enter / Ctrl+Enter / 數字鍵盤 Enter 都可啟動。
        for sequence in ("<Control-Return>", "<Return>", "<KP_Enter>"):
            self.root.bind(sequence, self._on_infer_shortcut)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.fund_entry.focus_set()
        self.root.after(120, self._prime_focus)

    # ------------------------------------------------------------------ #
    # 視窗 / 樣式
    # ------------------------------------------------------------------ #
    def _pick_font(self, *candidates: str) -> str:
        available = set(tkfont.families(self.root))
        for name in candidates:
            if name in available:
                return name
        return "TkDefaultFont"

    def _configure_window(self) -> None:
        self.root.title("趨勢識別 — 推論")
        self.root.configure(bg=BG)
        # 700 讓 1100×760 的外框（含標題列）仍能容納完整內容；
        # 預設仍是 1100×760 客戶區。
        self.root.minsize(1000, 700)
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width = min(1100, max(1000, screen_w - 80))
        height = min(760, max(720, screen_h - 100))
        x = max(20, (screen_w - width) // 2)
        y = max(20, (screen_h - height) // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        # 標頭不參與壓縮，否則小視窗會先裁掉副標題。
        self.root.grid_rowconfigure(0, minsize=96)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            ".",
            background=PANEL,
            foreground=INK,
            font=(self.ui_font, 10),
            bordercolor=LINE,
            focuscolor=ACCENT,
        )
        style.configure(
            "TCombobox",
            fieldbackground=PANEL_SOFT,
            background=PANEL_SOFT,
            foreground=INK,
            arrowcolor=MUTED,
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            padding=(7, 5),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", PANEL_SOFT)],
            foreground=[("readonly", INK)],
            bordercolor=[("focus", ACCENT), ("readonly", LINE)],
            arrowcolor=[("disabled", "#B9B2A7")],
        )
        style.configure(
            "Source.TRadiobutton",
            background=PANEL,
            foreground=MUTED,
            font=(self.ui_font, 9),
            padding=(0, 3),
        )
        style.map(
            "Source.TRadiobutton",
            background=[("active", PANEL)],
            foreground=[("selected", INK), ("active", INK)],
        )
        style.configure(
            "TSpinbox",
            fieldbackground=PANEL_SOFT,
            background=PANEL_SOFT,
            foreground=INK,
            bordercolor=LINE,
            lightcolor=LINE,
            darkcolor=LINE,
            arrowcolor=MUTED,
            padding=(4, 4),
        )
        style.map("TSpinbox", bordercolor=[("focus", ACCENT)])
        style.configure(
            "Treeview",
            background=PANEL,
            fieldbackground=PANEL,
            foreground=INK,
            rowheight=27,
            font=(self.ui_font, 9),
            borderwidth=0,
            relief="flat",
        )
        style.map(
            "Treeview",
            background=[("selected", "#EDE6DA")],
            foreground=[("selected", INK)],
        )
        style.configure(
            "Treeview.Heading",
            background="#F1ECE2",
            foreground=MUTED,
            font=(self.ui_font, 8, "bold"),
            relief="flat",
            borderwidth=0,
            padding=(6, 6),
        )
        style.map("Treeview.Heading", background=[("active", "#ECE6DA")])
        style.configure(
            "Vertical.TScrollbar",
            background="#DCD5C8",
            troughcolor=PANEL,
            bordercolor=PANEL,
            arrowcolor=MUTED,
            width=11,
        )

    def _make_variables(self) -> None:
        self.source_var = tk.StringVar(value=SOURCE_FUND)
        self.fund_var = tk.StringVar(value="001092")
        self.start_var = tk.StringVar(value="2019-12-01")
        self.end_var = tk.StringVar(value="2022-03-31")
        self.csv_path_var = tk.StringVar(value="尚未選擇 CSV")
        self.csv_preview_var = tk.StringVar(value="支援日期＋淨值欄；欄名不分大小寫")
        self.engine_var = tk.StringVar(value=L.ENGINE_LABELS[L.ENGINE_STAGE2])
        self.boundary_var = tk.StringVar(
            value=f"{L.default_boundary_weight(self.cfg):.2f}"
        )
        self.model_path_vars = {
            key: tk.StringVar(value=self._display_model_path(path))
            for key, path in L.DEFAULT_MODEL_PATHS.items()
        }
        self.status_var = tk.StringVar(value="就緒")
        self.meta_var = tk.StringVar(
            value="尚未推論 · 選擇資料與模型後開始，或按 Ctrl+Enter"
        )
        self.warning_var = tk.StringVar(value="")
        self.table_count_var = tk.StringVar(value="—")
        self.result_badge_var = tk.StringVar(value="尚未推論")
        self.stat_vars = {
            key: tk.StringVar(value="—")
            for key in ("segments", "up", "down", "range", "days", "agreement")
        }

    def _selected_engine(self) -> str:
        return (
            L.ENGINE_STAGE1
            if self.engine_var.get() == L.ENGINE_LABELS[L.ENGINE_STAGE1]
            else L.ENGINE_STAGE2
        )

    def _display_model_path(self, path) -> str:
        """專案內的路徑用相對路徑顯示，欄位才不會被 C:\\Users... 吃掉。"""
        try:
            return str(Path(path).resolve().relative_to(PROJECT_ROOT))
        except (ValueError, OSError):
            return str(path)

    # ------------------------------------------------------------------ #
    # 版面：標頭
    # ------------------------------------------------------------------ #
    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=NAVY, height=96)
        header.grid(row=0, column=0, sticky="nsew")
        header.grid_propagate(False)
        header.grid_columnconfigure(0, weight=1)
        self.header = header

        title_box = tk.Frame(header, bg=NAVY)
        title_box.grid(row=0, column=0, sticky="w", padx=26, pady=(11, 8))
        title_row = tk.Frame(title_box, bg=NAVY)
        title_row.pack(anchor="w")
        tk.Label(
            title_row,
            text="趨勢識別",
            bg=NAVY,
            fg="#F8F3E8",
            font=(self.ui_font, 20, "bold"),
        ).pack(side="left")
        badge = tk.Frame(title_row, bg=ACCENT)
        badge.pack(side="left", padx=(12, 0), pady=(3, 0))
        tk.Label(
            badge,
            text=" 推 論 ",
            bg=ACCENT,
            fg="#FFF8F1",
            font=(self.ui_font, 8, "bold"),
        ).pack(pady=2)
        tk.Label(
            title_box,
            text="把走勢切成看得懂的上漲、下跌與盤整",
            bg=NAVY,
            fg="#AEB8C1",
            font=(self.ui_font, 9),
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(header, bg=NAVY)
        right.grid(row=0, column=1, sticky="e", padx=26, pady=18)
        tk.Label(
            right,
            text="LOCAL INFERENCE",
            bg=NAVY,
            fg="#8F9BA6",
            font=(self.mono_font, 8),
        ).pack(anchor="e")
        tk.Label(
            right,
            text="本機執行 · 資料不離開電腦",
            bg=NAVY,
            fg="#D8D4C9",
            font=(self.ui_font, 9),
        ).pack(anchor="e", pady=(3, 0))

        tk.Frame(self.root, bg=ACCENT, height=2).grid(
            row=0, column=0, sticky="sew"
        )

    # ------------------------------------------------------------------ #
    # 版面：主體
    # ------------------------------------------------------------------ #
    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=BG)
        body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(12, 8))
        body.grid_columnconfigure(0, weight=0, minsize=316)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        self.sidebar = tk.Frame(
            body,
            bg=PANEL,
            width=316,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        self.sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 15))
        # 側欄固定寬度；高度由 body 的 column 伸展。內部改用 grid，
        # footer 在 row 1，不會被可捲動內容擠出可視區。
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(0, weight=1)
        self.sidebar.grid_rowconfigure(1, weight=0)
        self.sidebar.grid_columnconfigure(0, weight=1)

        workspace = tk.Frame(body, bg=BG)
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.grid_columnconfigure(0, weight=1)
        workspace.grid_rowconfigure(0, weight=0)
        workspace.grid_rowconfigure(1, weight=0)
        workspace.grid_rowconfigure(2, weight=0)
        workspace.grid_rowconfigure(3, weight=0)
        workspace.grid_rowconfigure(4, weight=1, minsize=110)
        workspace.grid_rowconfigure(5, weight=0, minsize=140)
        self.workspace = workspace

        self._build_sidebar(self.sidebar)
        self._build_workspace(workspace)

    # ------------------------------------------------------------------ #
    # 側欄：輸入 / 模型 / 解碼
    # ------------------------------------------------------------------ #
    def _section_heading(
        self, parent, number: str, title: str, hint: str | None = None
    ) -> tk.Frame:
        head = tk.Frame(parent, bg=PANEL)
        head.pack(fill="x", pady=(0, 3))
        tk.Label(
            head,
            text=number,
            bg=PANEL,
            fg=ACCENT,
            font=(self.mono_font, 8, "bold"),
        ).pack(side="left")
        tk.Label(
            head,
            text=title,
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 10, "bold"),
        ).pack(side="left", padx=(8, 0))
        if hint:
            tk.Label(
                head,
                text=hint,
                bg=PANEL,
                fg="#9B958A",
                font=(self.ui_font, 7),
            ).pack(side="right")
        return head

    def _field_label(self, parent, text: str) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
            anchor="w",
        )

    def _entry(self, parent, variable: tk.StringVar, *, mono: bool = True, width=8):
        entry = tk.Entry(
            parent,
            textvariable=variable,
            width=width,
            bg=PANEL_SOFT,
            fg=INK,
            insertbackground=INK,
            disabledbackground="#F2EEE6",
            disabledforeground=MUTED,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=ACCENT,
            font=(self.mono_font if mono else self.ui_font, 10),
        )
        entry.configure(highlightbackground=LINE)
        entry.bind("<FocusIn>", lambda _e: entry.select_range(0, "end"))
        return entry

    def _small_button(self, parent, text: str, command, **kwargs) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg="#ECE7DD",
            fg=INK,
            activebackground="#E1DACE",
            activeforeground=INK,
            relief="flat",
            bd=0,
            padx=10,
            pady=5,
            cursor="hand2",
            font=(self.ui_font, 8),
            **kwargs,
        )

    def _build_sidebar(self, sidebar: tk.Frame) -> None:
        # 主要動作固定在底部；上方欄位放進可捲動的畫布，小視窗也不會把
        # 「開始推論」擠出畫面。footer 用 grid row 1 保留固定高度。
        footer = tk.Frame(sidebar, bg=PANEL)
        footer.grid(row=1, column=0, sticky="ew", padx=20, pady=(5, 8))
        self.footer = footer
        self.infer_button = tk.Button(
            footer,
            text="開始推論  ▸",
            command=self._on_run,
            bg=ACCENT,
            fg="#FFFFFF",
            activebackground=ACCENT_DARK,
            activeforeground="#FFFFFF",
            disabledforeground="#F3D9DC",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=(self.ui_font, 11, "bold"),
            pady=10,
        )
        self.infer_button.pack(fill="x")
        # 給 selftest / 外部檢查用的語意名稱。
        self.run_button = self.infer_button

        scroll_host = tk.Frame(sidebar, bg=PANEL)
        scroll_host.grid(row=0, column=0, sticky="nsew", padx=(20, 8), pady=(8, 0))
        scroll_host.grid_rowconfigure(0, weight=1)
        scroll_host.grid_columnconfigure(0, weight=1)
        self.sidebar_canvas = tk.Canvas(
            scroll_host, bg=PANEL, highlightthickness=0, bd=0, takefocus=False
        )
        self.sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        self.sidebar_scrollbar = ttk.Scrollbar(
            scroll_host, orient="vertical", command=self.sidebar_canvas.yview
        )
        self.sidebar_scrollbar.grid(row=0, column=1, sticky="ns", padx=(3, 0))
        self.sidebar_scrollbar.grid_remove()
        self.sidebar_canvas.configure(yscrollcommand=self._on_sidebar_scroll)

        content = tk.Frame(self.sidebar_canvas, bg=PANEL)
        self.sidebar_content = content
        self._sidebar_window = self.sidebar_canvas.create_window(
            (0, 0), window=content, anchor="nw"
        )
        content.bind("<Configure>", self._on_sidebar_content_configure)
        self.sidebar_canvas.bind("<Configure>", self._on_sidebar_canvas_configure)

        # ---- 01 資料來源 ------------------------------------------------ #
        self._section_heading(content, "01", "資料來源", "YYYY-MM-DD / YYYYMMDD")
        source_row = tk.Frame(content, bg=PANEL)
        source_row.pack(fill="x")
        ttk.Radiobutton(
            source_row,
            text="基金代碼＋日期",
            value=SOURCE_FUND,
            variable=self.source_var,
            style="Source.TRadiobutton",
            command=self._on_source_change,
        ).pack(side="left")
        ttk.Radiobutton(
            source_row,
            text="載入 CSV",
            value=SOURCE_CSV,
            variable=self.source_var,
            style="Source.TRadiobutton",
            command=self._on_source_change,
        ).pack(side="left", padx=(14, 0))

        self.source_holder = tk.Frame(content, bg=PANEL)
        self.source_holder.pack(fill="x", pady=(7, 0))
        self.source_holder.grid_columnconfigure(0, weight=1)

        self.fund_frame = tk.Frame(self.source_holder, bg=PANEL)
        self.fund_frame.grid(row=0, column=0, sticky="ew")
        self.fund_frame.grid_columnconfigure(0, weight=1)
        self.fund_frame.grid_columnconfigure(1, weight=1)

        self._field_label(self.fund_frame, "基金代碼").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4)
        )
        self.fund_entry = self._entry(self.fund_frame, self.fund_var, width=14)
        self.fund_entry.grid(row=1, column=0, columnspan=2, sticky="ew", ipady=5)

        self._field_label(self.fund_frame, "起日").grid(
            row=2, column=0, sticky="w", pady=(7, 3), padx=(0, 4)
        )
        self._field_label(self.fund_frame, "迄日").grid(
            row=2, column=1, sticky="w", pady=(7, 3), padx=(4, 0)
        )
        self._entry(self.fund_frame, self.start_var, width=11).grid(
            row=3, column=0, sticky="ew", padx=(0, 4), ipady=5
        )
        self._entry(self.fund_frame, self.end_var, width=11).grid(
            row=3, column=1, sticky="ew", padx=(4, 0), ipady=5
        )
        self.csv_frame = tk.Frame(self.source_holder, bg=PANEL)
        self.csv_frame.grid(row=0, column=0, sticky="ew")
        self.csv_frame.grid_remove()
        tk.Label(
            self.csv_frame,
            text="淨值 CSV",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        self.csv_pick_button = self._small_button(
            self.csv_frame, "選擇 CSV…", self._choose_csv
        )
        self.csv_pick_button.pack(fill="x")
        tk.Label(
            self.csv_frame,
            textvariable=self.csv_path_var,
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 8),
            anchor="w",
            justify="left",
            wraplength=268,
        ).pack(fill="x", pady=(7, 0))
        tk.Label(
            self.csv_frame,
            textvariable=self.csv_preview_var,
            bg=PANEL,
            fg="#7C858D",
            font=(self.ui_font, 8),
            anchor="w",
            justify="left",
            wraplength=268,
        ).pack(fill="x", pady=(3, 0))

        # ---- 02 模型 ---------------------------------------------------- #
        tk.Frame(content, bg=LINE, height=1).pack(fill="x", pady=(7, 6))
        self._section_heading(content, "02", "推論模型")
        self.engine_combo = ttk.Combobox(
            content,
            textvariable=self.engine_var,
            values=[L.ENGINE_LABELS[L.ENGINE_STAGE2], L.ENGINE_LABELS[L.ENGINE_STAGE1]],
            state="readonly",
            font=(self.ui_font, 9),
            height=2,
        )
        self.engine_combo.pack(fill="x")
        self.engine_combo.bind("<<ComboboxSelected>>", self._on_engine_change)

        tk.Label(
            content,
            text="權重檔",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
            anchor="w",
        ).pack(fill="x", pady=(7, 3))
        path_row = tk.Frame(content, bg=PANEL)
        path_row.pack(fill="x")
        path_row.grid_columnconfigure(0, weight=1)
        path_box = tk.Frame(
            path_row,
            bg=PANEL_SOFT,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        path_box.grid(row=0, column=0, sticky="ew")
        self.model_path_label = tk.Label(
            path_box,
            textvariable=self.model_path_vars[L.ENGINE_STAGE2],
            bg=PANEL_SOFT,
            fg="#4D5862",
            font=(self.mono_font, 8),
            anchor="w",
            justify="left",
            wraplength=190,
        )
        self.model_path_label.pack(fill="x", padx=8, pady=7)
        self.browse_button = self._small_button(path_row, "瀏覽", self._browse_model)
        self.browse_button.grid(row=0, column=1, padx=(6, 0))

        # ---- 03 解碼 ---------------------------------------------------- #
        tk.Frame(content, bg=LINE, height=1).pack(fill="x", pady=(7, 6))
        self._section_heading(content, "03", "解碼")
        weight_row = tk.Frame(content, bg=PANEL)
        weight_row.pack(fill="x")
        tk.Label(
            weight_row,
            text="邊界權重（0–1）",
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 9),
        ).pack(side="left")
        self.boundary_spin = ttk.Spinbox(
            weight_row,
            from_=0.0,
            to=1.0,
            increment=0.05,
            textvariable=self.boundary_var,
            width=6,
            justify="center",
            font=(self.mono_font, 9),
            format="%.2f",
        )
        self.boundary_spin.pack(side="right")
        self.redecode_button = self._small_button(
            content, "重新解碼（不重跑模型）", self._redecode
        )
        self.redecode_button.pack(fill="x", pady=(6, 0), ipady=1)
        self._bind_sidebar_wheel(content)

    # ---- 側欄捲動 ------------------------------------------------------ #
    def _on_sidebar_content_configure(self, _event=None) -> None:
        bbox = self.sidebar_canvas.bbox("all")
        if bbox:
            self.sidebar_canvas.configure(scrollregion=bbox)

    def _on_sidebar_canvas_configure(self, event) -> None:
        self.sidebar_canvas.itemconfigure(self._sidebar_window, width=event.width)
        self._on_sidebar_content_configure()

    def _on_sidebar_scroll(self, first: str, last: str) -> None:
        if float(first) <= 0.0 and float(last) >= 1.0:
            self.sidebar_scrollbar.grid_remove()
            self.sidebar_canvas.yview_moveto(0.0)
        else:
            self.sidebar_scrollbar.grid()
        self.sidebar_scrollbar.set(first, last)

    def _bind_sidebar_wheel(self, widget) -> None:
        widget.bind("<MouseWheel>", self._on_sidebar_wheel, add="+")
        for child in widget.winfo_children():
            self._bind_sidebar_wheel(child)

    def _on_sidebar_wheel(self, event):
        if self.sidebar_content.winfo_reqheight() <= self.sidebar_canvas.winfo_height():
            return None
        steps = -1 if event.delta > 0 else 1
        self.sidebar_canvas.yview_scroll(steps, "units")
        return "break"

    # ------------------------------------------------------------------ #
    # 右側：摘要 / 圖 / 表
    # ------------------------------------------------------------------ #
    def _build_workspace(self, workspace: tk.Frame) -> None:
        heading = tk.Frame(workspace, bg=BG)
        heading.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        heading.grid_columnconfigure(0, weight=1)
        tk.Label(
            heading,
            text="識別結果",
            bg=BG,
            fg=INK,
            font=(self.ui_font, 14, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.result_badge = tk.Label(
            heading,
            textvariable=self.result_badge_var,
            bg="#EAE5DA",
            fg=MUTED,
            font=(self.ui_font, 8),
            padx=10,
            pady=3,
        )
        self.result_badge.grid(row=0, column=1, sticky="e")

        stats = tk.Frame(
            workspace,
            bg=PANEL,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        stats.grid(row=1, column=0, sticky="ew")
        self.stats_frame = stats
        stat_specs = (
            ("segments", "段數", ACCENT),
            ("up", "上漲", L.LABEL_COLORS["up"]),
            ("down", "下跌", L.LABEL_COLORS["down"]),
            ("range", "盤整", L.LABEL_COLORS["range"]),
            ("days", "交易日", INK),
        )
        for i, (key, title, color) in enumerate(stat_specs):
            stats.grid_columnconfigure(i, weight=1, uniform="stat")
            cell = tk.Frame(stats, bg=PANEL)
            cell.grid(row=0, column=i, sticky="nsew", padx=8, pady=8)
            tk.Label(
                cell,
                textvariable=self.stat_vars[key],
                bg=PANEL,
                fg=color,
                font=(self.ui_font, 16, "bold"),
                anchor="w",
            ).pack(fill="x")
            tk.Label(
                cell,
                text=title,
                bg=PANEL,
                fg=MUTED,
                font=(self.ui_font, 8),
                anchor="w",
            ).pack(fill="x", pady=(1, 0))

        self.agreement_card = tk.Frame(stats, bg=PANEL)
        self.agreement_card.grid(row=0, column=5, sticky="nsew", padx=8, pady=8)
        stats.grid_columnconfigure(5, weight=1, uniform="stat")
        self.agreement_value_label = tk.Label(
            self.agreement_card,
            textvariable=self.stat_vars["agreement"],
            bg=PANEL,
            fg=GOLD,
            font=(self.ui_font, 16, "bold"),
            anchor="w",
        )
        self.agreement_value_label.pack(fill="x")
        tk.Label(
            self.agreement_card,
            text="方向一致率",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
            anchor="w",
        ).pack(fill="x", pady=(1, 0))
        # 沒有金標時整張卡移除，不是顯示一個沒有意義的 0%。
        self.agreement_card.grid_remove()
        self._set_agreement_visible(False)

        meta_row = tk.Frame(workspace, bg=BG)
        meta_row.grid(row=2, column=0, sticky="ew", pady=(5, 6))
        meta_row.grid_columnconfigure(0, weight=1)
        tk.Label(
            meta_row,
            textvariable=self.meta_var,
            bg=BG,
            fg="#7A746A",
            font=(self.ui_font, 8),
            anchor="w",
            justify="left",
        ).grid(row=0, column=0, sticky="w")

        warning = tk.Label(
            workspace,
            textvariable=self.warning_var,
            bg=AMBER_BG,
            fg=AMBER_INK,
            font=(self.ui_font, 8),
            anchor="w",
            justify="left",
            padx=11,
            pady=6,
            wraplength=620,
        )
        warning.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        warning.grid_remove()
        warning.bind(
            "<Configure>",
            lambda event: warning.configure(wraplength=max(240, event.width - 24)),
        )
        self.warning_label = warning

        chart = tk.Frame(
            workspace,
            bg=PANEL,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        chart.grid(row=4, column=0, sticky="nsew")
        self.chart_card = chart
        chart_header = tk.Frame(chart, bg=PANEL)
        chart_header.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(
            chart_header,
            text="走勢與預測分段",
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 10, "bold"),
        ).pack(side="left")
        tk.Label(
            chart_header,
            text="底色 = 預測趨勢段",
            bg=PANEL,
            fg="#989187",
            font=(self.ui_font, 8),
        ).pack(side="right")

        self.figure = Figure(figsize=(7.3, 3.4), dpi=100, facecolor=PANEL)
        self.ax = self.figure.add_axes((0.075, 0.18, 0.905, 0.76))
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart)
        self.canvas.get_tk_widget().configure(
            bg=PANEL, highlightthickness=0, bd=0
        )
        self.canvas.get_tk_widget().pack(
            fill="both", expand=True, padx=(7, 6), pady=(2, 7)
        )
        self._draw_empty_chart()

        table_card = tk.Frame(
            workspace,
            bg=PANEL,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        table_card.grid(row=5, column=0, sticky="nsew", pady=(8, 0))
        self.table_card = table_card
        table_head = tk.Frame(table_card, bg=PANEL)
        table_head.pack(fill="x", padx=14, pady=(7, 5))
        tk.Label(
            table_head,
            text="分段明細",
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 10, "bold"),
        ).pack(side="left")
        tk.Label(
            table_head,
            textvariable=self.table_count_var,
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
        ).pack(side="right")

        tree_frame = tk.Frame(table_card, bg=PANEL)
        tree_frame.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        tree_frame.grid_columnconfigure(0, weight=1)
        tree_frame.grid_rowconfigure(0, weight=1)
        columns = ("no", "start", "end", "label", "days")
        self.table = ttk.Treeview(
            tree_frame,
            columns=columns,
            show="headings",
            height=5,
            selectmode="browse",
        )
        headings = {
            "no": ("#", 58, "center"),
            "start": ("開始", 158, "center"),
            "end": ("結束", 158, "center"),
            "label": ("標籤", 104, "center"),
            "days": ("交易日數", 108, "center"),
        }
        for key, (text, width, anchor) in headings.items():
            self.table.heading(key, text=text, anchor=anchor)
            self.table.column(
                key, width=width, minwidth=44, anchor=anchor, stretch=True
            )
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(
            tree_frame, orient="vertical", command=self.table.yview
        )
        scroll.grid(row=0, column=1, sticky="ns", padx=(4, 0))
        self.table.configure(yscrollcommand=scroll.set)
        for key in L.LABEL_ORDER:
            self.table.tag_configure(key, foreground=L.LABEL_COLORS[key])
        self.table.tag_configure("odd", background="#FCFAF6")
        self.table.tag_configure("even", background=PANEL)

    # ------------------------------------------------------------------ #
    # 狀態列
    # ------------------------------------------------------------------ #
    def _build_statusbar(self) -> None:
        bar = tk.Frame(self.root, bg="#E8E3D8", height=28)
        bar.grid(row=2, column=0, sticky="ew")
        bar.grid_propagate(False)
        bar.grid_columnconfigure(1, weight=1)
        bar.grid_rowconfigure(0, weight=1)
        self.status_dot = tk.Label(
            bar,
            text="●",
            bg="#E8E3D8",
            fg=GREEN,
            font=(self.ui_font, 7),
        )
        self.status_dot.grid(row=0, column=0, padx=(20, 5))
        tk.Label(
            bar,
            textvariable=self.status_var,
            bg="#E8E3D8",
            fg="#4E4A43",
            font=(self.ui_font, 8),
            anchor="w",
        ).grid(row=0, column=1, sticky="w")
        tk.Label(
            bar,
            text="Ctrl+Enter 開始推論 · 本機執行",
            bg="#E8E3D8",
            fg="#8D877C",
            font=(self.ui_font, 8),
        ).grid(row=0, column=2, padx=20, sticky="e")

    # ------------------------------------------------------------------ #
    # 圖表
    # ------------------------------------------------------------------ #
    def _style_axes(self, ax) -> None:
        ax.set_facecolor("#FFFDF8")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#D8D1C4")
            ax.spines[spine].set_linewidth(0.8)
        ax.tick_params(axis="both", colors="#7A746A", labelsize=8, length=3)
        ax.grid(True, axis="y", color="#ECE6DB", linewidth=0.7)
        ax.set_axisbelow(True)

    def _draw_empty_chart(self) -> None:
        ax = self.ax
        ax.clear()
        ax.set_axis_off()
        ax.set_facecolor(PANEL)
        ax.text(
            0.5,
            0.56,
            "等待推論",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#B4ADA1",
            fontsize=16,
            fontweight="bold",
        )
        ax.text(
            0.5,
            0.44,
            "從左側選資料、模型與解碼權重，按「開始推論」",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#9A9388",
            fontsize=9,
        )
        self.canvas.draw_idle()

    def _draw_result(self, result: dict) -> None:
        ax = self.ax
        ax.clear()
        ax.set_axis_on()
        self._style_axes(ax)
        nav = result["nav_df"]
        index = pd.DatetimeIndex(nav.index)
        segments = result["segments"]
        y = np.asarray(nav["log_nav"], dtype=float)

        half_day = pd.Timedelta(hours=12)
        for start, end, label in segments:
            color = L.LABEL_COLORS.get(label, "#999999")
            ax.axvspan(
                pd.Timestamp(start) - half_day,
                pd.Timestamp(end) + half_day,
                color=color,
                alpha=0.22,
                linewidth=0,
                zorder=1,
            )

        for start, _end, _label in segments[1:]:
            ax.axvline(
                pd.Timestamp(start),
                color="#6D675E",
                linewidth=0.75,
                linestyle=(0, (2.5, 3.0)),
                alpha=0.58,
                zorder=2,
            )

        ax.plot(
            index,
            y,
            color="#274060",
            linewidth=1.25,
            zorder=3,
            solid_capstyle="round",
        )
        ax.set_ylabel("log(NAV)", color="#6F685E", fontsize=8.5, labelpad=6)
        ax.margins(x=0.008)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        handles = [
            Patch(
                facecolor=L.LABEL_COLORS[key],
                alpha=0.5,
                edgecolor="none",
                label=L.LABEL_TEXT[key],
            )
            for key in L.LABEL_ORDER
        ]
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.006, 1.015),
            ncol=3,
            frameon=False,
            fontsize=8,
            handlelength=1.1,
            handleheight=1.0,
            columnspacing=1.0,
            borderaxespad=0.0,
        )
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ #
    # 輸入事件
    # ------------------------------------------------------------------ #
    def _on_source_change(self) -> None:
        if self.source_var.get() == SOURCE_CSV:
            self.fund_frame.grid_remove()
            self.csv_frame.grid()
            self._set_status(
                "CSV 已載入，按「開始推論」"
                if self._csv_df is not None
                else "請先選擇 CSV",
                "ready",
            )
        else:
            self.csv_frame.grid_remove()
            self.fund_frame.grid()
            self._set_status("就緒", "ready")

    def _choose_csv(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="選擇淨值 CSV",
            filetypes=[("CSV 檔案", "*.csv"), ("所有檔案", "*.*")],
        )
        if not path:
            return
        try:
            frame = L.read_nav_csv(path)
        except Exception as exc:  # noqa: BLE001 - 顯示原因，不讓例外冒出去
            self._set_status("CSV 載入失敗", "error")
            messagebox.showerror("CSV 載入失敗", str(exc), parent=self.root)
            return
        self._csv_path = Path(path)
        self._csv_df = frame
        self.csv_path_var.set(str(path))
        self.csv_preview_var.set(
            f"{len(frame)} 個交易日 · {frame.index[0]:%Y-%m-%d} → "
            f"{frame.index[-1]:%Y-%m-%d}"
        )
        self._set_status("CSV 已載入，按「開始推論」", "ready")

    def _on_engine_change(self, _event=None) -> None:
        engine = self._selected_engine()
        self.model_path_vars[engine].set(
            self.model_path_vars[engine].get()
            or self._display_model_path(L.default_model_path(engine))
        )
        self.model_path_label.configure(textvariable=self.model_path_vars[engine])
        if self._current_result is None:
            self.meta_var.set(f"{L.engine_label(engine)} · 尚未推論")

    def _browse_model(self) -> None:
        engine = self._selected_engine()
        if engine == L.ENGINE_STAGE2:
            filetypes = [("Stage 2 參數檔", "*.npz"), ("所有檔案", "*.*")]
            title = "選擇 Stage 2 參數檔（.npz）"
        else:
            filetypes = [("Stage 1 模型檔", "*.pkl"), ("所有檔案", "*.*")]
            title = "選擇 Stage 1 模型檔（.pkl）"
        path = filedialog.askopenfilename(
            parent=self.root,
            title=title,
            initialdir=str(PROJECT_ROOT / "artifacts"),
            filetypes=filetypes,
        )
        if path:
            self.model_path_vars[engine].set(self._display_model_path(path))

    def _on_infer_shortcut(self, _event=None):
        if not self._busy:
            self._on_run()
        return "break"

    def _prime_focus(self) -> None:
        """讓 Tk 視窗取得作業系統焦點，游標仍停在基金代碼欄。"""
        try:
            if not self.root.winfo_exists():
                return
            self.root.focus_force()
            self.fund_entry.focus_set()
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ #
    # 推論流程
    # ------------------------------------------------------------------ #
    def _request(self) -> dict:
        engine = self._selected_engine()
        model_path = self.model_path_vars[engine].get().strip()
        if not model_path:
            raise ValueError("請指定模型權重檔，或按「瀏覽」選擇。")
        weight = L.validate_boundary_weight(self.boundary_var.get())

        if self.source_var.get() == SOURCE_FUND:
            fund = self.fund_var.get().strip()
            if not fund:
                raise ValueError("請輸入基金代碼（例如 000369）。")
            lo, hi = L.parse_date_range(self.start_var.get(), self.end_var.get())
            return {
                "source": SOURCE_FUND,
                "fund": fund,
                "start": lo,
                "end": hi,
                "engine": engine,
                "model_path": model_path,
                "boundary_weight": weight,
            }

        if self._csv_df is None:
            raise ValueError("尚未載入 CSV。請先按「選擇 CSV…」。")
        return {
            "source": SOURCE_CSV,
            "nav_df": self._csv_df,
            "csv_path": self._csv_path,
            "engine": engine,
            "model_path": model_path,
            "boundary_weight": weight,
        }

    def _on_run(self) -> None:
        self._run_entry_calls += 1
        if self._busy:
            return
        try:
            request = self._request()
        except Exception as exc:  # noqa: BLE001
            self._set_status("輸入有誤", "error")
            messagebox.showerror("無法開始推論", str(exc), parent=self.root)
            return

        self._set_busy(True)
        self._set_status("推論中…", "busy")
        self.meta_var.set("正在讀取資料、計算特徵並解碼…")
        threading.Thread(
            target=self._run_worker,
            args=(request,),
            name="predict-worker",
            daemon=True,
        ).start()
        self.root.after(80, self._poll_worker)

    def _run_worker(self, request: dict) -> None:
        try:
            if request["source"] == SOURCE_FUND:
                nav_df = L.load_window(
                    request["fund"], request["start"], request["end"], self.cfg
                )
                gold_df, gold_note = L.load_gold_for_window(
                    request["fund"], request["start"], request["end"], self.cfg
                )
            else:
                nav_df = request["nav_df"]
                gold_df, gold_note = None, None

            result = L.infer(
                nav_df,
                request["engine"],
                request["model_path"],
                self.cfg,
                boundary_weight=request["boundary_weight"],
                gold_df=gold_df,
                gold_note=gold_note,
            )
            self._worker_queue.put(("ok", result))
        except Exception as exc:  # noqa: BLE001 - 背景執行緒不能把例外丟給 Tk
            self._worker_queue.put(("error", exc))

    def _poll_worker(self) -> None:
        try:
            kind, payload = self._worker_queue.get_nowait()
        except queue.Empty:
            if self._busy:
                self.root.after(80, self._poll_worker)
            return

        self._set_busy(False)
        if kind == "ok":
            self._current_result = payload
            self._apply_result(payload)
            summary = payload["summary"]
            self._set_status(
                f"推論完成 · {summary['n_segments']} 段 · {summary['n_days']} 交易日",
                "done",
            )
        else:
            self._set_status("推論失敗", "error")
            messagebox.showerror("推論失敗", str(payload), parent=self.root)

    def _redecode(self) -> None:
        if self._busy:
            return
        if self._current_result is None:
            messagebox.showinfo(
                "尚未推論", "請先執行一次推論，再用同一份結果重新解碼。", parent=self.root
            )
            return
        try:
            weight = L.validate_boundary_weight(self.boundary_var.get())
            self.root.update_idletasks()
            result = L.redecode(self._current_result, weight, self.cfg)
        except Exception as exc:  # noqa: BLE001
            self._set_status("重新解碼失敗", "error")
            messagebox.showerror("重新解碼失敗", str(exc), parent=self.root)
            return
        self._current_result = result
        self._apply_result(result)
        self._set_status(
            f"已重新解碼 · boundary_weight={weight:.2f} · "
            f"{result['summary']['n_segments']} 段",
            "done",
        )

    # ------------------------------------------------------------------ #
    # 套用結果
    # ------------------------------------------------------------------ #
    def _apply_result(self, result: dict) -> None:
        summary = result["summary"]
        self.stat_vars["segments"].set(str(summary["n_segments"]))
        counts = summary["label_counts"]
        for key in L.LABEL_ORDER:
            self.stat_vars[key].set(str(counts.get(key, 0)))
        self.stat_vars["days"].set(str(summary["n_days"]))

        rate = summary.get("direction_rate")
        if rate is None:
            self._set_agreement_visible(False)
        else:
            self.stat_vars["agreement"].set(f"{rate * 100:.1f}%")
            self._set_agreement_visible(True)

        start = summary.get("start")
        end = summary.get("end")
        period = (
            f"{start:%Y-%m-%d} → {end:%Y-%m-%d}" if start is not None and end is not None else "—"
        )
        self.meta_var.set(
            f"{period}　·　{summary['n_days']} 交易日　·　"
            f"{summary['model_name']}　·　boundary_weight {summary['boundary_weight']:.2f}"
        )
        self.table_count_var.set(f"{summary['n_segments']} 段")
        self.result_badge_var.set(
            f"{L.engine_label(summary['engine'])} · {summary['n_segments']} 段"
        )
        self.result_badge.configure(bg="#EFE7DB", fg="#6F5A35")

        warning = summary.get("warning")
        if warning:
            self.warning_var.set(warning)
            self.warning_label.grid()
        else:
            self.warning_var.set("")
            self.warning_label.grid_remove()

        self.table.delete(*self.table.get_children())
        rows = L.segment_rows(result["segments"], result["index"])
        for i, row in enumerate(rows):
            tags = (row["label_key"], "odd" if i % 2 else "even")
            self.table.insert(
                "",
                "end",
                values=(
                    row["no"],
                    row["start"],
                    row["end"],
                    row["label"],
                    row["days"],
                ),
                tags=tags,
            )
        self._draw_result(result)

    def _set_agreement_visible(self, visible: bool) -> None:
        """有金標才顯示一致率；同時把第 6 欄收掉，5 張卡才不會偏左。"""
        if visible:
            self.stats_frame.grid_columnconfigure(5, weight=1, uniform="stat")
            self.agreement_card.grid()
        else:
            self.agreement_card.grid_remove()
            # 換到獨立的 uniform 群組，讓第 6 欄真的收成 0 寬；
            # 只把 weight 設 0 仍會被原本的 uniform="stat" 撐成等寬。
            self.stats_frame.grid_columnconfigure(
                5, weight=0, uniform="agreement_hidden", minsize=0
            )

    def _set_status(self, text: str, tone: str) -> None:
        self.status_var.set(text)
        colors = {
            "ready": GREEN,
            "done": GREEN,
            "busy": "#C27A1C",
            "error": ACCENT,
        }
        self.status_dot.configure(fg=colors.get(tone, MUTED))

    def _set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        state = "disabled" if busy else "normal"
        self.infer_button.configure(state=state, cursor="arrow" if busy else "hand2")
        self.redecode_button.configure(state=state)
        self.browse_button.configure(state=state)
        self.csv_pick_button.configure(state=state)
        self.engine_combo.configure(state="disabled" if busy else "readonly")

    # ------------------------------------------------------------------ #
    # 例外 / 關閉
    # ------------------------------------------------------------------ #
    def _on_tk_exception(self, exc_type, exc_value, _tb) -> None:
        self._set_busy(False)
        self._set_status("發生錯誤", "error")
        messagebox.showerror(
            "未預期的錯誤",
            f"{exc_type.__name__}: {exc_value}",
            parent=self.root,
        )

    def _on_close(self) -> None:
        if self._busy:
            if not messagebox.askyesno(
                "推論進行中", "推論還在計算，確定要關閉嗎？", parent=self.root
            ):
                return
        self.root.destroy()

    # ------------------------------------------------------------------ #
    # --selftest
    # ------------------------------------------------------------------ #
    def _selftest_data(self):
        """固定窗口；真的缺檔才退回 data/labelled 的第一個可用窗口。"""
        fund, start, end = "001092", "20191201", "20220331"
        try:
            return fund, start, end, L.load_window(fund, start, end, cfg=self.cfg)
        except FileNotFoundError:
            entries = dataio_mod.list_label_entries(self.cfg)
            if not entries:
                raise RuntimeError(
                    "selftest 找不到 001092/20191201/20220331，且 data/labelled 沒有可用窗口"
                ) from None
            entry = entries[0]
            fund = str(entry.fund)
            start = pd.Timestamp(entry.start).strftime("%Y%m%d")
            end = pd.Timestamp(entry.end).strftime("%Y%m%d")
            return fund, start, end, L.load_window(fund, start, end, cfg=self.cfg)

    def _layout_snapshot(self) -> dict:
        """用螢幕座標量可見性；winfo_height 本身無法證明沒被父容器裁掉。"""
        root_top = int(self.root.winfo_rooty())
        root_left = int(self.root.winfo_rootx())
        root_h = int(self.root.winfo_height())
        root_w = int(self.root.winfo_width())
        root_bottom = root_top + root_h
        root_right = root_left + root_w

        def rect(widget):
            x = int(widget.winfo_rootx())
            y = int(widget.winfo_rooty())
            w = int(widget.winfo_width())
            h = int(widget.winfo_height())
            return {"x": x, "y": y, "w": w, "h": h, "right": x + w, "bottom": y + h}

        return {
            "root_top": root_top,
            "root_left": root_left,
            "root_h": root_h,
            "root_w": root_w,
            "root_bottom": root_bottom,
            "root_right": root_right,
            "button": rect(self.run_button),
            "table": rect(self.table),
            "chart": rect(self.canvas.get_tk_widget()),
            "chart_card": rect(self.chart_card),
            "table_card": rect(self.table_card),
            "header": rect(self.header),
            "stats": rect(self.stats_frame),
            "footer": rect(self.footer),
            "redecode": rect(self.redecode_button),
            "table_rows": len(self.table.get_children()),
        }

    def _assert_visible_layout(self, snap: dict, size: str) -> str:
        button = snap["button"]
        table = snap["table"]
        problems = []
        if button["h"] < 44:
            problems.append(f"按鈕高度 {button['h']} < 44")
        if table["h"] < 140:
            problems.append(f"表格高度 {table['h']} < 140")
        if snap["header"]["h"] > 110:
            problems.append(f"標頭高度 {snap['header']['h']} > 110")
        if snap["stats"]["h"] > 110:
            problems.append(f"摘要高度 {snap['stats']['h']} > 110")
        if snap["table_rows"] < 5:
            problems.append(f"表格只有 {snap['table_rows']} 列，少於 5 列")
        if snap["redecode"]["bottom"] > snap["footer"]["y"]:
            problems.append(
                f"重新解碼下緣 {snap['redecode']['bottom']} 被 footer {snap['footer']['y']} 遮住"
            )
        for name, box in (("按鈕", button), ("表格", table)):
            if box["y"] < snap["root_top"]:
                problems.append(f"{name} 上緣 {box['y']} 高於視窗上緣 {snap['root_top']}")
            if box["bottom"] > snap["root_bottom"]:
                problems.append(
                    f"{name} 下緣 {box['bottom']} 超出視窗下緣 {snap['root_bottom']}"
                )
            if box["x"] < snap["root_left"] or box["right"] > snap["root_right"]:
                problems.append(f"{name} 水平超出視窗 {snap['root_left']}–{snap['root_right']}")
        if problems:
            raise RuntimeError(f"{size} 實際版面被裁切：" + "；".join(problems))
        return (
            f"layout={size} button_y={button['y']} button_bottom={button['bottom']} "
            f"table_y={table['y']} table_bottom={table['bottom']} "
            f"root_h={snap['root_h']} root_bottom={snap['root_bottom']} "
            f"header_h={snap['header']['h']} stats_h={snap['stats']['h']} "
            f"chart_card_h={snap['chart_card']['h']} table_card_h={snap['table_card']['h']} "
            f"table_h={table['h']} chart_h={snap['chart']['h']} "
            f"footer_h={snap['footer']['h']}"
        )

    def run_selftest(self) -> int:
        try:
            self.root.update_idletasks()
            self.root.update()
            fund, start, end, nav_df = self._selftest_data()
            lo, hi = L.parse_date_range(start, end)
            window = f"{fund}_{lo:%Y%m%d}_{hi:%Y%m%d}"

            self.source_var.set(SOURCE_FUND)
            self._on_source_change()
            self.fund_var.set(fund)
            self.start_var.set(f"{lo:%Y-%m-%d}")
            self.end_var.set(f"{hi:%Y-%m-%d}")
            self.engine_var.set(L.ENGINE_LABELS[L.ENGINE_STAGE2])
            self._on_engine_change()

            weight = L.default_boundary_weight(self.cfg)
            self.boundary_var.set(f"{weight:.2f}")
            gold_df, gold_note = L.load_gold_for_window(fund, start, end, self.cfg)
            result = L.infer(
                nav_df,
                L.ENGINE_STAGE2,
                self.model_path_vars[L.ENGINE_STAGE2].get(),
                self.cfg,
                boundary_weight=weight,
                gold_df=gold_df,
                gold_note=gold_note,
            )
            self._current_result = result
            self._apply_result(result)
            self._set_status(
                f"SELFTEST · {result['summary']['n_segments']} 段 · "
                f"{result['summary']['n_days']} 交易日",
                "done",
            )
            self.root.update_idletasks()
            self.root.update()

            run_button = self.run_button
            trigger_before = self._run_entry_calls
            # 按鈕必須真的走 _on_run；用 busy 擋住真正推論，只驗證入口。
            self._busy = True
            try:
                run_button.invoke()
            finally:
                self._busy = False
            button_called = self._run_entry_calls > trigger_before
            if not button_called:
                raise RuntimeError("開始推論按鈕的 command 沒有呼叫 _on_run")
            if not self.root.bind("<Control-Return>") or not self.root.bind("<Return>"):
                raise RuntimeError("root 沒有綁定 Enter / Ctrl+Enter")

            button_mapped = bool(run_button.winfo_ismapped())
            self.root.geometry("1100x760")
            self.root.update_idletasks()
            self.root.update()
            snap_1100 = self._layout_snapshot()
            line_1100 = self._assert_visible_layout(snap_1100, "1100x760")

            self.root.geometry("1000x720")
            self.root.update_idletasks()
            self.root.update()
            snap_1000 = self._layout_snapshot()
            line_1000 = self._assert_visible_layout(snap_1000, "1000x720")

            self.root.geometry("1100x760")
            self.root.update_idletasks()
            self.root.update()

            counts = result["summary"]["label_counts"]
            print(
                "SELFTEST OK "
                f"windows={window} "
                f"segments={result['summary']['n_segments']} "
                f"days={result['summary']['n_days']} "
                f"labels=up={counts['up']} down={counts['down']} range={counts['range']} "
                f"run_button=mapped:{int(button_mapped)}/{snap_1100['button']['h']}px "
                f"table_height={snap_1100['table']['h']} "
                f"chart_height={snap_1100['chart']['h']} "
                f"{line_1100} {line_1000} "
                f"keys=root button_called=1",
                flush=True,
            )
            return 0
        except Exception as exc:  # noqa: BLE001 - selftest 要一句清楚的原因
            print(
                f"SELFTEST FAILED: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="趨勢識別 — 桌面推論畫面")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="自動載入固定窗口、跑一次推論、印出摘要後關閉",
    )
    args = parser.parse_args(argv)

    _enable_windows_dpi()
    try:
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - 沒有可用視窗環境時至少給一句原因
        print(f"SELFTEST FAILED: 無法建立 Tk 視窗：{exc}", file=sys.stderr)
        return 1

    if args.selftest:
        try:
            cfg = load_config()
            app = PredictApp(root, cfg)
            code = app.run_selftest()
        except Exception as exc:  # noqa: BLE001
            print(
                f"SELFTEST FAILED: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            code = 1
        finally:
            try:
                root.destroy()
            except Exception:  # noqa: BLE001
                pass
        return code

    try:
        cfg = load_config()
        PredictApp(root, cfg)
    except Exception as exc:  # noqa: BLE001
        messagebox.showerror(
            "啟動失敗",
            f"無法開啟推論畫面：\n{type(exc).__name__}: {exc}",
            parent=root,
        )
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
