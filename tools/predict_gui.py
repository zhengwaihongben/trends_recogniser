"""趨勢識別 — 推論：桌面版（tkinter + matplotlib）。

兩種輸入共用同一個畫面：

1. 基金代碼＋日期區間：走 `dataio.load_window_nav()`（精確窗口 → 歸檔 → 快取）。
2. 載入 CSV：欄名寬鬆解析，建出專案契約的 `DatetimeIndex` / `nav` / `log_nav`。

推論在背景執行緒跑，完成後才回主執行緒更新圖表；`--selftest` 會自動載入
001092 的固定窗口、跑一次 Stage 2 推論、把結果套進畫面，印出一行摘要後關窗。
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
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


def _export_file_lines(paths, limit: int = 5) -> list[str]:
    """成功摘要的檔名清單：最多 `limit` 行，其餘用一個「…」收尾。"""
    names = [Path(p).name for p in paths]
    if len(names) > limit:
        return names[:limit] + ["…"]
    return names


def _csv_header(path) -> str:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return handle.readline().strip()


def _fetch_status_note(info: dict | None) -> str:
    """把抓取結果縮成狀態列尾端的一小段字；沒有抓取就回空字串。

    `info` 是 `predict_logic.load_window_with_fetch()` 回的第二個值。

    meta 列只放資料／模型／解碼資訊（1100×760 就已經放不下更多字），
    抓取結果一律走底部狀態列的尾端：成功只寫來源與快取／新抓，
    失敗只留一句短話（≤18 字），完整原因留在 `self._last_fetch_info`。
    """
    if not info:
        return ""
    if info.get("fetched"):
        source = str(info.get("source_used") or "").strip()
        source_text = L.FETCH_SOURCE_TEXT.get(source, source or "未知")
        cache_text = "快取 " if info.get("from_cache") else ""
        return f" · 已即時抓取（{cache_text}{source_text}）"
    warning = " ".join(str(info.get("warning") or "").split())
    if not warning:
        return ""
    return " · 抓取失敗，已用本機資料"


def _style_axes(ax) -> None:
    ax.set_facecolor("#FFFDF8")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#D8D1C4")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="both", colors="#7A746A", labelsize=8, length=3)
    ax.grid(True, axis="y", color="#ECE6DB", linewidth=0.7)
    ax.set_axisbelow(True)


def _render_result_axes(ax, result: dict, price_mode: str = "log") -> None:
    """把一次推論結果畫到任意 Axes（畫面用的、匯出用的都走這裡）。

    這是**純繪圖**：只碰傳進來的 `ax`，不碰 Tk canvas 或任何全域 figure，
    所以可以安全地在背景執行緒的離屏 Figure 上重畫同一份內容。
    ``price_mode`` 為 ``"log"`` 時畫 ``log_nav``，為 ``"nav"`` 時畫原始 NAV。
    """
    if price_mode not in ("log", "nav"):
        raise ValueError(f"未知的價格顯示模式：{price_mode!r}")
    ax.clear()
    ax.set_axis_on()
    _style_axes(ax)
    nav = result["nav_df"]
    index = pd.DatetimeIndex(nav.index)
    segments = result["segments"]
    if price_mode == "nav":
        y = np.asarray(nav["nav"], dtype=float)
        ylabel = "NAV"
    else:
        y = np.asarray(nav["log_nav"], dtype=float)
        ylabel = "log(NAV)"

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
    # ax.clear() 之後 matplotlib 仍可能沿用切換前的 y 檢視範圍（例如由 NAV
    # 切到 log(NAV) 時停留在 0–300），必須明確重算資料範圍再自動縮放。
    ax.relim()
    ax.autoscale_view(scalex=True, scaley=True)
    ax.set_ylabel(ylabel, color="#6F685E", fontsize=8.5, labelpad=6)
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


class ExportDialog:
    """「匯出辨識結果」對話框：勾格式、挑資料夾、背景寫檔。

    視覺沿用主視窗：深藍標頭 + 紅色細線、白色內容、PANEL_SOFT 摘要卡、
    紅色實心主動作。寫檔在背景執行緒跑，結果一律經 queue 回到主執行緒。
    """

    WIDTH = 500
    KIND_LABELS = (
        ("segments", "分段明細（CSV）", "一段一列"),
        ("daily", "逐日資料（CSV）", "一日一列"),
        ("json", "完整結果（JSON）", "摘要 + 分段"),
        ("png", "走勢圖（PNG）", "150 dpi"),
    )
    SUCCESS_BG = "#EEF4EE"
    SUCCESS_EDGE = "#CFE0D3"
    ERROR_BG = "#FBEAEC"
    ERROR_EDGE = "#F0CFD4"
    ERROR_INK = "#8E2F3C"

    def __init__(self, app: "PredictApp"):
        self.app = app
        self.result = app._current_result or {}
        self.out_dir = app._default_export_dir(self.result)
        self._queue: queue.Queue = queue.Queue()
        # 真正的互斥是 `_job`（RunGuard 內含 threading.Lock）；`_exporting` 只是
        # 它投影出來的 UI 狀態。`_cancel` 是 worker 逐列檢查的取消事件。
        self._job = L.RunGuard()
        self._cancel = threading.Event()
        self._export_figure = None
        self._closed = False
        self._modal = False
        self._last_dir: Path | None = None

        summary = self.result.get("summary") or {}
        self.summary_fund_text = str(self.result.get("fund") or "—")
        start, end = summary.get("start"), summary.get("end")
        self.summary_period_text = (
            f"{pd.Timestamp(start):%Y-%m-%d} → {pd.Timestamp(end):%Y-%m-%d}"
            if start is not None and end is not None
            else "—"
        )
        weight = summary.get("boundary_weight")
        weight_text = f"{float(weight):.2f}" if weight is not None else "—"
        self.summary_meta_text = (
            f"{summary.get('n_segments', 0)} 段 · "
            f"{summary.get('n_days', 0)} 交易日 · "
            f"boundary_weight {weight_text}"
        )
        self.summary_engine_text = str(
            summary.get("engine_text")
            or L.engine_label(summary.get("engine") or L.ENGINE_STAGE2)
        )

        app.dialogs_open += 1
        self._build()

    # ------------------------------------------------------------------ #
    # 版面
    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        win = tk.Toplevel(self.app.root)
        self.win = win
        win.title("匯出辨識結果")
        win.configure(bg=PANEL)
        win.resizable(False, False)
        win.transient(self.app.root)
        win.protocol("WM_DELETE_WINDOW", self._on_cancel)
        for sequence in ("<Escape>",):
            win.bind(sequence, lambda _e: self._on_cancel())
        for sequence in ("<Return>", "<KP_Enter>", "<Control-Return>"):
            win.bind(sequence, lambda _e: self._do_export())

        # 標頭：和主視窗同一個深藍 + 紅色細線的語彙。
        band = tk.Frame(win, bg=NAVY, height=74)
        band.pack(fill="x")
        band.pack_propagate(False)
        band_left = tk.Frame(band, bg=NAVY)
        band_left.pack(side="left", padx=22, pady=(12, 9))
        tk.Label(
            band_left,
            text="匯出辨識結果",
            bg=NAVY,
            fg="#F8F3E8",
            font=(self.app.ui_font, 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            band_left,
            text="挑選格式與資料夾，寫到本機",
            bg=NAVY,
            fg="#AEB8C1",
            font=(self.app.ui_font, 8),
        ).pack(anchor="w", pady=(2, 0))
        tk.Label(
            band,
            text="EXPORT",
            bg=NAVY,
            fg="#8F9BA6",
            font=(self.app.mono_font, 8),
        ).pack(side="right", padx=22)
        tk.Frame(win, bg=ACCENT, height=2).pack(fill="x")

        body = tk.Frame(win, bg=PANEL)
        body.pack(fill="both", expand=True, padx=22, pady=(14, 0))
        self.body = body

        # 本次窗口摘要
        card = tk.Frame(
            body, bg=PANEL_SOFT, highlightbackground=LINE, highlightthickness=1
        )
        card.pack(fill="x")
        top = tk.Frame(card, bg=PANEL_SOFT)
        top.pack(fill="x", padx=12, pady=(9, 0))
        tk.Label(
            top,
            text=self.summary_fund_text,
            bg=PANEL_SOFT,
            fg=NAVY,
            font=(self.app.mono_font, 12, "bold"),
        ).pack(side="left")
        tk.Label(
            top,
            text=self.summary_period_text,
            bg=PANEL_SOFT,
            fg="#4D5862",
            font=(self.app.mono_font, 9),
        ).pack(side="left", padx=(12, 0))
        meta = tk.Frame(card, bg=PANEL_SOFT)
        meta.pack(fill="x", padx=12, pady=(3, 9))
        tk.Label(
            meta,
            text=self.summary_meta_text,
            bg=PANEL_SOFT,
            fg=MUTED,
            font=(self.app.ui_font, 8),
            anchor="w",
        ).pack(side="left")
        tk.Label(
            meta,
            text=self.summary_engine_text,
            bg=PANEL_SOFT,
            fg=GOLD,
            font=(self.app.ui_font, 8),
        ).pack(side="right", padx=(12, 0))

        tk.Frame(body, bg=LINE, height=1).pack(fill="x", pady=(13, 0))
        self._section_row(body, "匯出內容", "可多選")
        self.vars: dict[str, tk.BooleanVar] = {}
        self.checks: dict[str, ttk.Checkbutton] = {}
        for kind, label, hint in self.KIND_LABELS:
            row = tk.Frame(body, bg=PANEL)
            row.pack(fill="x", pady=(1, 0))
            variable = tk.BooleanVar(value=True)
            check = ttk.Checkbutton(
                row,
                text=label,
                variable=variable,
                style="Export.TCheckbutton",
                command=self._sync_toggles,
            )
            check.pack(side="left")
            tk.Label(
                row,
                text=hint,
                bg=PANEL,
                fg="#A39C90",
                font=(self.app.ui_font, 8),
            ).pack(side="right")
            self.vars[kind] = variable
            self.checks[kind] = check
            if kind == "daily":
                self._build_probs_row(body)

        tk.Frame(body, bg=LINE, height=1).pack(fill="x", pady=(13, 0))
        self._section_row(body, "目的地", "同名檔自動編號，不覆蓋")
        dest = tk.Frame(body, bg=PANEL)
        dest.pack(fill="x")
        box = tk.Frame(
            dest, bg=PANEL_SOFT, highlightbackground=LINE, highlightthickness=1
        )
        box.pack(side="left", fill="x", expand=True)
        self.dir_var = tk.StringVar(value=self.app._display_dir(self.out_dir))
        self.dir_label = tk.Label(
            box,
            textvariable=self.dir_var,
            bg=PANEL_SOFT,
            fg="#4D5862",
            font=(self.app.mono_font, 8),
            anchor="w",
            justify="left",
            wraplength=300,
        )
        self.dir_label.pack(fill="x", padx=9, pady=7)
        self.pick_button = tk.Button(
            dest,
            text="選擇資料夾…",
            command=self._choose_dir,
            bg="#ECE7DD",
            fg=INK,
            activebackground="#E1DACE",
            activeforeground=INK,
            relief="flat",
            bd=0,
            padx=12,
            pady=7,
            cursor="hand2",
            font=(self.app.ui_font, 8),
        )
        self.pick_button.pack(side="left", padx=(8, 0))

        # 回饋區（成功 / 錯誤只會有一個）
        self.feedback_host = tk.Frame(body, bg=PANEL)
        self.feedback_host.pack(fill="x")
        self.success_box = tk.Frame(
            self.feedback_host,
            bg=self.SUCCESS_BG,
            highlightbackground=self.SUCCESS_EDGE,
            highlightthickness=1,
        )
        success_head = tk.Frame(self.success_box, bg=self.SUCCESS_BG)
        success_head.pack(fill="x", padx=11, pady=(8, 0))
        self.success_title = tk.Label(
            success_head,
            text="已匯出",
            bg=self.SUCCESS_BG,
            fg=GREEN,
            font=(self.app.ui_font, 9, "bold"),
        )
        self.success_title.pack(side="left")
        self.open_button = tk.Button(
            success_head,
            text="開啟資料夾",
            command=self._open_folder,
            bg=self.SUCCESS_BG,
            fg=GREEN,
            activebackground="#E1EDE2",
            activeforeground=GREEN,
            relief="flat",
            bd=0,
            padx=9,
            pady=2,
            cursor="hand2",
            font=(self.app.ui_font, 8, "underline"),
        )
        self.open_button.pack(side="right")
        self.files_box = tk.Frame(self.success_box, bg=self.SUCCESS_BG)
        self.files_box.pack(fill="x", padx=11, pady=(3, 8))
        self.error_label = tk.Label(
            self.feedback_host,
            text="",
            bg=self.ERROR_BG,
            fg=self.ERROR_INK,
            font=(self.app.ui_font, 8),
            anchor="w",
            justify="left",
            wraplength=440,
            padx=11,
            pady=8,
            highlightbackground=self.ERROR_EDGE,
            highlightthickness=1,
        )

        actions = tk.Frame(body, bg=PANEL)
        actions.pack(fill="x", pady=(14, 16))
        self.hint_var = tk.StringVar(value="")
        self.hint_label = tk.Label(
            actions,
            textvariable=self.hint_var,
            bg=PANEL,
            fg="#9B958A",
            font=(self.app.ui_font, 8),
            anchor="w",
        )
        self.hint_label.pack(side="left")
        self.export_button = tk.Button(
            actions,
            text="匯出",
            command=self._do_export,
            bg=ACCENT,
            fg="#FFFFFF",
            activebackground=ACCENT_DARK,
            activeforeground="#FFFFFF",
            disabledforeground="#F3D9DC",
            relief="flat",
            bd=0,
            padx=26,
            pady=9,
            cursor="hand2",
            font=(self.app.ui_font, 9, "bold"),
        )
        self.export_button.pack(side="right")
        self.cancel_button = tk.Button(
            actions,
            text="取消",
            command=self._on_cancel,
            bg="#ECE7DD",
            fg=INK,
            activebackground="#E1DACE",
            activeforeground=INK,
            relief="flat",
            bd=0,
            padx=18,
            pady=9,
            cursor="hand2",
            font=(self.app.ui_font, 9),
        )
        self.cancel_button.pack(side="right", padx=(0, 8))

        self._sync_toggles()
        self._place_window()

    def _section_row(self, parent, title: str, hint: str | None = None) -> tk.Frame:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=(9, 3))
        tk.Label(
            row,
            text=title,
            bg=PANEL,
            fg=INK,
            font=(self.app.ui_font, 9, "bold"),
        ).pack(side="left")
        if hint:
            tk.Label(
                row,
                text=hint,
                bg=PANEL,
                fg="#9B958A",
                font=(self.app.ui_font, 7),
            ).pack(side="right")
        return row

    def _build_probs_row(self, parent) -> None:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=(26, 0))
        self.probs_var = tk.BooleanVar(value=True)
        self.probs_check = ttk.Checkbutton(
            row,
            text="包含逐日機率",
            variable=self.probs_var,
            style="ExportSub.TCheckbutton",
            command=self._sync_toggles,
        )
        self.probs_check.pack(side="left")
        self.probs_note = tk.Label(
            row,
            text="p_up / p_down / p_range / p_boundary",
            bg=PANEL,
            fg="#A39C90",
            font=(self.app.mono_font, 7),
        )
        self.probs_note.pack(side="right")

    def _place_window(self) -> None:
        win = self.win
        win.update_idletasks()
        width = max(460, min(520, win.winfo_reqwidth()))
        height = win.winfo_reqheight()
        root = self.app.root
        x = max(20, root.winfo_rootx() + (root.winfo_width() - width) // 2)
        y = max(20, root.winfo_rooty() + max(40, (root.winfo_height() - height) // 3))
        win.geometry(f"{width}x{height}+{x}+{y}")
        win.update_idletasks()
        win.update()
        try:
            win.grab_set()
            self._modal = True
        except tk.TclError:
            self._modal = False
        try:
            win.focus_force()
            self.export_button.focus_set()
        except tk.TclError:
            pass

    @property
    def _exporting(self) -> bool:
        """UI 唯讀檢視；不參與互斥（互斥在 `self._job` 的 lock 裡）。"""
        return self._job.busy

    # ------------------------------------------------------------------ #
    # 互動
    # ------------------------------------------------------------------ #
    def _selected_kinds(self) -> list[str]:
        return [kind for kind, _label, _hint in self.KIND_LABELS if self.vars[kind].get()]

    def _sync_toggles(self) -> None:
        daily_on = bool(self.vars.get("daily") and self.vars["daily"].get())
        self.probs_check.configure(state="normal" if daily_on else "disabled")
        self.probs_note.configure(fg="#A39C90" if daily_on else "#C9C3B8")
        selected = len(self._selected_kinds())
        if not self._exporting:
            self.hint_var.set(f"已選 {selected} 項" if selected else "尚未選擇任何格式")

    def _read_form(self) -> dict | None:
        kinds = self._selected_kinds()
        if not kinds:
            self._show_error("請至少勾選一種匯出格式。")
            return None
        return {
            "kinds": tuple(kinds),
            "out_dir": Path(self.out_dir),
            "include_probs": bool(self.vars["daily"].get() and self.probs_var.get()),
        }

    def _choose_dir(self) -> None:
        path = filedialog.askdirectory(
            parent=self.win,
            title="選擇匯出資料夾",
            initialdir=str(self.out_dir),
        )
        if path:
            self.out_dir = Path(path)
            self.dir_var.set(self.app._display_dir(self.out_dir))
            self._clear_feedback()

    def _open_folder(self) -> None:
        target = Path(self._last_dir or self.out_dir)
        try:
            if sys.platform == "win32":
                os.startfile(str(target))  # noqa: S606 - 使用者明確按下開啟
        except Exception:  # noqa: BLE001 - 開不了資料夾不該擋住匯出結果
            pass

    def _set_buttons_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.export_button.configure(
            state=state, cursor="arrow" if busy else "hand2"
        )
        # 「取消」在匯出中仍然可按：它會送出取消事件，不是把視窗關掉。
        self.cancel_button.configure(
            state="normal", text="取消匯出" if busy else "取消"
        )
        self.pick_button.configure(state=state)
        for check in self.checks.values():
            check.configure(state=state)
        if not busy:
            self._sync_toggles()

    def _clear_feedback(self) -> None:
        self.error_label.pack_forget()
        self.success_box.pack_forget()

    def _resize_to_content(self) -> None:
        """成功／錯誤區是動態加進來的；把視窗高度重新貼合內容，按鈕才不會被裁掉。"""
        win = self.win
        win.update_idletasks()
        width = max(460, min(520, max(win.winfo_reqwidth(), win.winfo_width())))
        height = win.winfo_reqheight()
        x = int(win.winfo_x())
        y = int(win.winfo_y())
        screen_h = win.winfo_screenheight()
        y = max(20, min(y, screen_h - height - 40))
        win.geometry(f"{width}x{height}+{x}+{y}")
        win.update_idletasks()

    def _show_error(self, text: str) -> None:
        self.success_box.pack_forget()
        self.error_label.configure(
            text=text, width=0
        )
        self.error_label.pack(fill="x", pady=(10, 0))
        self._resize_to_content()

    def _show_success(self, payload: dict) -> None:
        written = [Path(p) for p in payload.get("written") or []]
        out_dir = Path(payload.get("out_dir") or self.out_dir)
        self._last_dir = out_dir
        self.error_label.pack_forget()
        self.success_title.configure(text=f"✔ 已匯出 {len(written)} 個檔案")
        for child in self.files_box.winfo_children():
            child.destroy()
        for line in _export_file_lines(written, 5):
            tk.Label(
                self.files_box,
                text=line,
                bg=self.SUCCESS_BG,
                fg="#2F3B33",
                font=(self.app.mono_font, 8),
                anchor="w",
            ).pack(fill="x")
        skipped = payload.get("skipped") or []
        if skipped:
            tk.Label(
                self.files_box,
                text="略過：" + "；".join(str(item) for item in skipped),
                bg=self.SUCCESS_BG,
                fg="#7C858D",
                font=(self.app.ui_font, 8),
                anchor="w",
                justify="left",
                wraplength=420,
            ).pack(fill="x", pady=(4, 0))
        self.success_box.pack(fill="x", pady=(10, 0))
        self.hint_var.set(f"已寫入 {self.app._display_dir(out_dir)}")
        self._resize_to_content()

    def _show_cancelled(self, payload: dict) -> None:
        """取消是使用者做的決定，但已寫出的部分要誠實列出來。"""
        self.success_box.pack_forget()
        written = [Path(p) for p in payload.get("written") or []]
        partial = [Path(p) for p in payload.get("partial") or []]
        lines = [f"已取消匯出（停在 {payload.get('cancelled_at') or '—'}）。"]
        if written:
            lines.append("已完成：" + "、".join(p.name for p in written))
        if partial:
            lines.append(
                "內容不完整（請刪除或重寫）：" + "、".join(p.name for p in partial)
            )
        if not written and not partial:
            lines.append("沒有寫出任何檔案。")
        self.error_label.configure(text="\n".join(lines), width=0)
        self.error_label.pack(fill="x", pady=(10, 0))
        self._resize_to_content()

    # ------------------------------------------------------------------ #
    # 匯出（背景執行緒）
    # ------------------------------------------------------------------ #
    def _do_export(self) -> None:
        if self._closed or not self._job.try_begin():
            return
        form = self._read_form()
        if form is None:
            self._job.reset()
            return
        self._cancel.clear()
        self._clear_feedback()
        self._set_buttons_busy(True)
        self.hint_var.set("正在寫入檔案…（可按「取消匯出」）")
        # 離屏 Figure 在 UI 執行緒畫好；worker 只 savefig 這一張，不碰畫面上的圖。
        try:
            self._export_figure = self.app._snapshot_figure(self.result)
        except Exception:  # noqa: BLE001 - 畫不出圖就退回沒有 PNG，不算匯出失敗
            self._export_figure = None
        threading.Thread(
            target=self._worker,
            args=(form, self._cancel, self._export_figure),
            name="export-worker",
            daemon=True,
        ).start()
        self.win.after(60, self._poll)

    def _worker(self, form: dict, cancel, figure) -> None:
        try:
            payload = self.app._run_export_job(
                self.result,
                form["kinds"],
                form["out_dir"],
                include_probs=form["include_probs"],
                figure=figure,
                cancel=cancel,
            )
            kind = "cancelled" if payload.get("cancelled") else "ok"
            self._queue.put((kind, payload))
        except Exception as exc:  # noqa: BLE001 - 背景執行緒不能把例外丟給 Tk
            self._queue.put(("error", exc))
        finally:
            if figure is not None:
                try:
                    figure.clear()
                except Exception:  # noqa: BLE001 - 清不掉也不影響已完成的工作
                    pass

    def _poll(self) -> None:
        if self._closed:
            return
        try:
            kind, payload = self._queue.get_nowait()
        except queue.Empty:
            if self._job.busy:
                self.win.after(60, self._poll)
            return
        # 先把狀態機收斂、按鈕還原，再顯示結果：提示文字（hint）才不會被
        # `_sync_toggles()` 蓋回「已選 N 項」。
        try:
            if kind == "ok":
                self._job.finish(L.RUN_DONE)
            elif kind == "cancelled":
                self._job.finish(L.RUN_CANCELLED)
            else:
                self._job.fail(payload)
        except Exception as exc:  # noqa: BLE001 - 狀態機壞掉也要留下原因
            self._show_error(f"匯出狀態更新失敗：{type(exc).__name__}: {exc}")
            self.app._set_status("匯出狀態更新失敗", "error")
        finally:
            self._job.reset()
            self._export_figure = None
            self._set_buttons_busy(False)

        try:
            if kind == "ok":
                self._show_success(payload)
                self.app._on_export_done(payload)
            elif kind == "cancelled":
                self._show_cancelled(payload)
                self.app._set_status("匯出已取消", "error")
            else:
                self._show_error(f"匯出失敗：{type(payload).__name__}: {payload}")
                self.hint_var.set("匯出失敗，請確認資料夾與檔案權限")
                self.app._set_status("匯出失敗", "error")
        except Exception as exc:  # noqa: BLE001 - 顯示結果壞掉也要留下原因
            self._show_error(f"匯出結果顯示失敗：{type(exc).__name__}: {exc}")
            self.app._set_status("匯出結果顯示失敗", "error")

    # ------------------------------------------------------------------ #
    # 關閉
    # ------------------------------------------------------------------ #
    def _on_cancel(self) -> None:
        if self._job.busy:
            self._cancel.set()
            self.hint_var.set("正在取消匯出…")
            self.cancel_button.configure(state="disabled")
            return
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel.set()  # worker 若還在寫，下一列就會停
        if self._modal:
            try:
                self.win.grab_release()
            except tk.TclError:
                pass
        try:
            self.win.destroy()
        except tk.TclError:
            pass
        self.app.dialogs_open = max(0, self.app.dialogs_open - 1)
        if getattr(self.app, "_export_dialog", None) is self:
            self.app._export_dialog = None


class PredictApp:
    def __init__(self, root: tk.Tk, cfg: dict):
        self.root = root
        self.cfg = cfg
        # 背景推論的互斥與狀態機（真 lock）；`_busy` 只是它投影出來的唯讀檢視。
        self._run_guard = L.RunGuard()
        self._status_tone = "ready"
        self._current_result: dict | None = None
        self._last_fetch_info: dict | None = None
        self._run_entry_calls = 0
        self._csv_df: pd.DataFrame | None = None
        self._csv_path: Path | None = None
        self._worker_queue: queue.Queue = queue.Queue()
        self.dialogs_open = 0
        self._export_dialog = None
        self._result_fund: str = ""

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
        # Ctrl+E 只開匯出對話框；沒有結果時不做事（按鈕同時是 disabled）。
        self.root.bind("<Control-e>", self._on_export_shortcut)
        self.root.bind("<Control-E>", self._on_export_shortcut)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.fund_entry.focus_set()
        self.root.after(120, self._prime_focus)

    @property
    def _busy(self) -> bool:
        """唯讀的 UI 投影；**不**用來互斥，真正的互斥在 `_run_guard`。"""
        return self._run_guard.busy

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
            padding=(7, 4),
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
        # 即時抓取勾選項：跟上方兩個 radio 同一組語氣，字級縮一級才放得進側欄。
        style.configure(
            "Source.TCheckbutton",
            background=PANEL,
            foreground=MUTED,
            font=(self.ui_font, 8),
            padding=(0, 2),
        )
        style.map(
            "Source.TCheckbutton",
            background=[("active", PANEL)],
            foreground=[("selected", INK), ("active", INK), ("disabled", "#B9B2A7")],
            indicatorbackground=[("selected", MUTED), ("!selected", PANEL_SOFT)],
            indicatorforeground=[("selected", "#FFFFFF"), ("!selected", PANEL_SOFT)],
            upperbordercolor=[("selected", MUTED)],
            lowerbordercolor=[("selected", MUTED)],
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
            padding=(4, 3),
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
        # 匯出對話框的勾選項：沿用 clam 但改成白底、深墨字、紅色勾選框。
        style.configure(
            "Export.TCheckbutton",
            background=PANEL,
            foreground=INK,
            font=(self.ui_font, 9),
            padding=(0, 4),
            focuscolor=PANEL,
            indicatorsize=13,
            indicatormargin=(0, 3, 8, 0),
            indicatorbackground=PANEL_SOFT,
            indicatorforeground="#FFFFFF",
            upperbordercolor="#CDC5B6",
            lowerbordercolor="#CDC5B6",
        )
        style.map(
            "Export.TCheckbutton",
            background=[("active", PANEL)],
            foreground=[("disabled", "#B9B2A7")],
            indicatorbackground=[("selected", ACCENT), ("!selected", PANEL_SOFT)],
            indicatorforeground=[("selected", "#FFFFFF"), ("!selected", PANEL_SOFT)],
            upperbordercolor=[("selected", ACCENT)],
            lowerbordercolor=[("selected", ACCENT)],
        )
        style.configure(
            "ExportSub.TCheckbutton",
            background=PANEL,
            foreground=MUTED,
            font=(self.ui_font, 8),
            padding=(0, 2),
            focuscolor=PANEL,
            indicatorsize=11,
            indicatormargin=(0, 2, 6, 0),
            indicatorbackground=PANEL_SOFT,
            indicatorforeground="#FFFFFF",
            upperbordercolor="#D3CCBE",
            lowerbordercolor="#D3CCBE",
        )
        style.map(
            "ExportSub.TCheckbutton",
            background=[("active", PANEL)],
            foreground=[("disabled", "#B9B2A7")],
            indicatorbackground=[("selected", MUTED), ("!selected", PANEL_SOFT)],
            indicatorforeground=[("selected", "#FFFFFF"), ("!selected", PANEL_SOFT)],
            upperbordercolor=[("selected", MUTED)],
            lowerbordercolor=[("selected", MUTED)],
        )

    def _make_variables(self) -> None:
        self._price_mode = "log"
        self.price_mode_var = tk.StringVar(value="價格：log(NAV) ⇄")
        self.source_var = tk.StringVar(value=SOURCE_FUND)
        self.fetch_var = tk.BooleanVar(value=True)
        self.ensemble_var = tk.BooleanVar(value=False)
        self.granularity_var = tk.BooleanVar(value=False)
        self.fund_var = tk.StringVar(value="001092")
        self.start_var = tk.StringVar(value="2019-12-01")
        self.end_var = tk.StringVar(value="2022-03-31")
        self.csv_path_var = tk.StringVar(value="尚未選擇 CSV")
        self.csv_preview_var = tk.StringVar(value="支援日期＋淨值欄；欄名不分大小寫")
        self.engine_var = tk.StringVar(value=L.ENGINE_LABELS[L.ENGINE_STAGE2])
        self.boundary_var = tk.StringVar(
            value=f"{L.default_boundary_weight(self.cfg):.2f}"
        )
        # 模型路徑一律走 `L.default_model_path()`：Stage 2 的檔名由
        # `[training].zscore_mode` 決定（causal 時是 stage2_causal_seed0_...），
        # 不能拿匯入時快照的 DEFAULT_MODEL_PATHS 直接填。
        self.model_path_vars = {
            key: tk.StringVar(value=self._display_model_path(L.default_model_path(key)))
            for key in (L.ENGINE_STAGE2, L.ENGINE_STAGE1)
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
        head.pack(fill="x", pady=(0, 0))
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
        footer.grid(row=1, column=0, sticky="ew", padx=20, pady=(3, 6))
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
        # 次要動作：白底＋細框、深藍字，和主要紅色按鈕同一列（同一 footer，
        # 高度對齊），不另外佔高度，側欄的可視高度與原本完全相同。
        footer.grid_columnconfigure(0, weight=1)
        self.infer_button.grid(row=0, column=0, sticky="ew")
        # 給 selftest / 外部檢查用的語意名稱。
        self.run_button = self.infer_button
        # tk.Button 的 highlight 框在 Windows 上幾乎看不到，改用 1px 外框的
        # Frame 當作真正的「outline button」。
        self.export_frame = tk.Frame(
            footer,
            bg=PANEL,
            highlightbackground="#D8D0C1",
            highlightthickness=1,
        )
        self.export_frame.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        self.export_button = tk.Button(
            self.export_frame,
            text="匯出結果",
            command=self._on_export_click,
            bg=PANEL,
            fg=NAVY,
            activebackground=PANEL_SOFT,
            activeforeground=NAVY,
            disabledforeground="#B9B2A7",
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=(self.ui_font, 9),
            padx=14,
        )
        self.export_button.pack(fill="both", expand=True)
        for widget in (self.export_frame, self.export_button):
            widget.bind("<Enter>", lambda _e: self._hover_export(True))
            widget.bind("<Leave>", lambda _e: self._hover_export(False))
        self.export_button.configure(state="disabled", cursor="arrow")

        scroll_host = tk.Frame(sidebar, bg=PANEL)
        scroll_host.grid(row=0, column=0, sticky="nsew", padx=(20, 8), pady=(2, 0))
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

        # 本機資料不夠才上網；CSV 模式由 `_sync_fetch_check()` 停用。
        self.fetch_check = ttk.Checkbutton(
            content,
            text="本機沒有時即時抓取淨值（需網路）",
            variable=self.fetch_var,
            style="Source.TCheckbutton",
        )
        self.fetch_check.pack(fill="x", pady=(2, 0))
        self._sync_fetch_check()

        self.source_holder = tk.Frame(content, bg=PANEL)
        self.source_holder.pack(fill="x", pady=(5, 0))
        self.source_holder.grid_columnconfigure(0, weight=1)

        self.fund_frame = tk.Frame(self.source_holder, bg=PANEL)
        self.fund_frame.grid(row=0, column=0, sticky="ew")
        self.fund_frame.grid_columnconfigure(0, weight=1)
        self.fund_frame.grid_columnconfigure(1, weight=1)

        self._field_label(self.fund_frame, "基金代碼").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 2)
        )
        self.fund_entry = self._entry(self.fund_frame, self.fund_var, width=14)
        self.fund_entry.grid(row=1, column=0, columnspan=2, sticky="ew", ipady=5)

        self._field_label(self.fund_frame, "起日").grid(
            row=2, column=0, sticky="w", pady=(5, 3), padx=(0, 4)
        )
        self._field_label(self.fund_frame, "迄日").grid(
            row=2, column=1, sticky="w", pady=(5, 3), padx=(4, 0)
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
        tk.Frame(content, bg=LINE, height=1).pack(fill="x", pady=(2, 2))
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

        # 3 種子平均只屬於 Stage 2：勾選後官方三個種子取代權重檔（見 `_request()`）。
        # 它和「權重檔」共用同一行標題，側欄高度不變，勾選時才把下面那列灰掉。
        weight_head = tk.Frame(content, bg=PANEL)
        weight_head.pack(fill="x", pady=(3, 2))
        tk.Label(
            weight_head,
            text="權重檔",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
            anchor="w",
        ).pack(side="left")
        self.ensemble_check = ttk.Checkbutton(
            weight_head,
            text="3 種子平均（較準，慢約 2 倍）",
            variable=self.ensemble_var,
            style="Source.TCheckbutton",
            command=self._on_ensemble_change,
        )
        self.ensemble_check.pack(side="right")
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
        self.model_path_box = path_box
        self.model_path_label = tk.Label(
            path_box,
            textvariable=self.model_path_vars[L.ENGINE_STAGE2],
            bg=PANEL_SOFT,
            fg="#4D5862",
            disabledforeground="#A8A29A",
            font=(self.mono_font, 8),
            anchor="w",
            justify="left",
            wraplength=190,
        )
        self.model_path_label.pack(fill="x", padx=8, pady=4)
        self.browse_button = self._small_button(path_row, "瀏覽", self._browse_model)
        # 勾選 3 種子平均時跟著權重欄一起灰掉，避免只灰一半。
        self.browse_button.configure(disabledforeground="#A8A29A")
        self.browse_button.grid(row=0, column=1, padx=(6, 0))

        # ---- 03 解碼 ---------------------------------------------------- #
        tk.Frame(content, bg=LINE, height=1).pack(fill="x", pady=(3, 3))
        self._section_heading(content, "03", "解碼")
        # 粒度模式：細分＝不併短段、邊界權重至少 0.08，段數更多。
        # 放在權重列上方一行；側欄本來就可捲動，既有高度預算不動。
        self.granularity_check = ttk.Checkbutton(
            content,
            text="細分模式（更多切點，短趨勢更敏感）",
            variable=self.granularity_var,
            style="Source.TCheckbutton",
        )
        self.granularity_check.pack(fill="x", pady=(0, 2))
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
        self.redecode_button.pack(fill="x", pady=(2, 0))
        self._sync_ensemble_check()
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

    def _on_meta_row_configure(self, event) -> None:
        """meta 文字比可用寬度長時換行，避免尾端的權重／粒度被切掉。"""
        width = max(200, int(event.width))
        if width == self._meta_wrap_width:
            return
        self._meta_wrap_width = width
        self.meta_label.configure(wraplength=width)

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
        self.meta_row = meta_row
        self.meta_label = tk.Label(
            meta_row,
            textvariable=self.meta_var,
            bg=BG,
            fg="#7A746A",
            font=(self.ui_font, 8),
            anchor="w",
            justify="left",
        )
        self.meta_label.grid(row=0, column=0, sticky="w")
        # 窄視窗時 meta 會換行而不是被右緣切掉（細分模式會多一段註記）。
        self._meta_wrap_width = 0
        meta_row.bind("<Configure>", self._on_meta_row_configure, add="+")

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
        self.chart_title_label = tk.Label(
            chart_header,
            text="走勢與預測分段",
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 10, "bold"),
        )
        self.chart_title_label.pack(side="left")
        self.chart_hint = tk.Label(
            chart_header,
            text="底色 = 預測趨勢段",
            bg=PANEL,
            fg="#989187",
            font=(self.ui_font, 8),
        )
        self.chart_hint.pack(side="right")
        self.price_button = tk.Button(
            chart_header,
            textvariable=self.price_mode_var,
            command=self._toggle_price_mode,
            bg=PANEL,
            fg=NAVY,
            activebackground=PANEL_SOFT,
            activeforeground=NAVY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground="#D8D0C1",
            cursor="hand2",
            font=(self.ui_font, 8),
            padx=7,
            pady=2,
        )
        self.price_button.pack(side="right", padx=(0, 10))

        self.figure = Figure(figsize=(7.3, 3.4), dpi=100, facecolor=PANEL)
        self.ax = self.figure.add_axes((0.096, 0.18, 0.884, 0.76))
        self.canvas = FigureCanvasTkAgg(self.figure, master=chart)
        self.canvas.get_tk_widget().configure(
            bg=PANEL, highlightthickness=0, bd=0
        )
        self.canvas.get_tk_widget().pack(
            fill="both", expand=True, padx=(7, 6), pady=(2, 7)
        )
        self.canvas.mpl_connect("resize_event", self._fit_chart_margins)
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
        self.status_label = tk.Label(
            bar,
            textvariable=self.status_var,
            bg="#E8E3D8",
            fg="#4E4A43",
            font=(self.ui_font, 8),
            anchor="w",
        )
        self.status_label.grid(row=0, column=1, sticky="w")
        self.status_hint = tk.Label(
            bar,
            text="Ctrl+Enter 開始推論 · Ctrl+E 匯出",
            bg="#E8E3D8",
            fg="#8D877C",
            font=(self.ui_font, 8),
        )
        self.status_hint.grid(row=0, column=2, padx=20, sticky="e")

    # ------------------------------------------------------------------ #
    # 圖表
    # ------------------------------------------------------------------ #
    def _style_axes(self, ax) -> None:
        _style_axes(ax)

    def _fit_chart_margins(self, _event=None) -> None:
        """窄視窗時圖表左邊界要留夠，y 軸標籤「log(NAV)」才不會被切掉。"""
        width = int(self.canvas.get_width_height()[0])
        if width < 200:
            return
        left = max(0.096, min(0.17, 74.0 / width))
        position = self.ax.get_position()
        if abs(position.x0 - left) < 0.002:
            return
        self.ax.set_position([left, position.y0, 0.98 - left, position.height])
        self.canvas.draw_idle()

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
        _render_result_axes(self.ax, result, price_mode=self._price_mode)
        self.canvas.draw_idle()

    def _toggle_price_mode(self) -> None:
        """在對數價格 log(NAV) 與原始 NAV 之間切換，並重畫目前結果。"""
        if self._price_mode == "nav":
            self._price_mode = "log"
            self.price_mode_var.set("價格：log(NAV) ⇄")
        else:
            self._price_mode = "nav"
            self.price_mode_var.set("價格：NAV ⇄")
        if self._current_result is not None:
            self._draw_result(self._current_result)
        else:
            self._draw_empty_chart()

    def _snapshot_figure(self, result: dict) -> Figure:
        """匯出用的離屏 Figure：在 UI 執行緒把同一份內容畫好，之後交給 worker。

        背景執行緒**不會**碰畫面上的 `self.figure`（TkAgg 的 canvas 屬於 UI
        執行緒）；這張 Figure 沒有任何 canvas，worker 的 `savefig()` 只動到
        自己手上的資料。匯出圖表沿用目前畫面選的價格模式。
        """
        figure = Figure(figsize=(7.3, 3.4), dpi=100, facecolor=PANEL)
        ax = figure.add_axes((0.096, 0.18, 0.884, 0.76))
        _render_result_axes(ax, result, price_mode=self._price_mode)
        return figure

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
        self._sync_fetch_check()

    def _sync_fetch_check(self) -> None:
        """即時抓取只屬於基金模式；CSV 模式與推論中都停用。"""
        widget = getattr(self, "fetch_check", None)
        if widget is None:
            return
        usable = not self._busy and self.source_var.get() == SOURCE_FUND
        try:
            widget.configure(state="normal" if usable else "disabled")
        except tk.TclError:
            pass

    def _ensemble_active(self) -> bool:
        """勾選了、而且引擎是 Stage 2，才走官方三種子平均。

        Stage 1 GBDT 只有單一模型，`predict_logic.infer()` 收到 ensemble 會丟
        `ValueError`；所以這裡把引擎一起判斷，任何殘留的勾選都不會送出去。
        """
        return bool(self.ensemble_var.get()) and self._selected_engine() == L.ENGINE_STAGE2

    def _granularity_value(self) -> str:
        """勾選「細分模式」→ fine；否則 balanced。全部推論入口都走這裡。"""
        return (
            L.GRANULARITY_FINE
            if self.granularity_var.get()
            else L.GRANULARITY_BALANCED
        )

    def _on_ensemble_change(self) -> None:
        self._sync_ensemble_check()

    def _sync_ensemble_check(self) -> None:
        """Stage 1 或推論中停用勾選；切到 Stage 1 時順手取消勾選。"""
        widget = getattr(self, "ensemble_check", None)
        if widget is None:
            return
        stage2 = self._selected_engine() == L.ENGINE_STAGE2
        if not stage2 and self.ensemble_var.get():
            self.ensemble_var.set(False)
        try:
            widget.configure(state="normal" if (stage2 and not self._busy) else "disabled")
        except tk.TclError:
            pass
        self._sync_weight_controls()

    def _sync_weight_controls(self) -> None:
        """ensemble 用官方三個種子，權重檔就沒有意義：灰掉但保留位置，版面不跳。"""
        browse = getattr(self, "browse_button", None)
        label = getattr(self, "model_path_label", None)
        box = getattr(self, "model_path_box", None)
        if browse is None or label is None or box is None:
            return
        ensemble = self._ensemble_active()
        browse.configure(state="disabled" if (self._busy or ensemble) else "normal")
        try:
            label.configure(
                state="disabled" if ensemble else "normal",
                bg="#F2EEE6" if ensemble else PANEL_SOFT,
            )
            box.configure(
                bg="#F2EEE6" if ensemble else PANEL_SOFT,
                highlightbackground="#E4DED3" if ensemble else LINE,
            )
        except tk.TclError:
            pass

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
        self._sync_ensemble_check()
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
        ensemble = self._ensemble_active()
        model_path = self.model_path_vars[engine].get().strip()
        if not model_path and not ensemble:
            raise ValueError("請指定模型權重檔，或按「瀏覽」選擇。")
        weight = L.validate_boundary_weight(self.boundary_var.get())
        granularity = self._granularity_value()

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
                "ensemble": ensemble,
                "boundary_weight": weight,
                "granularity": granularity,
                "allow_fetch": bool(self.fetch_var.get()),
            }

        if self._csv_df is None:
            raise ValueError("尚未載入 CSV。請先按「選擇 CSV…」。")
        return {
            "source": SOURCE_CSV,
            "nav_df": self._csv_df,
            "csv_path": self._csv_path,
            "engine": engine,
            "model_path": model_path,
            "ensemble": ensemble,
            "boundary_weight": weight,
            "granularity": granularity,
            "allow_fetch": bool(self.fetch_var.get()),
        }

    def _on_run(self) -> None:
        self._run_entry_calls += 1
        # 真正的門：只有搶到 lock 的一方會往下走；`_busy` 只是顯示用的投影。
        if not self._run_guard.try_begin():
            return
        try:
            request = self._request()
        except Exception as exc:  # noqa: BLE001
            self._run_guard.reset()
            self._set_status("輸入有誤", "error")
            messagebox.showerror("無法開始推論", str(exc), parent=self.root)
            return

        self._set_busy(True)
        self._set_status("推論中…", "busy")
        self.meta_var.set("正在讀取資料、計算特徵並解碼…")
        try:
            threading.Thread(
                target=self._run_worker,
                args=(request,),
                name="predict-worker",
                daemon=True,
            ).start()
        except Exception as exc:  # noqa: BLE001 - 開不了執行緒也要還原狀態
            self._run_guard.fail(exc)
            self._run_guard.reset()
            self._restore_inputs()
            self._set_status("無法啟動背景執行緒", "error")
            messagebox.showerror("無法開始推論", str(exc), parent=self.root)
            return
        self.root.after(80, self._poll_worker)

    def _run_worker(self, request: dict) -> None:
        fetch_info = None
        try:
            if request["source"] == SOURCE_FUND:
                nav_df, fetch_info = L.load_window_with_fetch(
                    request["fund"],
                    request["start"],
                    request["end"],
                    self.cfg,
                    allow_fetch=bool(request.get("allow_fetch", True)),
                    timeout=15.0,
                    on_fetch=lambda: self._worker_queue.put(
                        ("progress", "正在抓取淨值…（首次可能要幾秒）")
                    ),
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
                ensemble=bool(request.get("ensemble", False)),
                granularity=request.get("granularity", L.GRANULARITY_BALANCED),
            )
            result["fetch_info"] = fetch_info
            self._worker_queue.put(("ok", result))
        except Exception as exc:  # noqa: BLE001 - 背景執行緒不能把例外丟給 Tk
            self._worker_queue.put(("error", exc))

    def _poll_worker(self) -> None:
        try:
            kind, payload = self._worker_queue.get_nowait()
        except queue.Empty:
            if self._run_guard.busy:
                self.root.after(80, self._poll_worker)
            return

        # 抓取進度只換一句話，狀態仍是 running——推論還沒開始。
        if kind == "progress":
            self.meta_var.set(str(payload))
            self._set_status(str(payload), "progress")
            if self._run_guard.busy:
                self.root.after(80, self._poll_worker)
            return

        try:
            if kind == "ok":
                self._last_fetch_info = payload.get("fetch_info")
                self._current_result = payload
                self._absorb_result(payload)
                self._apply_result(payload)
                summary = payload["summary"]
                self._run_guard.finish(L.RUN_DONE)
                self._set_status(
                    f"推論完成 · {summary['n_segments']} 段 · {summary['n_days']} 交易日"
                    f"{_fetch_status_note(payload.get('fetch_info'))}",
                    "done",
                )
            else:
                self._run_guard.fail(payload)
                self._set_status("推論失敗", "error")
                messagebox.showerror("推論失敗", str(payload), parent=self.root)
        except Exception as exc:  # noqa: BLE001 - 套用結果失敗也要看得見
            if self._run_guard.busy:
                self._run_guard.fail(exc)
            self._set_status("推論結果套用失敗", "error")
            messagebox.showerror(
                "推論結果套用失敗",
                f"{type(exc).__name__}: {exc}",
                parent=self.root,
            )
        finally:
            if self._run_guard.busy:
                # 理論上不會走到；真的發生就留下錯誤記錄，不假裝成功。
                self._run_guard.fail(RuntimeError("worker 已結束但狀態未收斂"))
            self._run_guard.reset()
            self._restore_inputs()

    def _redecode(self) -> None:
        if not self._run_guard.try_begin():
            return
        try:
            if self._current_result is None:
                messagebox.showinfo(
                    "尚未推論", "請先執行一次推論，再用同一份結果重新解碼。", parent=self.root
                )
                return
            try:
                weight = L.validate_boundary_weight(self.boundary_var.get())
                granularity = self._granularity_value()
                self.root.update_idletasks()
                result = L.redecode(
                    self._current_result, weight, self.cfg, granularity=granularity
                )
            except Exception as exc:  # noqa: BLE001
                self._set_status("重新解碼失敗", "error")
                messagebox.showerror("重新解碼失敗", str(exc), parent=self.root)
                return
            self._current_result = result
            # redecode 會產生新 dict，抓取註記從上次結果帶回來，重新解碼後不會消失。
            result["fetch_info"] = self._last_fetch_info
            self._absorb_result(result)
            self._apply_result(result)
            summary = result["summary"]
            fine_note = " · 細分模式" if granularity == L.GRANULARITY_FINE else ""
            self._set_status(
                f"已重新解碼 · boundary_weight={summary['boundary_weight']:.2f} · "
                f"{summary['n_segments']} 段{fine_note}"
                f"{_fetch_status_note(result.get('fetch_info'))}",
                "done",
            )
        finally:
            self._run_guard.reset()
            self._restore_inputs()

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
        # 細分模式只在 meta 尾端加一段註記；平衡模式維持原樣。
        granularity_note = (
            " · 細分模式"
            if (summary.get("granularity") or L.GRANULARITY_BALANCED)
            == L.GRANULARITY_FINE
            else ""
        )
        self.meta_var.set(
            f"{period}　·　{summary['n_days']} 交易日　·　"
            f"{summary['model_name']}　·　boundary_weight {summary['boundary_weight']:.2f}"
            f"{granularity_note}"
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
        self._refresh_export_state()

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
        """狀態列；`done`／`error` 不會被之後的 ready／busy 蓋掉（見 status_decision）。"""
        if not L.status_decision(self._status_tone, tone):
            return
        self._status_tone = tone
        self.status_var.set(text)
        colors = {
            "ready": GREEN,
            "done": GREEN,
            "busy": "#C27A1C",
            "progress": "#C27A1C",
            "error": ACCENT,
        }
        self.status_dot.configure(fg=colors.get(tone, MUTED))

    def _restore_inputs(self) -> None:
        """把側欄恢復成可操作（worker 結束、失敗或例外都要走這裡）。"""
        self._set_busy(False)

    def _status_widths(self, text: str) -> tuple[int, int]:
        """狀態列文字的實際寬度，與扣掉圓點／快捷鍵提示後的可用寬度（px）。"""
        font = tkfont.Font(font=self.status_label.cget("font"))
        bar = self.status_label.master
        avail = (
            int(bar.winfo_width())
            - int(self.status_label.winfo_x())
            - int(self.status_hint.winfo_reqwidth())
            - 40  # 提示標籤左右各 20px 的 padx
        )
        return int(font.measure(text)), max(0, avail)

    def _set_busy(self, busy: bool) -> None:
        """只改 UI 元件狀態；忙碌與否由 `_run_guard` 決定，這裡不寫任何旗標。"""
        state = "disabled" if busy else "normal"
        self.infer_button.configure(state=state, cursor="arrow" if busy else "hand2")
        self.redecode_button.configure(state=state)
        if hasattr(self, "granularity_check"):
            self.granularity_check.configure(state=state)
        self.csv_pick_button.configure(state=state)
        self.engine_combo.configure(state="disabled" if busy else "readonly")
        self._sync_fetch_check()
        self._sync_ensemble_check()
        self._refresh_export_state()

    # ------------------------------------------------------------------ #
    # 匯出
    # ------------------------------------------------------------------ #
    def _default_export_dir(self, result=None) -> Path:
        """這次推論的自動匯出資料夾：``outputs/<基金或股票代碼>_<起日>_<迄日>/``。"""
        target = self._current_result if result is None else result
        if target:
            try:
                return L.result_export_folder(target, PROJECT_ROOT / "outputs")
            except ValueError:
                # 缺代碼/日期的異常結果仍可手動挑資料夾，不要因此在這裡擋死。
                pass
        return PROJECT_ROOT / "outputs"

    def _display_dir(self, path) -> str:
        """專案內的資料夾顯示成相對路徑（`outputs\\`），之外的路徑照原樣。"""
        target = Path(path)
        try:
            return str(target.resolve().relative_to(PROJECT_ROOT)) + os.sep
        except (ValueError, OSError):
            return str(target)

    def _fund_token(self) -> str:
        """這次推論對應的基金代碼：基金模式用輸入框，CSV 模式用檔名。"""
        if self.source_var.get() == SOURCE_CSV:
            stem = self._csv_path.stem if self._csv_path is not None else ""
            cleaned = re.sub(r"[^0-9A-Za-z._-]+", "", stem)
            return cleaned or "csv"
        return (self.fund_var.get() or "").strip()

    def _absorb_result(self, result: dict) -> dict:
        """補上 `fund`，匯出檔名才不會因為找不到代碼而失敗。

        `infer()` / `redecode()` 產生的 dict 沒有基金代碼，而
        `predict_logic.suggest_export_path()` 一定要它；所以在結果回到
        主執行緒時補進去，並記在 `_result_fund` 供重新解碼後再補一次。
        """
        if not result.get("fund"):
            token = self._result_fund or self._fund_token()
            if token:
                result["fund"] = token
        self._result_fund = str(result.get("fund") or "")
        return result

    def _hover_export(self, active: bool) -> None:
        if str(self.export_button.cget("state")) != "normal":
            return
        self.export_button.configure(bg=PANEL_SOFT if active else PANEL)
        self.export_frame.configure(
            highlightbackground=ACCENT if active else "#D8D0C1"
        )

    def _refresh_export_state(self) -> None:
        if not hasattr(self, "export_button"):
            return
        ready = self._current_result is not None and not self._busy
        self.export_button.configure(
            state="normal" if ready else "disabled",
            cursor="hand2" if ready else "arrow",
        )
        if hasattr(self, "export_frame"):
            self.export_frame.configure(
                highlightbackground="#D8D0C1" if ready else "#E8E3D8"
            )

    def _on_export_click(self) -> None:
        self._open_export_dialog()

    def _on_export_shortcut(self, _event=None) -> str:
        if self._current_result is None or self._busy:
            return "break"
        self._open_export_dialog()
        return "break"

    def _open_export_dialog(self):
        if self._current_result is None:
            self._set_status("尚無可匯出的結果，請先按 Ctrl+Enter 推論", "error")
            return None
        dialog = self._export_dialog
        if dialog is not None and not dialog._closed:
            try:
                dialog.win.deiconify()
                dialog.win.lift()
                dialog.win.focus_force()
                return dialog
            except tk.TclError:
                self._export_dialog = None
        self._export_dialog = ExportDialog(self)
        return self._export_dialog

    def _run_export_job(
        self,
        result: dict,
        kinds,
        out_dir,
        include_probs: bool = True,
        figure=None,
        cancel=None,
    ) -> dict:
        """在背景執行緒實際寫檔；回傳成功摘要（`written` / `skipped` / `out_dir`）。

        `figure` 必須是呼叫端在 UI 執行緒準備好的**離屏** Figure（見
        `_snapshot_figure()`），worker 不會碰畫面上的 `self.figure`。
        `cancel` 是 `threading.Event`：CSV 逐列檢查，PNG 在存檔前後各檢查一次。
        """
        payload = dict(result)
        if not payload.get("fund"):
            payload["fund"] = self._result_fund or self._fund_token() or "csv"
        out_dir = Path(out_dir)
        kinds = tuple(kinds)
        report = L.export_result(
            payload,
            out_dir=out_dir,
            kinds=kinds,
            include_daily_probs=include_probs,
            cancel=cancel,
        )
        written = [Path(path) for path in report.get("written") or []]
        partial = [Path(path) for path in report.get("partial") or []]
        skipped = [
            str(item) for item in report.get("skipped") or [] if "png" not in str(item)
        ]
        cancelled_at = report.get("cancelled_at")
        if "png" in kinds and not report.get("cancelled"):
            png_path = L.suggest_export_path(payload, "png", out_dir)
            try:
                if L.export_png(figure, png_path, cancel=cancel):
                    written.append(Path(png_path))
                else:
                    skipped.append("png：沒有可匯出的走勢圖")
            except L.ExportCancelled:
                partial.append(Path(png_path))
                cancelled_at = "png"
        elif "png" in kinds:
            skipped.append("png：匯出已取消，未寫圖")
        return {
            "written": written,
            "partial": partial,
            "skipped": skipped,
            "out_dir": out_dir,
            "cancelled": bool(report.get("cancelled")) or cancelled_at == "png",
            "cancelled_at": cancelled_at,
        }

    def _on_export_done(self, payload: dict) -> None:
        written = payload.get("written") or []
        out_dir = payload.get("out_dir") or self._default_export_dir(
            self._current_result
        )
        self._set_status(
            f"已匯出 {len(written)} 個檔案 → {self._display_dir(out_dir)}",
            "done",
        )

    # ------------------------------------------------------------------ #
    # 例外 / 關閉
    # ------------------------------------------------------------------ #
    def _on_tk_exception(self, exc_type, exc_value, _tb) -> None:
        # 例外可能來自 worker 收尾路徑：狀態一定回到 idle，不留下卡住的忙碌。
        if self._run_guard.busy:
            self._run_guard.fail(exc_value)
        self._run_guard.reset()
        self._restore_inputs()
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
            "export": rect(self.export_button),
            "table_rows": len(self.table.get_children()),
        }

    def _assert_visible_layout(self, snap: dict, size: str) -> str:
        button = snap["button"]
        table = snap["table"]
        export = snap["export"]
        problems = []
        if button["h"] < 44:
            problems.append(f"按鈕高度 {button['h']} < 44")
        if export["h"] < 28:
            problems.append(f"匯出按鈕高度 {export['h']} < 28")
        if abs(export["h"] - button["h"]) > 2:
            problems.append(
                f"匯出按鈕高 {export['h']} 與開始推論 {button['h']} 未對齊"
            )
        if export["x"] < button["right"]:
            problems.append(
                f"匯出按鈕左緣 {export['x']} 和開始推論右緣 {button['right']} 重疊"
            )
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
        for name, box in (("按鈕", button), ("表格", table), ("匯出按鈕", export)):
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
            f"export_y={export['y']} export_h={export['h']} "
            f"table_y={table['y']} table_bottom={table['bottom']} "
            f"root_h={snap['root_h']} root_bottom={snap['root_bottom']} "
            f"header_h={snap['header']['h']} stats_h={snap['stats']['h']} "
            f"chart_card_h={snap['chart_card']['h']} table_card_h={snap['table_card']['h']} "
            f"table_h={table['h']} chart_h={snap['chart']['h']} "
            f"footer_h={snap['footer']['h']}"
        )

    def run_selftest(self) -> int:
        checks: list[str] = []
        failures: list[str] = []

        def check(condition, label: str) -> bool:
            checks.append(label)
            if not condition:
                failures.append(label)
            return bool(condition)

        def settle() -> None:
            self.root.update_idletasks()
            self.root.update()

        try:
            settle()
            fund, start, end, nav_df = self._selftest_data()

            # ---- 匯出按鈕：推論前必須 disabled -------------------------- #
            check(hasattr(self, "export_button"), "匯出按鈕存在")
            check(
                str(self.export_button.cget("state")) == "disabled",
                "推論前匯出按鈕 disabled",
            )
            check(bool(self.root.bind("<Control-e>")), "root 綁定 Ctrl+E")
            check(
                "Ctrl+E 匯出" in str(self.status_hint.cget("text")),
                "狀態列提示含 Ctrl+E 匯出",
            )
            before_dialogs = self.dialogs_open
            self._on_export_shortcut()
            settle()
            check(
                self.dialogs_open == before_dialogs,
                "無結果時 Ctrl+E 不會開對話框",
            )

            lo, hi = L.parse_date_range(start, end)
            window = f"{fund}_{lo:%Y%m%d}_{hi:%Y%m%d}"

            self.source_var.set(SOURCE_FUND)
            self._on_source_change()
            self.fund_var.set(fund)
            self.start_var.set(f"{lo:%Y-%m-%d}")
            self.end_var.set(f"{hi:%Y-%m-%d}")
            self.engine_var.set(L.ENGINE_LABELS[L.ENGINE_STAGE2])
            self._on_engine_change()

            # ---- 即時抓取 checkbox ------------------------------------ #
            check(hasattr(self, "fetch_check"), "即時抓取 checkbox 存在")
            check(bool(self.fetch_var.get()), "即時抓取預設勾選")
            fetch_request = self._request()
            check(
                isinstance(fetch_request, dict) and "allow_fetch" in fetch_request,
                "_request() 含 allow_fetch",
            )
            check(
                fetch_request.get("allow_fetch") is True,
                "allow_fetch 反映勾選狀態",
            )
            self.source_var.set(SOURCE_CSV)
            self._on_source_change()
            settle()
            check(
                str(self.fetch_check.cget("state")) == "disabled",
                "CSV 模式即時抓取 checkbox disabled",
            )
            self.source_var.set(SOURCE_FUND)
            self._on_source_change()
            settle()
            check(
                str(self.fetch_check.cget("state")) == "normal",
                "基金模式即時抓取 checkbox 可用",
            )

            # ---- 3 種子平均（ensemble）勾選項 ------------------------- #
            ensemble_check = getattr(self, "ensemble_check", None)
            check(ensemble_check is not None, "3 種子平均 checkbox 存在")
            check(
                ensemble_check is not None
                and str(ensemble_check.cget("state")) == "normal",
                "Stage 2 時 3 種子平均 checkbox 可用",
            )
            check(self.ensemble_var.get() is False, "3 種子平均預設未勾選")
            check(
                str(self.browse_button.cget("state")) == "normal",
                "未勾選 3 種子平均時瀏覽鈕可用",
            )
            self.ensemble_var.set(True)
            self._on_ensemble_change()
            settle()
            check(self.ensemble_var.get() is True, "3 種子平均可勾選")
            check(
                str(self.browse_button.cget("state")) == "disabled",
                "勾選 3 種子平均時瀏覽鈕 disabled",
            )
            check(
                str(self.model_path_label.cget("state")) == "disabled",
                "勾選 3 種子平均時權重欄 disabled（仍可見）",
            )
            ensemble_request = self._request()
            check(
                ensemble_request.get("ensemble") is True
                and bool(ensemble_request.get("model_path")),
                "_request() 帶 ensemble=True 且仍附權重檔",
            )
            self.ensemble_var.set(False)
            self._on_ensemble_change()
            settle()
            check(
                str(self.browse_button.cget("state")) == "normal",
                "取消勾選後瀏覽鈕恢復",
            )
            check(
                str(self.model_path_label.cget("state")) == "normal",
                "取消勾選後權重欄恢復",
            )
            self.engine_var.set(L.ENGINE_LABELS[L.ENGINE_STAGE1])
            self._on_engine_change()
            settle()
            check(
                str(self.ensemble_check.cget("state")) == "disabled",
                "Stage 1 時 3 種子平均 checkbox disabled",
            )
            self.engine_var.set(L.ENGINE_LABELS[L.ENGINE_STAGE2])
            self._on_engine_change()
            settle()
            self.ensemble_var.set(True)
            self._on_ensemble_change()
            settle()
            self.engine_var.set(L.ENGINE_LABELS[L.ENGINE_STAGE1])
            self._on_engine_change()
            settle()
            check(
                self.ensemble_var.get() is False,
                "勾選中切到 Stage 1 會自動取消 3 種子平均",
            )
            stage1_request = self._request()
            check(
                stage1_request.get("ensemble") is False,
                "Stage 1 的請求不會帶 ensemble（不觸發 ValueError）",
            )
            self.engine_var.set(L.ENGINE_LABELS[L.ENGINE_STAGE2])
            self._on_engine_change()
            settle()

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
            self._absorb_result(result)
            self._apply_result(result)
            # ---- 粒度模式：細分（更多切點、短趨勢更敏感） -------------- #
            gran_check = getattr(self, "granularity_check", None)
            check(gran_check is not None, "細分模式 checkbox 存在")
            check(
                gran_check is not None
                and "細分模式" in str(gran_check.cget("text")),
                "細分模式 checkbox 文字含「細分模式」",
            )
            check(self.granularity_var.get() is False, "細分模式預設未勾選")
            check(
                str(gran_check.cget("state")) == "normal",
                "細分模式 checkbox 可用",
            )
            check(
                self._request().get("granularity") == L.GRANULARITY_BALANCED,
                "_request() 未勾選時帶 granularity=balanced",
            )
            self.granularity_var.set(True)
            settle()
            check(
                self._request().get("granularity") == L.GRANULARITY_FINE,
                "_request() 勾選時帶 granularity=fine",
            )
            # 低權重 + 細分：生效權重抬到 FINE_DECODE 的 0.08，
            # 但輸入框保留使用者填的 0.05（不自動改寫）。
            self.boundary_var.set("0.05")
            fine_weight = L.validate_boundary_weight("0.05")
            fine_result = L.infer(
                nav_df,
                L.ENGINE_STAGE2,
                self.model_path_vars[L.ENGINE_STAGE2].get(),
                self.cfg,
                boundary_weight=fine_weight,
                gold_df=gold_df,
                gold_note=gold_note,
                granularity=self._granularity_value(),
            )
            self._current_result = fine_result
            self._absorb_result(fine_result)
            self._apply_result(fine_result)
            settle()
            fine_summary = fine_result["summary"]
            check(
                fine_summary.get("granularity") == L.GRANULARITY_FINE,
                "細分推論 summary 標記 granularity=fine",
            )
            check(
                fine_summary["n_segments"] >= result["summary"]["n_segments"],
                f"細分段數 {fine_summary['n_segments']} ≥ 平衡段數 "
                f"{result['summary']['n_segments']}",
            )
            check(
                "細分模式" in self.meta_var.get(),
                "細分推論後 meta 顯示「細分模式」",
            )
            check(
                abs(
                    float(fine_summary["boundary_weight"])
                    - float(L.FINE_DECODE["boundary_weight"])
                )
                < 1e-9,
                "細分推論的生效權重是 0.08",
            )
            check(
                "boundary_weight 0.08" in self.meta_var.get(),
                "細分推論 meta 顯示實際生效權重 0.08",
            )
            check(
                self.boundary_var.get() == "0.05",
                "細分模式不改寫邊界權重輸入值",
            )
            # 重新解碼也要吃 granularity（同一份機率，不重跑模型）。
            self._redecode()
            settle()
            check(
                self._current_result["summary"].get("granularity")
                == L.GRANULARITY_FINE
                and "細分模式" in self.meta_var.get(),
                "重新解碼沿用細分模式",
            )
            # 還原平衡模式，後面的匯出／版面檢查仍以平衡結果為準。
            self.granularity_var.set(False)
            self.boundary_var.set(f"{weight:.2f}")
            self._current_result = result
            self._absorb_result(result)
            self._apply_result(result)
            settle()
            check(
                "細分模式" not in self.meta_var.get(),
                "平衡模式 meta 不加「細分模式」",
            )
            # ---- 勾選狀態跨「重新解碼」保留（redecode 不重跑模型） ------ #
            self.ensemble_var.set(True)
            self._on_ensemble_change()
            settle()
            self._redecode()
            settle()
            check(
                self.ensemble_var.get() is True
                and str(self.ensemble_check.cget("state")) == "normal",
                "重新解碼後 3 種子平均勾選保留",
            )
            self.ensemble_var.set(False)
            self._on_ensemble_change()
            settle()
            # ---- 抓取註記只走狀態列，meta 列留給資料／模型／解碼 ---------- #
            fetch_note = _fetch_status_note(
                {"fetched": True, "source_used": "eastmoney", "from_cache": False}
            )
            fetch_cache_note = _fetch_status_note(
                {"fetched": True, "source_used": "akshare", "from_cache": True}
            )
            fetch_warn_note = _fetch_status_note(
                {"fetched": False, "warning": "eastmoney 連線逾時；akshare 也失敗"}
            )
            # 最寬的實際字串：段數／交易日取 3–4 位數，尾端用「快取」那一版。
            worst_status = (
                "推論完成 · 999 段 · 9999 交易日" + fetch_cache_note
            )
            self.root.geometry("1000x700")
            self.status_var.set(worst_status)
            settle()
            text_px, avail_px = self._status_widths(worst_status)
            bar = self.status_label.master
            hint_inside = (
                self.status_hint.winfo_rootx() + self.status_hint.winfo_width()
                <= bar.winfo_rootx() + bar.winfo_width()
            )
            check(
                fetch_note == " · 已即時抓取（js）"
                and fetch_cache_note == " · 已即時抓取（快取 ak）"
                and fetch_warn_note == " · 抓取失敗，已用本機資料"
                and len(fetch_warn_note.strip(" ·")) <= 18
                and _fetch_status_note(None) == ""
                and "抓取" not in self.meta_var.get()
                and text_px <= avail_px
                and hint_inside,
                "抓取註記走狀態列尾端、meta 列不含（新抓／快取／回退／無；"
                f"1000×700 {text_px}/{avail_px}px）",
            )
            self.root.geometry("1100x760")
            settle()
            self._set_status(
                f"SELFTEST · {result['summary']['n_segments']} 段 · "
                f"{result['summary']['n_days']} 交易日",
                "done",
            )
            settle()

            # ---- 推論後：按鈕啟用、結果補上基金代碼 -------------------- #
            check(
                str(self.export_button.cget("state")) == "normal",
                "推論後匯出按鈕 normal",
            )
            check(bool(result.get("fund")), "結果已補上基金代碼")

            # 用真正的 Ctrl+E 熱鍵開一次，確認整條路徑都通。
            self.root.event_generate("<Control-e>")
            settle()
            check(self.dialogs_open == 1, "Ctrl+E 熱鍵開出匯出對話框")
            dialog = self._export_dialog
            settle()
            check(dialog is not None and self.dialogs_open == 1, "能開啟匯出對話框")
            opened = bool(dialog is not None and dialog.win.winfo_exists())
            check(opened, "對話框視窗存在")
            if not opened:
                raise RuntimeError("匯出對話框沒有建立成功")

            check(dialog.win.title() == "匯出辨識結果", "對話框標題正確")
            width = int(dialog.win.winfo_width())
            check(460 <= width <= 520, f"對話框寬度 {width}px 在 460–520")
            check(
                dialog.summary_fund_text == fund,
                "摘要卡顯示基金代碼",
            )
            meta = dialog.summary_meta_text
            check(
                "段" in meta and "交易日" in meta and "boundary_weight" in meta,
                "摘要卡顯示段數／交易日／權重",
            )
            check(
                len(dialog.vars) == 4 and all(var.get() for var in dialog.vars.values()),
                "四個格式預設全勾",
            )
            check(
                all(
                    str(chk.cget("state")) in ("normal", "active")
                    for chk in dialog.checks.values()
                ),
                "四個勾選項可用",
            )
            check(dialog.probs_var.get() is True, "包含逐日機率預設勾選")
            check(
                str(dialog.probs_check.cget("state")) in ("normal", "active"),
                "逐日機率子選項可用",
            )
            expected_default = L.result_export_folder(
                result, PROJECT_ROOT / "outputs"
            )
            check(
                Path(dialog.out_dir) == expected_default
                and str(dialog.dir_var.get()).endswith(
                    f"outputs{os.sep}"
                    + f"{expected_default.name}{os.sep}"
                ),
                "預設目的地是 outputs/<代碼>_<起日>_<迄日>/",
            )
            check(
                dialog.hint_var.get().startswith("已選 4"),
                "底部顯示已選 4 項",
            )
            form = dialog._read_form()
            check(
                form is not None
                and set(form["kinds"]) == {"segments", "daily", "json", "png"},
                "表單讀到四種格式",
            )
            check(
                dialog._modal or self.root.grab_current() == dialog.win,
                "對話框是 modal（grab_set）",
            )
            check(
                hasattr(dialog, "cancel_button") and hasattr(dialog, "export_button"),
                "對話框有取消與匯出按鈕",
            )
            check(
                str(dialog.export_button.cget("bg")).lower() == ACCENT.lower(),
                "匯出按鈕是主要紅色動作",
            )

            # ---- 實際寫檔到 data/.tmp/gui_export_selftest --------------- #
            export_dir = PROJECT_ROOT / "data" / ".tmp" / "gui_export_selftest"
            if export_dir.exists():
                for old in export_dir.iterdir():
                    if old.is_file():
                        old.unlink()
            export_dir.mkdir(parents=True, exist_ok=True)
            dialog.out_dir = export_dir
            dialog.dir_var.set(self._display_dir(export_dir))
            check(
                "gui_export_selftest" in dialog.dir_var.get(),
                "目的地可切到自訂資料夾",
            )

            dialog._do_export()
            settle()
            guard = 1200
            while dialog._exporting and guard > 0:
                settle()
                time.sleep(0.02)
                guard -= 1
            check(not dialog._exporting, "背景匯出流程結束（未卡住）")
            settle()

            files = sorted(p for p in export_dir.iterdir() if p.is_file())
            csvs = [p for p in files if p.suffix.lower() == ".csv"]
            jsons = [p for p in files if p.suffix.lower() == ".json"]
            pngs = [p for p in files if p.suffix.lower() == ".png"]
            check(len(csvs) == 2, f"產出 2 個 CSV（實際 {len(csvs)}）")
            check(len(jsons) == 1, f"產出 1 個 JSON（實際 {len(jsons)}）")
            check(len(pngs) == 1, f"產出 1 個 PNG（實際 {len(pngs)}）")
            check(
                bool(files) and all(p.stat().st_size > 0 for p in files),
                "所有匯出檔案都非空",
            )

            seg_csv = next(
                (p for p in csvs if _csv_header(p).startswith("segment_id")), None
            )
            daily_csv = next(
                (p for p in csvs if _csv_header(p).startswith("date,")), None
            )
            check(seg_csv is not None, "分段明細 CSV 存在")
            check(daily_csv is not None, "逐日資料 CSV 存在")
            if seg_csv is not None:
                check(
                    _csv_header(seg_csv)
                    == "segment_id,fund,start_date,end_date,label,span_days,"
                    "direction_share,mean_boundary_prob",
                    "分段 CSV 欄位正確",
                )
            if daily_csv is not None:
                check(
                    _csv_header(daily_csv)
                    == "date,nav,log_nav,label,p_up,p_down,p_range,p_boundary",
                    "逐日 CSV 含機率欄位",
                )
                with daily_csv.open("r", encoding="utf-8-sig") as handle:
                    rows = sum(1 for _ in handle)
                check(rows > 100, f"逐日 CSV 有 {rows} 列（含表頭）")
            if jsons:
                doc = json.loads(jsons[0].read_text(encoding="utf-8"))
                check(
                    (doc.get("window") or {}).get("fund") == fund,
                    "JSON 內的基金代碼正確",
                )
                check(
                    len(doc.get("segments") or []) == result["summary"]["n_segments"],
                    "JSON 段數和結果一致",
                )
                check(
                    abs(
                        float((doc.get("config") or {}).get("boundary_weight") or 0)
                        - float(result["boundary_weight"])
                    )
                    < 1e-9,
                    "JSON 記錄 boundary_weight",
                )
            if pngs:
                head = pngs[0].read_bytes()[:8]
                check(head == b"\x89PNG\r\n\x1a\n", "PNG 檔頭正確")
                check(pngs[0].stat().st_size > 1000, "PNG 有實際內容")

            # ---- 對話框的成功回饋 ------------------------------------- #
            check(
                bool(dialog.success_box.winfo_manager()),
                "對話框顯示成功摘要",
            )
            check(
                not dialog.error_label.winfo_manager(),
                "對話框沒有錯誤訊息",
            )
            check(
                "4" in str(dialog.success_title.cget("text")),
                "成功標題列出檔案數",
            )
            check(
                len(dialog.files_box.winfo_children()) == 4,
                "成功摘要列出四個檔名",
            )
            check(
                "gui_export_selftest" in dialog.hint_var.get(),
                "對話框底部顯示目的地",
            )
            check(
                "已匯出 4 個檔案" in self.status_var.get(),
                "狀態列回報已匯出 4 個檔案",
            )
            check(
                bool(getattr(dialog, "_last_dir", None)),
                "記住最後匯出的資料夾",
            )

            # ---- 檔名清單的截斷規則 ----------------------------------- #
            many = [Path(f"f{index}.csv") for index in range(8)]
            lines = _export_file_lines(many)
            check(
                len(lines) == 6 and lines[-1] == "…",
                "檔名清單最多 5 行加一個…",
            )
            check(
                len(_export_file_lines(many[:3])) == 3,
                "檔名少於 5 個不加…",
            )

            # ---- 出錯時在對話框紅字顯示原因 ---------------------------- #
            dialog._show_error("模擬失敗：資料夾沒有寫入權限")
            settle()
            check(
                dialog.error_label.winfo_ismapped(),
                "出錯時對話框顯示錯誤區塊",
            )
            check(
                "模擬失敗" in dialog.error_label.cget("text"),
                "錯誤訊息內容直接寫在對話框",
            )
            check(
                not dialog.success_box.winfo_ismapped(),
                "出錯時收起成功摘要",
            )
            check(
                dialog.export_button.cget("state") == "normal",
                "出錯後匯出鈕仍可再試一次",
            )

            # ---- 關閉對話框 ------------------------------------------- #
            dialog.close()
            settle()
            check(self.dialogs_open == 0, "關閉後對話框計數歸零")
            check(self._export_dialog is None, "關閉後清掉對話框參照")
            check(
                str(self.export_button.cget("state")) == "normal",
                "關閉對話框後匯出按鈕仍可用",
            )

            run_button = self.run_button
            trigger_before = self._run_entry_calls
            # 按鈕必須真的走 _on_run；先搶下 guard 擋住真正推論，只驗證入口。
            taken = self._run_guard.try_begin()
            try:
                run_button.invoke()
            finally:
                self._run_guard.reset()
            check(taken, "guard 可被單一執行者搶下")
            button_called = self._run_entry_calls > trigger_before
            check(button_called, "開始推論按鈕呼叫 _on_run")
            check(
                bool(self.root.bind("<Control-Return>")) and bool(self.root.bind("<Return>")),
                "root 綁定 Enter / Ctrl+Enter",
            )

            # ---- 版面：1100×760 與 minsize 1000×700 ------------------- #
            self.root.geometry("1100x760")
            settle()
            snap_1100 = self._layout_snapshot()
            line_1100 = self._assert_visible_layout(snap_1100, "1100x760")
            check(True, "1100x760 版面無裁切")

            self.root.geometry("1000x700")
            settle()
            snap_1000 = self._layout_snapshot()
            line_1000 = self._assert_visible_layout(snap_1000, "1000x700")
            check(True, "1000x700 版面無裁切")

            self.root.geometry("1100x760")
            settle()
            check(
                snap_1100["table_rows"] >= 5,
                f"表格有 {snap_1100['table_rows']} 列（≥5）",
            )
        except Exception as exc:  # noqa: BLE001 - selftest 要一句清楚的原因
            print(
                f"SELFTEST FAILED: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            for label in failures:
                print(f"  - FAIL: {label}", file=sys.stderr, flush=True)
            return 1

        if failures:
            for label in failures:
                print(f"  - FAIL: {label}", file=sys.stderr, flush=True)
            print(
                f"SELFTEST FAILED: {len(failures)}/{len(checks)} checks",
                file=sys.stderr,
                flush=True,
            )
            return 1

        counts = result["summary"]["label_counts"]
        print(
            "SELFTEST OK "
            f"windows={window} "
            f"segments={result['summary']['n_segments']} "
            f"days={result['summary']['n_days']} "
            f"labels=up={counts['up']} down={counts['down']} range={counts['range']} "
            f"export_dir={self._display_dir(export_dir)} "
            f"files={len(files)} "
            f"table_height={snap_1100['table']['h']} "
            f"chart_height={snap_1100['chart']['h']} "
            f"export_button_h={snap_1100['export']['h']} "
            f"{line_1100} {line_1000}",
            flush=True,
        )
        print(f"ALL PASS: {len(checks)} checks", flush=True)
        return 0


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
