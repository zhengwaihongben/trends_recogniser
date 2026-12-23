#!/usr/bin/env python
"""股票 v3 趨勢識別桌面推論畫面。

和 ``tools/predict_gui.py`` 同一套操作習慣（基金/CSV 模式、推論、重新解碼、
匯出），但引擎固定是本次訓練的股票混合模型：

* dense 方向/邊界網路（``artifacts/stock/dense_seed*_params.npz``）
* 段分類器（``artifacts/stock/segment_clf_seed*.pkl``）
* 股票解碼器設定（``config.stock.toml`` 的 ``[stock_decode]``）

用法::

    python tools/predict_stock_gui.py
    python tools/predict_stock_gui.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
for path in (str(ROOT), str(TOOLS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import predict_gui as G  # noqa: E402
import predict_logic as L  # noqa: E402
import predict_stock_logic as S  # noqa: E402
from predict_gui import (  # noqa: E402
    ACCENT,
    ACCENT_DARK,
    BG,
    INK,
    LINE,
    MUTED,
    NAVY,
    PANEL,
    PANEL_SOFT,
    SOURCE_CSV,
    SOURCE_FUND,
    PredictApp,
    _enable_windows_dpi,
)

TITLE = "股票趨勢識別 — v3 推論"
DEFAULT_FUND = "002415"
DEFAULT_START = "2010-05-28"
DEFAULT_END = "2012-12-31"

# 走勢圖顯示視窗：以「交易日數」計，讓使用者放大查看每段趨勢。
MIN_VIEW_BARS = 10
#: 下拉選單的快速視窗大小；`None` 代表全部。
ZOOM_PRESETS: dict[str, int | None] = {
    "全部": None,
    "250 交易日": 250,
    "120 交易日": 120,
    "60 交易日": 60,
    "20 交易日": 20,
}
ZOOM_CUSTOM = "自訂"
#: 鼠標距離 NAV 走勢線多少像素內才顯示當日價格提示。
HOVER_PIXEL_TOLERANCE = 18.0


class StockPredictApp(PredictApp):
    """把 predict_gui 的輸入/流程換成股票 v3 模型；其餘（畫圖、表格、匯出）
    沿用 PredictApp。"""

    # ------------------------------------------------------------------ #
    # 視窗 / 變數
    # ------------------------------------------------------------------ #
    def _configure_window(self) -> None:
        super()._configure_window()
        self.root.title(TITLE)

    def _make_variables(self) -> None:
        super()._make_variables()
        self.source_var.set(SOURCE_FUND)
        self.fetch_var.set(True)
        self.ensemble_var.set(True)
        self.fund_var.set(DEFAULT_FUND)
        self.start_var.set(DEFAULT_START)
        self.end_var.set(DEFAULT_END)
        self.boundary_var.set(f"{S.default_boundary_weight(self.cfg):.2f}")
        self.model_dir_var = tk.StringVar(
            value=S.display_model_dir(S.DEFAULT_MODEL_DIR)
        )
        self.model_info_var = tk.StringVar(value="")
        # 走勢圖顯示視窗狀態：`_view_span=None` 表示全部交易日；
        # `_view_end` 是可見範圍右緣（不含）在 nav_df 的位置。
        self._view_span: int | None = None
        self._view_end = 0
        self._drag_state: dict | None = None
        self._zoom_syncing = False
        self._hover_annotation = None
        self._hover_vline = None
        self._hover_point = None
        self._hover_index: int | None = None
        self.zoom_preset_var = tk.StringVar(value="全部")
        self.zoom_days_var = tk.StringVar(value="—")
        self.zoom_info_var = tk.StringVar(value="尚未推論")
        self.chart_title_var = tk.StringVar(value="走勢與預測分段")

    def _selected_engine(self) -> str:
        return S.ENGINE_STOCK

    def _ensemble_active(self) -> bool:
        """股票模式沒有 Stage 1/Stage 2 之分，勾了就是多種子平均。"""
        return bool(self.ensemble_var.get())

    def _granularity_value(self) -> str:
        return L.GRANULARITY_BALANCED

    # ------------------------------------------------------------------ #
    # 版面：標頭 / 側欄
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
            text="股票趨勢識別",
            bg=NAVY,
            fg="#F8F3E8",
            font=(self.ui_font, 20, "bold"),
        ).pack(side="left")
        badge = tk.Frame(title_row, bg=ACCENT)
        badge.pack(side="left", padx=(12, 0), pady=(3, 0))
        tk.Label(
            badge,
            text=" v3 推論 ",
            bg=ACCENT,
            fg="#FFF8F1",
            font=(self.ui_font, 8, "bold"),
        ).pack(pady=2)
        tk.Label(
            title_box,
            text="dense 找邊界、段分類器判讀上漲／下跌／盤整",
            bg=NAVY,
            fg="#AEB8C1",
            font=(self.ui_font, 9),
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(header, bg=NAVY)
        right.grid(row=0, column=1, sticky="e", padx=26, pady=18)
        tk.Label(
            right,
            text="STOCK MODEL V3 · LOCAL",
            bg=NAVY,
            fg="#8F9BA6",
            font=(self.mono_font, 8),
        ).pack(anchor="e")
        tk.Label(
            right,
            text="本次訓練模型 · 本機執行",
            bg=NAVY,
            fg="#D8D4C9",
            font=(self.ui_font, 9),
        ).pack(anchor="e", pady=(3, 0))

        tk.Frame(self.root, bg=ACCENT, height=2).grid(
            row=0, column=0, sticky="sew"
        )

    def _build_sidebar(self, sidebar: tk.Frame) -> None:
        # ---- footer：開始推論 / 匯出 ---------------------------------- #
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
        footer.grid_columnconfigure(0, weight=1)
        self.infer_button.grid(row=0, column=0, sticky="ew")
        self.run_button = self.infer_button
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

        # ---- 可捲動內容 --------------------------------------------- #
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

        # ---- 01 資料來源 ---------------------------------------------- #
        self._section_heading(content, "01", "資料來源", "YYYY-MM-DD / YYYYMMDD")
        source_row = tk.Frame(content, bg=PANEL)
        source_row.pack(fill="x")
        ttk.Radiobutton(
            source_row,
            text="股票代碼＋日期",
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
        self.fetch_check = ttk.Checkbutton(
            content,
            text="本機沒有時即時抓取股價（需網路）",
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
        self._field_label(self.fund_frame, "股票代碼（600519 / AAPL / SH000001）").grid(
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
            text="股價 CSV（date, nav／close）",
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

        # ---- 02 模型 -------------------------------------------------- #
        tk.Frame(content, bg=LINE, height=1).pack(fill="x", pady=(2, 2))
        self._section_heading(content, "02", "本次訓練模型", "STOCK V3")
        weight_head = tk.Frame(content, bg=PANEL)
        weight_head.pack(fill="x", pady=(3, 2))
        tk.Label(
            weight_head,
            text="模型資料夾",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
            anchor="w",
        ).pack(side="left")
        self.ensemble_check = ttk.Checkbutton(
            weight_head,
            text="全部種子平均",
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
            textvariable=self.model_dir_var,
            bg=PANEL_SOFT,
            fg="#4D5862",
            disabledforeground="#A8A29A",
            font=(self.mono_font, 8),
            anchor="w",
            justify="left",
            wraplength=190,
        )
        self.model_path_label.pack(fill="x", padx=8, pady=4)
        self.browse_button = self._small_button(
            path_row, "瀏覽", self._browse_model
        )
        self.browse_button.configure(disabledforeground="#A8A29A")
        self.browse_button.grid(row=0, column=1, padx=(6, 0))
        tk.Label(
            content,
            textvariable=self.model_info_var,
            bg=PANEL,
            fg="#7C858D",
            font=(self.ui_font, 8),
            anchor="w",
            justify="left",
            wraplength=270,
        ).pack(fill="x", pady=(3, 0))

        # ---- 03 解碼 -------------------------------------------------- #
        tk.Frame(content, bg=LINE, height=1).pack(fill="x", pady=(3, 3))
        self._section_heading(content, "03", "解碼")
        weight_row = tk.Frame(content, bg=PANEL)
        weight_row.pack(fill="x")
        tk.Label(
            weight_row,
            text="邊界權重 λ_b（0–10）",
            bg=PANEL,
            fg=INK,
            font=(self.ui_font, 9),
        ).pack(side="left")
        self.boundary_spin = ttk.Spinbox(
            weight_row,
            from_=S.MIN_BOUNDARY_WEIGHT,
            to=S.MAX_BOUNDARY_WEIGHT,
            increment=0.5,
            textvariable=self.boundary_var,
            width=6,
            justify="center",
            font=(self.mono_font, 9),
            format="%.2f",
        )
        self.boundary_spin.pack(side="right")
        tk.Label(
            content,
            text=(
                f"預設 {S.default_boundary_weight(self.cfg):.2f}"
                "（config.stock.toml · [stock_decode]）"
            ),
            bg=PANEL,
            fg="#7C858D",
            font=(self.ui_font, 7),
            anchor="w",
        ).pack(fill="x", pady=(2, 2))
        self.redecode_button = self._small_button(
            content, "重新解碼（套用新 λ_b，不重跑模型）", self._redecode
        )
        self.redecode_button.pack(fill="x", pady=(2, 0))
        tk.Label(
            content,
            text="提示：λ_b=4.00 與 λ_b=2.00 的結果可能不同，重新解碼只重跑 DP。",
            bg=PANEL,
            fg="#7C858D",
            font=(self.ui_font, 7),
            anchor="w",
            justify="left",
            wraplength=270,
        ).pack(fill="x", pady=(4, 0))
        self._sync_ensemble_check()
        self._bind_sidebar_wheel(content)

    # ------------------------------------------------------------------ #
    # 走勢圖顯示視窗（縮放 / 平移）
    # ------------------------------------------------------------------ #
    def _build_workspace(self, workspace: tk.Frame) -> None:
        super()._build_workspace(workspace)
        hint = getattr(self, "chart_hint", None)
        if hint is not None:
            hint.configure(text="滾輪縮放 · 拖曳平移 · 雙擊還原")
        title_label = getattr(self, "chart_title_label", None)
        if title_label is not None:
            title_label.configure(textvariable=self.chart_title_var)
        self._build_zoom_bar()
        # 點表格任一列，圖表直接放大到該段前後文，方便逐段檢查。
        self.table.bind("<<TreeviewSelect>>", self._on_table_select, add="+")
        self.canvas.mpl_connect("scroll_event", self._on_chart_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_chart_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_chart_drag)
        self.canvas.mpl_connect("motion_notify_event", self._on_chart_hover)
        self.canvas.mpl_connect("figure_leave_event", self._on_chart_leave)
        self.canvas.mpl_connect("button_release_event", self._on_chart_release)
        self._update_zoom_controls()

    def _build_zoom_bar(self) -> None:
        canvas_widget = self.canvas.get_tk_widget()
        bar = tk.Frame(self.chart_card, bg=PANEL)
        bar.pack(fill="x", padx=14, pady=(4, 0), before=canvas_widget)
        self.zoom_bar = bar
        tk.Label(
            bar,
            text="顯示視窗",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 8),
        ).pack(side="left")
        self.zoom_preset = ttk.Combobox(
            bar,
            textvariable=self.zoom_preset_var,
            values=tuple(ZOOM_PRESETS) + (ZOOM_CUSTOM,),
            state="readonly",
            width=9,
            font=(self.ui_font, 8),
        )
        self.zoom_preset.pack(side="left", padx=(5, 4))
        self.zoom_preset.bind("<<ComboboxSelected>>", self._on_zoom_preset)
        self.zoom_out_button = self._small_button(bar, "−", self._zoom_out)
        self.zoom_in_button = self._small_button(bar, "＋", self._zoom_in)
        self.zoom_prev_button = self._small_button(bar, "◀", self._zoom_prev)
        self.zoom_next_button = self._small_button(bar, "▶", self._zoom_next)
        for button in (
            self.zoom_out_button,
            self.zoom_in_button,
            self.zoom_prev_button,
            self.zoom_next_button,
        ):
            button.configure(padx=6, pady=2)
            button.pack(side="left", padx=(0, 2))
        self.zoom_days_spin = ttk.Spinbox(
            bar,
            from_=MIN_VIEW_BARS,
            to=100000,
            increment=10,
            width=5,
            textvariable=self.zoom_days_var,
            justify="center",
            font=(self.mono_font, 8),
            command=self._on_zoom_days_commit,
        )
        self.zoom_days_spin.pack(side="left", padx=(4, 0))
        self.zoom_days_spin.bind("<Return>", self._on_zoom_days_commit)
        self.zoom_days_spin.bind("<KP_Enter>", self._on_zoom_days_commit)
        self.zoom_days_spin.bind("<FocusOut>", self._on_zoom_days_commit)
        tk.Label(
            bar,
            text="日",
            bg=PANEL,
            fg=MUTED,
            font=(self.ui_font, 7),
        ).pack(side="left", padx=(2, 0))
        self.zoom_info_label = tk.Label(
            bar,
            textvariable=self.zoom_info_var,
            bg=PANEL,
            fg="#7C858D",
            font=(self.ui_font, 7),
        )
        self.zoom_info_label.pack(side="right")

    def _clamp_span(self, value, n: int) -> int:
        if n <= 0:
            return 0
        if n <= MIN_VIEW_BARS:
            return n
        return max(MIN_VIEW_BARS, min(n, int(value)))

    def _view_bounds(self, n: int) -> tuple[int, int, int]:
        if n <= 0:
            return 0, 0, 0
        span = n if self._view_span is None else self._clamp_span(self._view_span, n)
        end = self._view_end if self._view_end else n
        end = max(span, min(n, int(end)))
        return span, end - span, end

    def _apply_view_to_axes(self, ax, result: dict) -> tuple[int, int, int]:
        index = pd.DatetimeIndex(result["nav_df"].index)
        n = len(index)
        if n == 0:
            return 0, 0, 0
        span, start, end = self._view_bounds(n)
        half_day = pd.Timedelta(hours=12)
        ax.set_xlim(
            pd.Timestamp(index[start]) - half_day,
            pd.Timestamp(index[end - 1]) + half_day,
        )
        column = "nav" if self._price_mode == "nav" else "log_nav"
        values = (
            pd.to_numeric(result["nav_df"][column], errors="coerce")
            .iloc[start:end]
            .dropna()
        )
        if not values.empty:
            lo = float(values.min())
            hi = float(values.max())
            pad = (hi - lo) * 0.06
            if pad <= 0:
                pad = max(abs(hi) * 0.01, 0.01)
            ax.set_ylim(lo - pad, hi + pad)
        return span, start, end

    def _zoom_preset_for(self, span: int, n: int) -> str:
        if span >= n:
            return "全部"
        for label, days in ZOOM_PRESETS.items():
            if days is not None and span == days:
                return label
        return ZOOM_CUSTOM

    def _update_zoom_controls(self) -> None:
        if not hasattr(self, "zoom_preset"):
            return
        result = self._current_result
        if result is None:
            self.zoom_info_var.set("尚未推論")
            self.zoom_preset_var.set("全部")
            self.zoom_days_var.set("—")
            self.zoom_preset.configure(state="disabled")
            self.zoom_days_spin.configure(state="disabled")
            for button in (
                self.zoom_out_button,
                self.zoom_in_button,
                self.zoom_prev_button,
                self.zoom_next_button,
            ):
                button.configure(state="disabled", cursor="arrow")
            return
        n = len(result["nav_df"].index)
        span, start, end = self._view_bounds(n)
        self._zoom_syncing = True
        try:
            self.zoom_days_var.set(str(span))
            self.zoom_info_var.set(f"{span} / {n} 交易日")
            self.zoom_preset_var.set(self._zoom_preset_for(span, n))
        finally:
            self._zoom_syncing = False
        self.zoom_preset.configure(state="readonly")
        self.zoom_days_spin.configure(state="normal", to=max(n, MIN_VIEW_BARS))

        def set_button(button, enabled: bool) -> None:
            button.configure(
                state="normal" if enabled else "disabled",
                cursor="hand2" if enabled else "arrow",
            )

        set_button(self.zoom_out_button, span < n)
        set_button(self.zoom_in_button, span > MIN_VIEW_BARS)
        set_button(self.zoom_prev_button, start > 0 and span < n)
        set_button(self.zoom_next_button, end < n)

    def _refresh_view(self) -> None:
        if self._current_result is None:
            return
        self._apply_view_to_axes(self.ax, self._current_result)
        self._update_zoom_controls()
        self._hide_hover(redraw=False)
        self.canvas.draw_idle()

    def _draw_result(self, result: dict) -> None:
        G._render_result_axes(self.ax, result, price_mode=self._price_mode)
        self._apply_view_to_axes(self.ax, result)
        self._update_zoom_controls()
        self._init_hover_artists()
        self.canvas.draw_idle()

    def _chart_title(self, result: dict) -> str:
        code = str(result.get("stock_code") or "").strip()
        name = str(result.get("stock_name") or "").strip()
        if not code:
            return "走勢與預測分段"
        return f"{code} {name} · 走勢與預測分段" if name else f"{code} · 走勢與預測分段"

    def _apply_result(self, result: dict) -> None:
        self.chart_title_var.set(self._chart_title(result))
        n = len(result["nav_df"].index)
        self._view_span = None
        self._view_end = n
        self._drag_state = None
        self._set_drag_cursor(False)
        super()._apply_result(result)

    def _snapshot_figure(self, result: dict):
        figure = super()._snapshot_figure(result)
        if result is self._current_result and figure.axes:
            self._apply_view_to_axes(figure.axes[0], result)
        title = self._chart_title(result)
        if title != "走勢與預測分段" and figure.axes:
            ax = figure.axes[0]
            x0, y0, width, height = ax.get_position().bounds
            ax.set_position([x0, y0, width, height - 0.085])
            figure.text(
                0.014,
                0.982,
                title,
                ha="left",
                va="top",
                color=INK,
                fontsize=11,
                fontweight="bold",
            )
        return figure

    def _set_span_centered(self, new_span) -> None:
        if self._current_result is None:
            return
        n = len(self._current_result["nav_df"].index)
        if n <= 0:
            return
        span = self._clamp_span(new_span, n)
        _old_span, start, end = self._view_bounds(n)
        center = (start + end - 1) / 2.0
        new_start = int(round(center - (span - 1) / 2.0))
        new_start = max(0, min(new_start, n - span))
        self._view_span = span
        self._view_end = new_start + span
        self._refresh_view()

    def _reset_view(self) -> None:
        if self._current_result is None:
            return
        self._view_span = None
        self._view_end = len(self._current_result["nav_df"].index)
        self._refresh_view()

    def _zoom_by(self, factor: float) -> None:
        if self._current_result is None:
            return
        n = len(self._current_result["nav_df"].index)
        if n <= MIN_VIEW_BARS:
            return
        span, _start, _end = self._view_bounds(n)
        if factor < 1.0:
            if span <= MIN_VIEW_BARS:
                return
            target = max(MIN_VIEW_BARS, int(round(span * factor)))
            if target >= span:
                target = span - 1
        else:
            if span >= n:
                return
            target = min(n, int(round(span * factor)))
            if target <= span:
                target = span + 1
        self._set_span_centered(target)

    def _zoom_in(self) -> None:
        self._zoom_by(0.75)

    def _zoom_out(self) -> None:
        self._zoom_by(1.0 / 0.75)

    def _pan_by(self, steps: int) -> None:
        if self._current_result is None:
            return
        n = len(self._current_result["nav_df"].index)
        span, _start, end = self._view_bounds(n)
        if span >= n:
            return
        new_end = max(span, min(n, end + int(steps)))
        if new_end == end:
            return
        self._view_span = span
        self._view_end = new_end
        self._refresh_view()

    def _zoom_prev(self) -> None:
        if self._current_result is None:
            return
        n = len(self._current_result["nav_df"].index)
        span, _start, _end = self._view_bounds(n)
        self._pan_by(-max(1, int(round(span * 0.25))))

    def _zoom_next(self) -> None:
        if self._current_result is None:
            return
        n = len(self._current_result["nav_df"].index)
        span, _start, _end = self._view_bounds(n)
        self._pan_by(max(1, int(round(span * 0.25))))

    def _on_zoom_preset(self, _event=None) -> None:
        if self._current_result is None:
            return
        choice = self.zoom_preset_var.get()
        if choice == ZOOM_CUSTOM or choice not in ZOOM_PRESETS:
            return
        days = ZOOM_PRESETS[choice]
        if days is None:
            self._reset_view()
        else:
            self._set_span_centered(days)

    def _on_zoom_days_commit(self, _event=None) -> None:
        if self._zoom_syncing or self._current_result is None:
            return
        raw = self.zoom_days_var.get().strip()
        if not raw.isdigit():
            self._update_zoom_controls()
            return
        n = len(self._current_result["nav_df"].index)
        target = self._clamp_span(int(raw), n)
        span, _start, _end = self._view_bounds(n)
        if target == span:
            return
        self._set_span_centered(target)

    def _focus_segment(self, start, end) -> None:
        if self._current_result is None:
            return
        index = pd.DatetimeIndex(self._current_result["nav_df"].index)
        n = len(index)
        if n == 0:
            return
        s = int(index.searchsorted(pd.Timestamp(start), side="left"))
        e = int(index.searchsorted(pd.Timestamp(end), side="right")) - 1
        if s >= n or e < 0:
            return
        s = max(0, min(n - 1, s))
        e = max(s, min(n - 1, e))
        seg_len = e - s + 1
        pad = max(3, int(round(seg_len * 0.25)))
        span = self._clamp_span(seg_len + 2 * pad, n)
        center = (s + e) / 2.0
        new_start = int(round(center - (span - 1) / 2.0))
        new_start = max(0, min(new_start, n - span))
        self._view_span = span
        self._view_end = new_start + span
        self._refresh_view()

    def _on_table_select(self, _event=None) -> None:
        if self._current_result is None:
            return
        selection = self.table.selection()
        if not selection:
            return
        try:
            index = self.table.index(selection[0])
        except tk.TclError:
            return
        segments = self._current_result.get("segments") or []
        if 0 <= index < len(segments):
            start, end, _label = segments[index]
            self._focus_segment(start, end)

    def _on_chart_scroll(self, event) -> None:
        if (
            self._current_result is None
            or getattr(event, "inaxes", None) is not self.ax
            or getattr(event, "xdata", None) is None
        ):
            return
        n = len(self._current_result["nav_df"].index)
        if n <= MIN_VIEW_BARS:
            return
        span, start, _end = self._view_bounds(n)
        factor = 0.8 if getattr(event, "button", "up") == "up" else 1.25
        if factor < 1.0:
            if span <= MIN_VIEW_BARS:
                return
            new_span = max(MIN_VIEW_BARS, int(round(span * factor)))
            if new_span >= span:
                new_span = span - 1
        else:
            if span >= n:
                return
            new_span = min(n, int(round(span * factor)))
            if new_span <= span:
                new_span = span + 1
        if new_span >= n:
            new_start = 0
        else:
            x0, x1 = self.ax.get_xlim()
            frac = 0.5 if x1 == x0 else (float(event.xdata) - x0) / (x1 - x0)
            frac = max(0.0, min(1.0, frac))
            anchor = start + frac * (span - 1)
            new_start = int(round(anchor - frac * (new_span - 1)))
            new_start = max(0, min(new_start, n - new_span))
        self._view_span = new_span
        self._view_end = new_start + new_span
        self._refresh_view()

    def _set_drag_cursor(self, active: bool) -> None:
        try:
            self.canvas.get_tk_widget().configure(cursor="fleur" if active else "")
        except tk.TclError:
            pass

    def _on_chart_press(self, event) -> None:
        if (
            self._current_result is None
            or getattr(event, "inaxes", None) is not self.ax
            or getattr(event, "button", None) != 1
        ):
            return
        if getattr(event, "dblclick", False):
            self._drag_state = None
            self._set_drag_cursor(False)
            self._reset_view()
            return
        self._hide_hover(redraw=False)
        try:
            x = float(event.x)
        except (TypeError, ValueError):
            return
        try:
            width = float(self.ax.get_window_extent().width)
        except Exception:  # noqa: BLE001 - 版面尚未完成時保守取 1
            width = 1.0
        self._drag_state = {"x": x, "end": self._view_end, "width": max(1.0, width)}
        self._set_drag_cursor(True)

    def _on_chart_drag(self, event) -> None:
        state = self._drag_state
        if state is None or self._current_result is None:
            return
        try:
            x = float(event.x)
        except (TypeError, ValueError):
            return
        n = len(self._current_result["nav_df"].index)
        span, _start, end = self._view_bounds(n)
        if span >= n:
            return
        dx = x - state["x"]
        shift = int(round(-dx / state["width"] * span))
        new_end = max(span, min(n, int(state["end"]) + shift))
        if new_end != end:
            self._view_span = span
            self._view_end = new_end
            self._refresh_view()

    def _on_chart_release(self, _event=None) -> None:
        if self._drag_state is None:
            return
        self._drag_state = None
        self._set_drag_cursor(False)

    # ------------------------------------------------------------------ #
    # 鼠標懸停：顯示當日 NAV
    # ------------------------------------------------------------------ #
    def _init_hover_artists(self) -> None:
        self._hover_vline = self.ax.vlines(
            [0.0],
            0.0,
            1.0,
            transform=self.ax.get_xaxis_transform(),
            colors="#274060",
            linewidths=0.7,
            linestyles="dashed",
            alpha=0.65,
            zorder=5,
        )
        self._hover_vline.set_visible(False)
        self._hover_point = self.ax.scatter(
            [],
            [],
            s=32,
            facecolors=[ACCENT],
            edgecolors="white",
            linewidths=1.2,
            visible=False,
            zorder=6,
        )
        self._hover_annotation = self.ax.annotate(
            "",
            xy=(0.0, 0.0),
            xytext=(12, 12),
            textcoords="offset points",
            color=INK,
            fontsize=8,
            zorder=7,
            visible=False,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": PANEL,
                "edgecolor": LINE,
                "linewidth": 0.8,
                "alpha": 0.96,
            },
        )
        self._hover_index = None

    def _hide_hover(self, redraw: bool = True) -> None:
        annotation = getattr(self, "_hover_annotation", None)
        if annotation is None:
            self._hover_index = None
            return
        was_visible = bool(annotation.get_visible())
        annotation.set_visible(False)
        if self._hover_vline is not None:
            self._hover_vline.set_visible(False)
        if self._hover_point is not None:
            self._hover_point.set_visible(False)
        self._hover_index = None
        if redraw and was_visible:
            self.canvas.draw_idle()

    def _on_chart_leave(self, _event=None) -> None:
        self._hide_hover()

    def _on_chart_hover(self, event) -> None:
        if (
            self._current_result is None
            or getattr(event, "inaxes", None) is not self.ax
            or self._drag_state is not None
        ):
            self._hide_hover()
            return
        xdata = getattr(event, "xdata", None)
        ydata = getattr(event, "ydata", None)
        if xdata is None or ydata is None:
            self._hide_hover()
            return
        try:
            event_x = float(event.x)
            event_y = float(event.y)
        except (AttributeError, TypeError, ValueError):
            self._hide_hover()
            return
        annotation = getattr(self, "_hover_annotation", None)
        if (
            annotation is None
            or self._hover_vline is None
            or self._hover_point is None
            or annotation.axes is not self.ax
        ):
            self._init_hover_artists()
        result = self._current_result
        nav = result["nav_df"]
        index = pd.DatetimeIndex(nav.index)
        n = len(index)
        if n == 0:
            self._hide_hover()
            return
        x_values = mdates.date2num(index)
        nav_values = nav["nav"].to_numpy(dtype=float)
        log_values = nav["log_nav"].to_numpy(dtype=float)
        position = int(np.searchsorted(x_values, float(xdata)))
        if position <= 0:
            nearest = 0
        elif position >= n:
            nearest = n - 1
        else:
            left_gap = float(xdata) - float(x_values[position - 1])
            right_gap = float(x_values[position]) - float(xdata)
            nearest = position if right_gap < left_gap else position - 1
        current_y = (
            nav_values[nearest]
            if self._price_mode == "nav"
            else log_values[nearest]
        )
        if not np.isfinite(current_y):
            self._hide_hover()
            return
        point_x, point_y = self.ax.transData.transform(
            (float(x_values[nearest]), float(current_y))
        )
        distance = ((float(point_x) - event_x) ** 2 + (float(point_y) - event_y) ** 2) ** 0.5
        if distance > HOVER_PIXEL_TOLERANCE:
            self._hide_hover()
            return
        if (
            self._hover_index == nearest
            and annotation.get_visible()
        ):
            return
        date_text = index[nearest].strftime("%Y-%m-%d")
        nav_text = f"{float(nav_values[nearest]):.4f}"
        if self._price_mode == "nav":
            text = f"{date_text}\nNAV {nav_text}"
        else:
            text = (
                f"{date_text}\nNAV {nav_text}\n"
                f"log(NAV) {float(log_values[nearest]):.4f}"
            )
        self._hover_vline.set_segments(
            [
                [
                    (float(x_values[nearest]), 0.0),
                    (float(x_values[nearest]), 1.0),
                ]
            ]
        )
        self._hover_vline.set_visible(True)
        self._hover_point.set_offsets(
            [[float(x_values[nearest]), float(current_y)]]
        )
        self._hover_point.set_visible(True)
        self._hover_annotation.xy = (
            float(x_values[nearest]),
            float(current_y),
        )
        self._hover_annotation.set_text(text)
        ax_box = self.ax.get_window_extent()
        offset_x = -12 if point_x > ax_box.x0 + ax_box.width * 0.7 else 12
        offset_y = -14 if point_y > ax_box.y0 + ax_box.height * 0.72 else 14
        self._hover_annotation.set_position((offset_x, offset_y))
        self._hover_annotation.set_ha("right" if offset_x < 0 else "left")
        self._hover_annotation.set_va("top" if offset_y < 0 else "bottom")
        self._hover_annotation.set_visible(True)
        self._hover_index = nearest
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ #
    # 側欄狀態
    # ------------------------------------------------------------------ #
    def _sync_fetch_check(self) -> None:
        widget = getattr(self, "fetch_check", None)
        if widget is None:
            return
        usable = not self._busy and self.source_var.get() == SOURCE_FUND
        try:
            widget.configure(state="normal" if usable else "disabled")
        except tk.TclError:
            pass

    def _sync_ensemble_check(self) -> None:
        widget = getattr(self, "ensemble_check", None)
        if widget is None:
            return
        try:
            widget.configure(state="disabled" if self._busy else "normal")
        except tk.TclError:
            pass
        button = getattr(self, "browse_button", None)
        if button is not None:
            try:
                button.configure(state="disabled" if self._busy else "normal")
            except tk.TclError:
                pass
        info = getattr(self, "model_info_var", None)
        model_dir = getattr(self, "model_dir_var", None)
        if info is not None and model_dir is not None:
            try:
                info.set(
                    S.describe_model_dir(
                        model_dir.get(), ensemble=bool(self.ensemble_var.get())
                    )
                )
            except Exception as exc:  # noqa: BLE001 - 選錯資料夾不要炸 UI
                info.set(f"模型：{type(exc).__name__}: {exc}")

    def _browse_model(self) -> None:
        current = S.resolve_model_dir(self.model_dir_var.get())
        start_dir = current if current.is_dir() else (ROOT / "artifacts")
        path = filedialog.askdirectory(
            parent=self.root,
            title="選擇股票 v3 模型資料夾",
            initialdir=str(start_dir),
            mustexist=True,
        )
        if path:
            self.model_dir_var.set(S.display_model_dir(path))
            self._sync_ensemble_check()

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.infer_button.configure(state=state, cursor="arrow" if busy else "hand2")
        self.redecode_button.configure(state=state)
        self.csv_pick_button.configure(state=state)
        self._sync_fetch_check()
        self._sync_ensemble_check()
        self._refresh_export_state()

    # ------------------------------------------------------------------ #
    # 執行緒
    # ------------------------------------------------------------------ #
    def _request(self) -> dict:
        ensemble = bool(self.ensemble_var.get())
        model_dir = self.model_dir_var.get().strip()
        weight = S.validate_boundary_weight(self.boundary_var.get())
        if self.source_var.get() == SOURCE_FUND:
            fund = self.fund_var.get().strip()
            if not fund:
                raise ValueError("請輸入股票代碼（例如 600519）。")
            lo, hi = L.parse_date_range(self.start_var.get(), self.end_var.get())
            return {
                "source": SOURCE_FUND,
                "fund": fund,
                "start": lo,
                "end": hi,
                "model_dir": model_dir,
                "ensemble": ensemble,
                "boundary_weight": weight,
                "allow_fetch": bool(self.fetch_var.get()),
            }
        if self._csv_df is None:
            raise ValueError("尚未載入 CSV。請先按「選擇 CSV…」。")
        return {
            "source": SOURCE_CSV,
            "nav_df": self._csv_df,
            "csv_path": self._csv_path,
            "model_dir": model_dir,
            "ensemble": ensemble,
            "boundary_weight": weight,
            "allow_fetch": False,
        }

    def _run_worker(self, request: dict) -> None:
        fetch_info = None
        try:
            gold_df = None
            gold_note = None
            actual_code = None
            if request["source"] == SOURCE_FUND:
                nav_df, actual_code, fetch_info = S.load_stock_window(
                    request["fund"],
                    request["start"],
                    request["end"],
                    self.cfg,
                    allow_fetch=bool(request.get("allow_fetch", True)),
                    timeout=15.0,
                    on_fetch=lambda: self._worker_queue.put(
                        ("progress", "正在抓取股價…（首次可能要幾秒）")
                    ),
                )
                gold_df, gold_note = L.load_gold_for_window(
                    actual_code,
                    request["start"],
                    request["end"],
                    cfg=self.cfg,
                )
            else:
                nav_df = request["nav_df"]

            stock_name = ""
            if actual_code:
                stock_name = S.stock_display_name(
                    actual_code,
                    allow_fetch=bool(request.get("allow_fetch", True)),
                    timeout=2.0,
                )
            result = S.infer_stock(
                nav_df,
                request.get("model_dir"),
                self.cfg,
                boundary_weight=request["boundary_weight"],
                gold_df=gold_df,
                gold_note=gold_note,
                ensemble=bool(request.get("ensemble", True)),
                stock_code=actual_code,
                stock_name=stock_name,
            )
            if actual_code:
                result["fund"] = actual_code
            result["fetch_info"] = fetch_info
            self._worker_queue.put(("ok", result))
        except Exception as exc:  # noqa: BLE001 - 背景執行緒不能丟例外給 Tk
            self._worker_queue.put(("error", exc))

    def _redecode(self) -> None:
        if not self._run_guard.try_begin():
            return
        try:
            if self._current_result is None:
                messagebox.showinfo(
                    "尚未推論",
                    "請先執行一次推論，再用同一份結果重新解碼。",
                    parent=self.root,
                )
                return
            try:
                weight = S.validate_boundary_weight(self.boundary_var.get())
                self.root.update_idletasks()
                result = S.redecode_stock(
                    self._current_result, weight, self.cfg
                )
            except Exception as exc:  # noqa: BLE001
                self._set_status("重新解碼失敗", "error")
                messagebox.showerror("重新解碼失敗", str(exc), parent=self.root)
                return
            self._current_result = result
            result["fetch_info"] = self._last_fetch_info
            self._absorb_result(result)
            self._apply_result(result)
            summary = result["summary"]
            self._set_status(
                f"已重新解碼 · boundary_weight={summary['boundary_weight']:.2f}"
                f" · {summary['n_segments']} 段",
                "done",
            )
        finally:
            self._run_guard.reset()
            self._restore_inputs()

    # ------------------------------------------------------------------ #
    # 自測
    # ------------------------------------------------------------------ #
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

        def run_request(request: dict) -> None:
            """在守衛內跑 worker，再把佇列事件交給 _poll_worker。"""
            if not self._run_guard.try_begin():
                raise RuntimeError("selftest 無法取得執行守衛")
            self._set_busy(True)
            self._run_worker(request)
            items = []
            while True:
                try:
                    items.append(self._worker_queue.get_nowait())
                except queue.Empty:
                    break
            for kind, payload in items:
                if kind == "error":
                    self._run_guard.reset()
                    self._restore_inputs()
                    raise RuntimeError(f"worker 失敗：{payload}")
            for item in items:
                self._worker_queue.put(item)
            guard = 200
            while self._run_guard.busy and guard > 0:
                self._poll_worker()
                settle()
                guard -= 1
            if self._run_guard.busy:
                raise RuntimeError("worker 沒有在時限內完成")
            settle()

        try:
            settle()
            check(self.root.title() == TITLE, "視窗標題是股票 v3")
            check(str(self.export_button.cget("state")) == "disabled", "推論前匯出 disabled")
            check(
                str(self.zoom_preset.cget("state")) == "disabled"
                and self.zoom_info_var.get() == "尚未推論",
                "推論前顯示視窗控件 disabled",
            )
            check(self.source_var.get() == SOURCE_FUND, "預設是股票模式")
            check(bool(self.ensemble_var.get()), "全部種子平均預設勾選")
            check(self.fund_var.get() == DEFAULT_FUND, "預設股票代碼")
            default_weight = S.default_boundary_weight(self.cfg)
            check(
                abs(float(self.boundary_var.get()) - default_weight) < 1e-9,
                f"邊界權重預設 {default_weight:.2f}",
            )
            check(
                self.model_dir_var.get().replace("\\", "/").endswith("artifacts/stock"),
                "模型資料夾預設 artifacts/stock",
            )
            check(
                str(self.ensemble_check.cget("state")) == "normal",
                "全部種子平均 checkbox 可用",
            )
            self._on_source_change()
            settle()
            check(
                str(self.fetch_check.cget("state")) == "normal",
                "股票模式即時抓取可用",
            )
            req = self._request()
            check(
                req["source"] == SOURCE_FUND
                and req["fund"] == DEFAULT_FUND
                and req["ensemble"] is True
                and req["model_dir"].replace("\\", "/").endswith("artifacts/stock"),
                "_request() 帶股票代碼、模型資料夾、ensemble",
            )
            self.root.geometry("1100x760")
            settle()

            # 找到本機已標註的窗口（優先 002415 2010-05-28–2012-12-31）
            fund = "002415"
            start, end = "2010-05-28", "2012-12-31"
            self.fund_var.set(fund)
            self.start_var.set(start)
            self.end_var.set(end)
            self.fetch_var.set(False)
            req = self._request()
            run_request(req)
            result = self._current_result
            check(result is not None, "股票推論完成")
            if result is None:
                raise RuntimeError("股票推論沒有結果")
            summary = result["summary"]
            check(summary.get("engine") == S.ENGINE_STOCK, "結果引擎是 stock")
            check(
                "股票 v3 混合模型" in str(L.engine_label(summary.get("engine"))),
                "引擎標籤顯示股票 v3 混合模型",
            )
            check(summary.get("n_days") == 624, f"載入 {summary.get('n_days')} 交易日")
            check(summary.get("n_segments", 0) > 0, "有預測片段")
            check(result.get("fund") == fund, "結果補上股票代碼")
            stock_name = str(result.get("stock_name") or "")
            check(
                bool(stock_name)
                and stock_name == S.stock_display_name(fund, allow_fetch=False),
                "結果補上股票名稱",
            )
            check(
                self.chart_title_var.get()
                == f"{fund} {stock_name} · 走勢與預測分段"
                and bool(str(self.chart_title_label.cget("textvariable"))),
                "圖表上方顯示股票代碼與名稱",
            )
            check(
                abs(float(summary.get("boundary_weight")) - default_weight) < 1e-9,
                "推論套用預設 boundary_weight",
            )
            check(
                "boundary_weight" in self.meta_var.get(),
                "meta 列顯示 boundary_weight",
            )
            check(
                str(self.export_button.cget("state")) == "normal",
                "推論後匯出按鈕可用",
            )
            check(len(self.table.get_children()) > 0, "結果表格有列")
            row_count = len(result["segments"])

            # 走勢圖顯示視窗：預設全部、縮放、平移、滾輪、表格聚焦、自訂大小
            index_data = pd.DatetimeIndex(result["nav_df"].index)
            n_days = len(index_data)
            line_x = mdates.date2num(pd.DatetimeIndex(self.ax.lines[-1].get_xdata()))
            nav_all = result["nav_df"]["nav"].to_numpy(dtype=float)
            log_values_all = result["nav_df"]["log_nav"].to_numpy(dtype=float)

            def visible_bars() -> int:
                x0, x1 = self.ax.get_xlim()
                return int(((line_x >= x0) & (line_x <= x1)).sum())

            check(
                str(self.zoom_preset.cget("state")) == "readonly"
                and self.zoom_days_var.get() == str(n_days)
                and self.zoom_info_var.get() == f"{n_days} / {n_days} 交易日",
                "推論後顯示視窗預設為全部交易日",
            )
            check(visible_bars() == n_days, "預設 x 軸看到全部 K 線")
            check(self.zoom_preset_var.get() == "全部", "視窗下拉選單顯示全部")
            self.zoom_preset_var.set("120 交易日")
            self._on_zoom_preset()
            settle()
            x0, x1 = self.ax.get_xlim()
            visible_mask = (line_x >= x0) & (line_x <= x1)
            visible_values = log_values_all[visible_mask]
            y_lo, y_hi = self.ax.get_ylim()
            check(
                self.zoom_days_var.get() == "120"
                and self.zoom_info_var.get() == f"120 / {n_days} 交易日"
                and visible_bars() == 120,
                "選 120 交易日可放大到 120 根 K 線",
            )
            check(
                y_lo < float(visible_values.min())
                and y_hi > float(visible_values.max()),
                "縮放後 y 軸跟隨可見區間",
            )
            x_mid = (x0 + x1) / 2.0
            self._on_chart_scroll(SimpleNamespace(inaxes=self.ax, xdata=x_mid, button="up"))
            settle()
            wheel_span = int(self.zoom_days_var.get())
            check(
                visible_bars() == wheel_span and wheel_span < 120,
                f"滾輪向上放大（{wheel_span} 根）",
            )
            self._on_chart_scroll(SimpleNamespace(inaxes=self.ax, xdata=x_mid, button="down"))
            settle()
            check(visible_bars() == 120, "滾輪向下縮小回 120 根")
            left_before = self.ax.get_xlim()[0]
            self._zoom_next()
            settle()
            check(
                self.ax.get_xlim()[0] > left_before and visible_bars() == 120,
                "▶ 可把顯示視窗往後平移",
            )
            self._zoom_prev()
            settle()
            check(
                abs(self.ax.get_xlim()[0] - left_before) < 1e-6
                and visible_bars() == 120,
                "◀ 可把顯示視窗往前平移",
            )
            self._on_chart_press(
                SimpleNamespace(inaxes=self.ax, button=1, dblclick=True, x=600.0)
            )
            settle()
            check(
                self.zoom_preset_var.get() == "全部" and visible_bars() == n_days,
                "雙擊圖表還原全部交易日",
            )
            first_item = self.table.get_children()[0]
            self.table.selection_set(first_item)
            self._on_table_select()
            settle()
            seg_start, seg_end, _seg_label = result["segments"][0]
            seg_s = int(index_data.searchsorted(pd.Timestamp(seg_start), side="left"))
            seg_e = (
                int(index_data.searchsorted(pd.Timestamp(seg_end), side="right")) - 1
            )
            seg_len = seg_e - seg_s + 1
            focused_span = self._clamp_span(
                seg_len + 2 * max(3, int(round(seg_len * 0.25))), n_days
            )
            check(
                visible_bars() == focused_span
                and self.zoom_info_var.get() == f"{focused_span} / {n_days} 交易日",
                f"點表格第 1 列放大到該段（{focused_span} 根）",
            )
            self.zoom_preset_var.set("120 交易日")
            self._on_zoom_preset()
            settle()
            width = float(self.ax.get_window_extent().width)
            press_x = float(self.ax.get_window_extent().x0) + width / 2.0
            left_before = self.ax.get_xlim()[0]
            self._on_chart_press(
                SimpleNamespace(inaxes=self.ax, button=1, dblclick=False, x=press_x)
            )
            self._on_chart_drag(SimpleNamespace(x=press_x - width * 0.2))
            self._on_chart_release()
            settle()
            check(
                self.ax.get_xlim()[0] > left_before and visible_bars() == 120,
                "拖曳可平移顯示視窗",
            )
            self.zoom_days_var.set("60")
            self._on_zoom_days_commit()
            settle()
            check(
                self.zoom_days_var.get() == "60" and visible_bars() == 60,
                "自訂視窗輸入 60 生效",
            )
            self.zoom_days_var.set("3")
            self._on_zoom_days_commit()
            settle()
            check(
                self.zoom_days_var.get() == str(MIN_VIEW_BARS)
                and visible_bars() == MIN_VIEW_BARS,
                f"自訂視窗下限 {MIN_VIEW_BARS} 根",
            )
            self.zoom_preset_var.set("120 交易日")
            self._on_zoom_preset()
            settle()
            preview_figure = self._snapshot_figure(result)
            preview_ax = preview_figure.axes[0]
            preview_line_x = mdates.date2num(
                pd.DatetimeIndex(preview_ax.lines[-1].get_xdata())
            )
            pv0, pv1 = preview_ax.get_xlim()
            preview_bars = int(((preview_line_x >= pv0) & (preview_line_x <= pv1)).sum())
            check(preview_bars == 120, "匯出用快照沿用目前縮放視窗")
            preview_texts = [text.get_text() for text in preview_figure.texts]
            check(
                any(fund in text and stock_name in text for text in preview_texts),
                "匯出用圖表快照含股票代碼與名稱",
            )
            self._reset_view()
            settle()

            # 鼠標懸停：靠近 NAV 線時顯示當日 NAV；離開線即隱藏
            self.canvas.draw()
            hover_idx = n_days // 2
            hover_x = float(line_x[hover_idx])
            hover_y = float(log_values_all[hover_idx])
            hover_px, hover_py = self.ax.transData.transform((hover_x, hover_y))
            self._on_chart_hover(
                SimpleNamespace(
                    inaxes=self.ax,
                    xdata=hover_x,
                    ydata=hover_y,
                    x=float(hover_px),
                    y=float(hover_py),
                )
            )
            settle()
            hover_text = self._hover_annotation.get_text()
            check(
                self._hover_annotation.get_visible()
                and index_data[hover_idx].strftime("%Y-%m-%d") in hover_text
                and f"{float(nav_all[hover_idx]):.4f}" in hover_text
                and "log(NAV)" in hover_text,
                "鼠標停在 NAV 走勢線上顯示日期、NAV 與 log(NAV)",
            )
            check(
                self._hover_point.get_visible()
                and self._hover_vline.get_visible()
                and abs(
                    float(self._hover_vline.get_segments()[0][0][0]) - hover_x
                )
                < 1e-9,
                "hover 顯示走勢點與垂直參考線",
            )
            self._on_chart_hover(
                SimpleNamespace(
                    inaxes=self.ax,
                    xdata=hover_x,
                    ydata=hover_y,
                    x=float(hover_px),
                    y=float(hover_py) - 80.0,
                )
            )
            settle()
            check(
                not self._hover_annotation.get_visible()
                and not self._hover_point.get_visible()
                and not self._hover_vline.get_visible(),
                "鼠標離開 NAV 線後提示隱藏",
            )

            # 價格顯示切換：預設 log(NAV)，可切回 NAV 再切回 log(NAV)
            check(self.ax.get_ylabel() == "log(NAV)", "圖表預設 y 軸 log(NAV)")
            check(
                "log(NAV)" in self.price_button.cget("text"),
                "價格切換按鈕顯示 log(NAV)",
            )
            self._toggle_price_mode()
            settle()
            nav_values = result["nav_df"]["nav"].to_numpy(dtype=float)
            line_y = self.ax.lines[-1].get_ydata()
            check(
                self.ax.get_ylabel() == "NAV"
                and len(line_y) == len(nav_values)
                and abs(float(line_y[0]) - float(nav_values[0])) < 1e-9,
                "切換後 y 軸與資料都是原始 NAV",
            )
            check(
                self.price_button.cget("text") == "價格：NAV ⇄",
                "價格切換按鈕顯示 NAV",
            )
            self.canvas.draw()
            nav_hover_x = float(line_x[hover_idx])
            nav_hover_y = float(nav_all[hover_idx])
            nav_px, nav_py = self.ax.transData.transform((nav_hover_x, nav_hover_y))
            self._on_chart_hover(
                SimpleNamespace(
                    inaxes=self.ax,
                    xdata=nav_hover_x,
                    ydata=nav_hover_y,
                    x=float(nav_px),
                    y=float(nav_py),
                )
            )
            settle()
            check(
                self._hover_annotation.get_visible()
                and "NAV " in self._hover_annotation.get_text()
                and "log(NAV)" not in self._hover_annotation.get_text(),
                "NAV 模式 hover 只顯示日期與 NAV",
            )
            self._hide_hover()
            settle()
            self._toggle_price_mode()
            settle()
            log_values = result["nav_df"]["log_nav"].to_numpy(dtype=float)
            line_y = self.ax.lines[-1].get_ydata()
            check(
                self.ax.get_ylabel() == "log(NAV)"
                and abs(float(line_y[0]) - float(log_values[0])) < 1e-9,
                "再切換回 log(NAV)",
            )
            y_lo, y_hi = self.ax.get_ylim()
            check(
                y_lo < float(log_values.min())
                and y_hi > float(log_values.max())
                and (y_hi - y_lo) < 5.0,
                "切回 log(NAV) 後 y 軸縮放到對數範圍",
            )

            # 重新解碼（不重跑模型）
            self.boundary_var.set("2.00")
            self._redecode()
            settle()
            r2 = self._current_result
            check(
                r2 is not None
                and abs(float(r2["summary"]["boundary_weight"]) - 2.0) < 1e-9,
                "重新解碼套用新的 λ_b=2.00",
            )
            check(r2 is not None and r2.get("fund") == fund, "重新解碼保留股票代碼")
            check(
                r2 is not None and r2.get("stock_name") == stock_name,
                "重新解碼保留股票名稱",
            )
            check(
                r2 is not None and len(r2["segments"]) >= 1,
                "重新解碼仍有片段",
            )
            self.boundary_var.set(f"{default_weight:.2f}")
            self._redecode()
            settle()

            # 匯出對話框（和 predict_gui 共用 ExportDialog）
            self.root.event_generate("<Control-e>")
            settle()
            dialog = self._export_dialog
            check(dialog is not None and self.dialogs_open == 1, "Ctrl+E 開出匯出對話框")
            if dialog is None:
                raise RuntimeError("匯出對話框沒有建立")
            check(dialog.summary_fund_text == fund, "匯出摘要顯示股票代碼")
            expected_default = L.result_export_folder(result, ROOT / "outputs")
            check(
                Path(dialog.out_dir) == expected_default
                and str(dialog.dir_var.get()).endswith(
                    f"outputs{os.sep}{expected_default.name}{os.sep}"
                ),
                "匯出預設目的地是 outputs/<股票代碼>_<起日>_<迄日>/",
            )
            export_dir = ROOT / "data" / ".tmp" / "stock_gui_export_selftest"
            if export_dir.exists():
                for old in export_dir.iterdir():
                    if old.is_file():
                        old.unlink()
            export_dir.mkdir(parents=True, exist_ok=True)
            dialog.out_dir = export_dir
            dialog.dir_var.set(self._display_dir(export_dir))
            dialog._do_export()
            settle()
            guard = 1200
            while getattr(dialog, "_exporting", False) and guard > 0:
                settle()
                time.sleep(0.02)
                guard -= 1
            files = sorted(p for p in export_dir.iterdir() if p.is_file())
            check(len(files) == 4, f"匯出 4 個檔案（實際 {len(files)}）")
            check(all(p.stat().st_size > 0 for p in files), "匯出檔案非空")
            json_files = [p for p in files if p.suffix.lower() == ".json"]
            if json_files:
                doc = json.loads(json_files[0].read_text(encoding="utf-8"))
                check(
                    (doc.get("window") or {}).get("fund") == fund,
                    "JSON 內的股票代碼正確",
                )
                check(
                    len(doc.get("segments") or []) == row_count,
                    "JSON 段數和結果一致",
                )
                check(
                    "stock_v3_hybrid" in str((doc.get("config") or {}).get("model_name")),
                    "JSON 記錄股票 v3 模型名稱",
                )
            dialog.close()
            settle()

            # CSV 模式：不重抓，直接吃 CSV 載入的 DataFrame
            self._csv_df = result["nav_df"].copy()
            self._csv_path = Path("002415_selftest.csv")
            self._csv_csv_path = None
            self.source_var.set(SOURCE_CSV)
            self._on_source_change()
            settle()
            check(
                str(self.fetch_check.cget("state")) == "disabled",
                "CSV 模式即時抓取 disabled",
            )
            self._result_fund = ""
            self._current_result = None
            run_request(self._request())
            csv_result = self._current_result
            check(csv_result is not None, "CSV 模式推論完成")
            if csv_result is not None:
                check(
                    csv_result.get("fund") == "002415_selftest",
                    "CSV 模式以檔名作為 fund",
                )
                check(
                    csv_result["summary"].get("engine") == S.ENGINE_STOCK,
                    "CSV 模式仍使用股票模型",
                )
                check(
                    self.chart_title_var.get() == "走勢與預測分段",
                    "CSV 模式圖表標題回到預設",
                )
            self.source_var.set(SOURCE_FUND)
            self._on_source_change()
            settle()

            # 版面檢查
            self.root.geometry("1100x760")
            settle()
            snap = self._layout_snapshot()
            line_1100 = self._assert_visible_layout(snap, "1100x760")
            check(True, "1100x760 版面無裁切")
            self.root.geometry("1000x700")
            settle()
            snap_1000 = self._layout_snapshot()
            line_1000 = self._assert_visible_layout(snap_1000, "1000x700")
            check(True, "1000x700 版面無裁切")
            check(snap["table_rows"] >= 5, f"表格有 {snap['table_rows']} 列（≥5）")
        except Exception as exc:  # noqa: BLE001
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

        print(
            "SELFTEST OK "
            f"window={fund}_{start}_{end} "
            f"segments={result['summary']['n_segments']} "
            f"days={result['summary']['n_days']} "
            f"weight={result['summary']['boundary_weight']:.2f} "
            f"export_dir={self._display_dir(export_dir)} "
            f"files={len(files)} "
            f"{line_1100} {line_1000}",
            flush=True,
        )
        print(f"ALL PASS: {len(checks)} checks", flush=True)
        return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="股票 v3 趨勢識別 — 桌面推論畫面")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="自動載入固定窗口、跑一次推論、印出摘要後關閉",
    )
    args = parser.parse_args(argv)

    _enable_windows_dpi()
    try:
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001
        print(f"SELFTEST FAILED: 無法建立 Tk 視窗：{exc}", file=sys.stderr)
        return 1

    if args.selftest:
        try:
            app = StockPredictApp(root, S.current_cfg())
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
        StockPredictApp(root, S.current_cfg())
    except Exception as exc:  # noqa: BLE001
        messagebox.showerror(
            "啟動失敗",
            f"無法開啟股票推論畫面：\n{type(exc).__name__}: {exc}",
            parent=root,
        )
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
