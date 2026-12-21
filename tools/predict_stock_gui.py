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

            result = S.infer_stock(
                nav_df,
                request.get("model_dir"),
                self.cfg,
                boundary_weight=request["boundary_weight"],
                gold_df=gold_df,
                gold_note=gold_note,
                ensemble=bool(request.get("ensemble", True)),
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
