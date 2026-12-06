"""輕量 tooltip：滑鼠停在控件上約半秒才出現，一次只會有一個。

為什麼自己寫
-----------
這個工具不能新增第三方依賴，而 tkinter 內建沒有 tooltip。需求只有四件事：

* 停著才出現（450 ms）：滑過去就彈一個框會擋住工具列，反而更難按。
* 同時間只有一個：兩個提示框一起出現會互相遮蓋。
* 貼到螢幕邊緣時自動往內縮；下面擺不下就改擺到控件上方。
* 內容可以給字串或 callable（`圖表放大` 這種文字會隨狀態變的控件用得到）。

用法：
    Tooltip(button, "說明文字")
    Tooltip(button, lambda: "會跟著狀態變的說明")
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable

__all__ = ["Tooltip", "DELAY_MS", "WRAP_PX", "EDGE_PX"]

DELAY_MS = 450  # 停留多久才顯示（毫秒）
WRAP_PX = 460  # 一行最多多寬（像素），超過就換行
EDGE_PX = 8  # 離螢幕邊緣至少留這麼多像素

_BG = "#20262e"
_FG = "#f2f4f7"
_BORDER = "#0f1419"
_FONT = ("Microsoft JhengHei UI", 9)


class Tooltip:
    """把「停在這個控件上顯示一句說明」包成一個物件。

    `_active` 是類別屬性：任何時候最多只有一個提示框活著，新的要顯示時
    先把舊的關掉（見 `_hide_active`）。
    """

    _active: "Tooltip | None" = None

    def __init__(
        self,
        widget: tk.Misc,
        text: str | Callable[[], str],
        *,
        delay: int = DELAY_MS,
        wraplength: int = WRAP_PX,
    ) -> None:
        self.widget = widget
        self._text = text
        self._delay = max(0, int(delay))
        self._wraplength = int(wraplength)
        self._job: str | None = None
        self._win: tk.Toplevel | None = None
        widget.bind("<Enter>", self._on_enter, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<ButtonPress>", self._on_leave, add="+")
        widget.bind("<Destroy>", self._on_destroy, add="+")

    # ------------------------------------------------------------------ #
    # 文字
    # ------------------------------------------------------------------ #
    def text(self) -> str:
        raw = self._text() if callable(self._text) else self._text
        return str(raw or "").strip()

    def set_text(self, text: str | Callable[[], str]) -> None:
        self._text = text

    # ------------------------------------------------------------------ #
    # 顯示 / 隱藏
    # ------------------------------------------------------------------ #
    def _on_enter(self, _event=None) -> None:
        if not self.text():
            return  # 沒文案就不要排一個空框
        self._cancel_job()
        self._job = self.widget.after(self._delay, self.show)

    def _on_leave(self, _event=None) -> None:
        self.hide()

    def show(self) -> None:
        self._job = None
        text = self.text()
        if not text or self._win is not None:
            return
        Tooltip._hide_active()  # 一次只留一個
        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)  # 不要標題列，像原生的提示框
        try:
            win.wm_attributes("-topmost", True)
        except tk.TclError:
            pass
        tk.Label(
            win,
            text=text,
            justify="left",
            background=_BG,
            foreground=_FG,
            font=_FONT,
            wraplength=self._wraplength,
            padx=9,
            pady=6,
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=_BORDER,
            highlightcolor=_BORDER,
        ).pack()
        win.update_idletasks()
        self._place(win)
        self._win = win
        Tooltip._active = self

    def hide(self) -> None:
        self._cancel_job()
        win, self._win = self._win, None
        if win is not None:
            try:
                win.destroy()
            except tk.TclError:
                pass
        if Tooltip._active is self:
            Tooltip._active = None

    # ------------------------------------------------------------------ #
    # 內部
    # ------------------------------------------------------------------ #
    def _cancel_job(self) -> None:
        if self._job is not None:
            try:
                self.widget.after_cancel(self._job)
            except tk.TclError:
                pass
            self._job = None

    def _place(self, win: tk.Toplevel) -> None:
        """擺在控件正下方；下方擺不下就擺上方，左右一律夾回螢幕內。"""
        w = win.winfo_reqwidth()
        h = win.winfo_reqheight()
        wx = self.widget.winfo_rootx()
        wy = self.widget.winfo_rooty()
        ww = self.widget.winfo_width()
        wh = self.widget.winfo_height()
        screen_w = win.winfo_screenwidth()
        screen_h = win.winfo_screenheight()

        x = wx + (ww - w) // 2
        x = max(EDGE_PX, min(x, screen_w - w - EDGE_PX))
        y = wy + wh + 6
        if y + h > screen_h - EDGE_PX:  # 下面擺不下 → 改擺控件上方
            y = wy - h - 6
        y = max(EDGE_PX, min(y, screen_h - h - EDGE_PX))
        win.geometry(f"+{int(x)}+{int(y)}")

    def _on_destroy(self, event) -> None:
        # 子控件的 Destroy 也會冒上來，只認自己的那個
        if event.widget is self.widget:
            self.hide()

    @classmethod
    def _hide_active(cls) -> None:
        active = cls._active
        if active is not None:
            active.hide()
