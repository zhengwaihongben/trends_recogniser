"""渲染 up/down 顏色調深前後的對照圖（給人看，不是測試）。

三條由上到下分別是圖上的色帶（alpha 0.16）、圖例方塊（alpha 0.45）、純色（參數）。
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = Path(r"C:\Users\user\anaconda3\envs\machine_learning")
os.environ["PATH"] = str(ENV / "Library" / "bin") + os.pathsep + os.environ.get("PATH", "")
if hasattr(os, "add_dll_directory"):
    try:
        os.add_dll_directory(str(ENV / "Library" / "bin"))
    except OSError:
        pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OLD = {"up": "#d1495b", "down": "#2e8b57"}
NEW = {"up": "#b53d4c", "down": "#257445"}
ALPHAS = (0.16, 0.45, 1.0)
BGS = {"old": ("#fbeaea", "#e9f4ed"), "new": ("#f3dcdc", "#dcebe1")}

fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.4), dpi=110)
for row, (ax, cols, key, title) in enumerate(
    ((axes[0], OLD, "old", "BEFORE"), (axes[1], NEW, "new", "AFTER (slightly darker)"))
):
    for i, label in enumerate(("up", "down")):
        ax.axvspan(i, i + 1, color=BGS[key][i], zorder=0)
    for j, alpha in enumerate(ALPHAS):
        for i, label in enumerate(("up", "down")):
            ax.barh(2 - j, 1, left=i, color=cols[label], alpha=alpha, height=0.85)
    ax.set_xlim(0, 2)
    ax.set_ylim(-0.5, 2.9)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["alpha 0.16", "alpha 0.45", "solid"], fontsize=7)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["up", "down"], fontsize=9)
    ax.set_title(title, fontsize=9)
    for s in ax.spines.values():
        s.set_color("#cccccc")
fig.tight_layout()
out = Path("C:/Users/user/AppData/Local/Temp/labeler_colors.png")
fig.savefig(out)
print(out, out.stat().st_size)
