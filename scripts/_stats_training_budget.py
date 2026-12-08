"""暫存統計：各基金的可訓練邊界數 / 段數 / 交易日數（訓練量估算用，非正式工具）。"""
import collections
import glob
import os
import sys

import pandas as pd

import trendseg
import trendseg.eval as ev
from trendseg import train_data as td

LAB = glob.glob("data/labelled/*.csv")
by_fund = collections.defaultdict(lambda: {"segs": 0, "bnd": 0, "days": 0, "wins": 0})
seg_all = bnd_all = 0
for p in sorted(LAB):
    fund, s, e = trendseg.dataio.window_from_stem(os.path.basename(p)[:-4])
    df = pd.read_csv(p)
    segs = ev.segments_from_labels(df)
    try:
        nav = trendseg.load_window_nav(fund, s, e)
        days = len(nav)
        bl = ev.boundary_positions(segs, nav.index)
    except Exception as ex:  # noqa: BLE001
        print("SKIP", os.path.basename(p), type(ex).__name__, ex)
        days, bl = 0, []
    r = by_fund[fund]
    r["segs"] += len(segs)
    r["bnd"] += len(bl)
    r["days"] += days
    r["wins"] += 1
    seg_all += len(segs)
    bnd_all += len(bl)

print("label_windows", len(LAB), "segs", seg_all, "boundary_targets", bnd_all)
rows = sorted(by_fund.items(), key=lambda kv: -kv[1]["bnd"])
print(f"{'fund':8} {'wins':>4} {'segs':>5} {'bnd':>5} {'days':>6}")
for f, r in rows:
    print(f"{f:8} {r['wins']:4d} {r['segs']:5d} {r['bnd']:5d} {r['days']:6d}")

# 極端值提醒：單檔佔比
tot = sum(r["bnd"] for r in by_fund.values())
top = max(by_fund.items(), key=lambda kv: kv[1]["bnd"])
print()
print("top fund share", top[0], f"{top[1]['bnd']}/{tot} = {top[1]['bnd'] / tot:.1%}")
print("funds < 20 boundaries:", sorted(f for f, r in by_fund.items() if r["bnd"] < 20))
sys.exit(0)
