"""核對 data/train_window_plan.csv 與 data/non_labelled/ 內的實際檔案。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

plan = pd.read_csv(ROOT / "docs" / "train_window_plan_2018_2026.csv", encoding="utf-8")
raw_dir = ROOT / "data" / "non_labelled"

print("plan rows:", len(plan), "written:", int(plan["written"].sum()))
print("by year:", plan.groupby("year").size().to_dict())
print("by type:", plan.groupby("type").size().to_dict())

missing, bad = [], []
for r in plan.itertuples():
    start = r.start.replace("-", "")
    end = r.end.replace("-", "")
    path = raw_dir / f"{r.code}_{start}_{end}.csv"
    if not path.exists():
        missing.append(path.name)
        continue
    df = pd.read_csv(path, encoding="utf-8-sig")
    if list(df.columns) != ["Date", "NAV", "DailyReturn"]:
        bad.append((path.name, "columns"))
    elif len(df) != r.days:
        bad.append((path.name, f"rows {len(df)} != {r.days}"))
    elif (df["NAV"] <= 0).any():
        bad.append((path.name, "nonpositive NAV"))

print("missing:", len(missing), missing[:5])
print("bad:", len(bad), bad[:5])

code_counts = plan.groupby("code").size()
print("max per code:", int(code_counts.max()), "distinct codes:", len(code_counts))
us = plan[plan["type"] == "美股"].groupby("year").size().to_dict()
print("us per year:", us)
print("bond per year:", plan[plan["type"] == "債券"].groupby("year").size().to_dict())
print("OK" if not missing and not bad else "PROBLEMS")

