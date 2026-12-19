# -*- coding: utf-8 -*-
"""股票專用模型共用小工具（讀設定/manifest/窗口、GT→位置轉換）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataio as D
from . import eval as E
from . import stock_split as SS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

CLASS_ORDER = ("up", "down", "range")  # 與 eval.LABEL_ORDER / y_dir 0,1,2 一致
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_ORDER)}


def load_stock_config(path: Path | str | None = None) -> dict:
    """讀股票專用設定（明確給 config.stock.toml，不依賴環境變數）。"""
    p = Path(path) if path is not None else ROOT / "config.stock.toml"
    if not p.is_absolute():
        p = ROOT / p
    cfg = D.load_config(p)
    if not cfg:
        raise FileNotFoundError(f"讀不到股票設定：{p}")
    return cfg


def manifest_entries(cfg: dict, doc: dict, splits=None) -> dict[str, list]:
    """把 manifest rows 對回 `RawEntry` 清單（依 split 分組）。"""
    all_entries = {f"{e.fund}_{e.start:%Y%m%d}_{e.end:%Y%m%d}": e for e in D.list_label_entries(cfg)}
    wanted = set(SS.SPLITS) if splits is None else set(splits)
    out: dict[str, list] = {name: [] for name in SS.SPLITS}
    for row in doc.get("windows", []):
        if row["split"] not in wanted:
            continue
        entry = all_entries.get(row["key"])
        if entry is None:
            raise FileNotFoundError(f"manifest 窗口找不到標注檔：{row['key']}")
        out[row["split"]].append(entry)
    return out


def load_window_parts(cfg: dict, entry) -> tuple[pd.DataFrame, pd.DatetimeIndex, np.ndarray]:
    """回傳 (nav_df, index, log_nav ndarray)。"""
    nav_df = D.load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
    idx = nav_df.index
    log_nav = np.log(np.asarray(nav_df["nav"], dtype=np.float64))
    return nav_df, idx, log_nav


def gt_positions(
    labels_df: pd.DataFrame, index: pd.DatetimeIndex, scale: str = "main"
) -> list[tuple[int, int, int]]:
    """7 欄金標 → 半開區間位置段 ``[(s, e, cls_idx), ...]``（相鄰同標籤已合併）。

    s/e 為 index 的交易日位置，[s, e)；up/down/range → 0/1/2。
    """
    idx = pd.DatetimeIndex(index)
    values = idx.values
    segs = E.segments_from_labels(labels_df, scale=scale)
    out: list[tuple[int, int, int]] = []
    for start, end, label in segs:
        lab = str(label).strip().lower()
        if lab not in CLASS_INDEX:
            continue
        s = int(np.searchsorted(values, np.datetime64(pd.Timestamp(start), "ns"), side="left"))
        e = int(np.searchsorted(values, np.datetime64(pd.Timestamp(end), "ns"), side="right"))
        s = max(0, min(s, len(idx)))
        e = max(0, min(e, len(idx)))
        if s >= e:
            continue
        ci = CLASS_INDEX[lab]
        if out and out[-1][1] == s and out[-1][2] == ci:
            out[-1] = (out[-1][0], e, ci)
        else:
            out.append((s, e, ci))
    return out


def segments_from_positions(positions: list[tuple[int, int, int]], index: pd.DatetimeIndex):
    """半開位置段 ``[(s, e, cls_idx)]`` → `eval` 的含頭含尾日期段清單。"""
    idx = pd.DatetimeIndex(index)
    return [
        (pd.Timestamp(idx[s]), pd.Timestamp(idx[e - 1]), CLASS_ORDER[ci])
        for s, e, ci in positions
        if e > s
    ]
