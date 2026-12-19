#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""股票專用模型預測（方案 A：段分類器 + dense 邊界頭 + 混合 DP）。

輸入：股票代碼 + 日期區間（走快取/抓取），或本地價格 CSV（Date,NAV[,DailyReturn]）。
輸出：分段清單（日開頭含頭含尾，時間升冪）＋摘要；可存 JSON。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import trendseg  # noqa: E402,F401 - bootstrap BLAS
from trendseg import eval as E  # noqa: E402
from trendseg import segment_decode as SD  # noqa: E402
from trendseg import segment_model as SM  # noqa: E402
from trendseg import stock_common as SC  # noqa: E402
from trendseg import stock_eval as SE  # noqa: E402
from trendseg import stockfetch  # noqa: E402
from trendseg.fileio import atomic_write_text  # noqa: E402

LABEL_ZH = {"up": "上漲", "down": "下跌", "range": "盤整"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Predict stock trend segments")
    p.add_argument("--config", default=str(ROOT / "config.stock.toml"))
    p.add_argument("--code", default=None, help="股票代碼（如 600519 / AAPL）")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--csv", default=None, help="本地價格 CSV（Date,NAV[,DailyReturn]）")
    p.add_argument("--adjust", default="hfq")
    p.add_argument("--dense-dir", default=str(ROOT / "artifacts/stock"))
    p.add_argument("--segment-dir", default=str(ROOT / "artifacts/stock"))
    p.add_argument("--overrides", default=None, help="JSON dict 覆寫 [stock_decode]")
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def _load_price_frame(args):
    if args.csv:
        path = Path(args.csv)
        if not path.is_absolute():
            path = ROOT / path
        df = pd.read_csv(path)
        if "Date" not in df.columns:
            raise ValueError(f"{path} 缺少 Date 欄")
        if "NAV" not in df.columns:
            raise ValueError(f"{path} 缺少 NAV 欄")
        dates = pd.to_datetime(df["Date"], format="mixed")
        out = pd.DataFrame({"nav": pd.to_numeric(df["NAV"], errors="raise").to_numpy()}, index=pd.DatetimeIndex(dates))
        out.index.name = "date"
        return out.sort_index()
    if not args.code:
        raise ValueError("需要 --code 或 --csv")
    frame = stockfetch.get_range(args.code, args.start, args.end, adjust=args.adjust)
    df = frame.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="mixed")
    nav_col = "NAV" if "NAV" in df.columns else "Close"
    out = pd.DataFrame({"nav": pd.to_numeric(df[nav_col], errors="raise").to_numpy()}, index=pd.DatetimeIndex(df["Date"]))
    out.index.name = "date"
    return out.sort_index()


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = SC.load_stock_config(args.config)
    overrides = json.loads(args.overrides) if args.overrides else None
    ecfg = SE.apply_decode_overrides(cfg, overrides)
    nav_df = _load_price_frame(args)
    idx = pd.DatetimeIndex(nav_df.index)
    if len(idx) < 10:
        print("交易日不足 10 日，無法推論", file=sys.stderr)
        return 1
    log_nav = np.log(np.asarray(nav_df["nav"], dtype=np.float64))
    dense_dir = Path(args.dense_dir)
    if not dense_dir.is_absolute():
        dense_dir = ROOT / dense_dir
    seg_dir = Path(args.segment_dir)
    if not seg_dir.is_absolute():
        seg_dir = ROOT / seg_dir
    dense_paths = sorted(dense_dir.glob("dense_seed*_params.npz"))
    clf_paths = sorted(seg_dir.glob("segment_clf_seed*.pkl"))
    if not dense_paths or not clf_paths:
        print(f"找不到模型：{dense_dir} / {seg_dir}", file=sys.stderr)
        return 1
    params = SE.load_dense_params(dense_paths)
    classifier = SM.load_ensemble(clf_paths)
    dir_p, bnd_p = SE.dense_window_probs(params, nav_df, ecfg)
    rs = SE._rs()
    dense_segs = rs.decode_all(dir_p, bnd_p, idx, cfg)
    extra = sorted({int(p) for segs in dense_segs.values() for p in E.boundary_positions(segs, idx)})
    res = SD.decode_segments(
        log_nav,
        classifier,
        n_days=len(idx),
        boundary_raw=bnd_p,
        cfg=ecfg,
        direction_probs=dir_p,
        extra_positions=extra,
    )
    pred = SD.segments_to_labels(res["segments"], idx)
    rows = []
    for i, (s, e, lab) in enumerate(pred, 1):
        days = int(np.searchsorted(idx.values, np.datetime64(e, "ns"), side="right") - np.searchsorted(idx.values, np.datetime64(s, "ns"), side="left"))
        rows.append(
            {
                "index": i,
                "start": pd.Timestamp(s).strftime("%Y-%m-%d"),
                "end": pd.Timestamp(e).strftime("%Y-%m-%d"),
                "days": days,
                "label": lab,
            }
        )
    counts = {k: sum(1 for r in rows if r["label"] == k) for k in ("up", "down", "range")}
    print(f"窗口 {idx[0].date()} ~ {idx[-1].date()}（{len(idx)} 交易日），{len(rows)} 段")
    print(f"上漲 {counts['up']} / 下跌 {counts['down']} / 盤整 {counts['range']}")
    for r in rows:
        print(f"  {r['index']:>2}  {r['start']} ~ {r['end']}  {r['days']:>3}日  {LABEL_ZH.get(r['label'], r['label'])}")
    payload = {
        "source": args.csv or f"{args.code} {args.start or ''} {args.end or ''}".strip(),
        "n_days": int(len(idx)),
        "n_segments": len(rows),
        "counts": counts,
        "segments": rows,
        "candidates": len(res.get("candidates", [])),
    }
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out, json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"結果 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
