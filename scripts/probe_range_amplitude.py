# -*- coding: utf-8 -*-
"""統計金標 range 段內部的最大擺幅（log 高分位=振幅），判斷 range 是否含「真趨勢」。

`labeling.validate()` 的 range 振幅檢查看的是首尾差（|Δlog|）。這裡看段內
``max(log)-min(log)``：若 range 段內部常有 >5% 的來回，模型把段內某些日子看成
up/down 就不算錯，而是 GT 的 range 定義允許「大擺幅、小淨變」。

用法::

    python scripts/probe_range_amplitude.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402


def main() -> int:
    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    amps: list[float] = []
    lens: list[int] = []
    net: list[float] = []
    for e in entries:
        try:
            nav = D.load_window_nav(e.fund, e.start, e.end, cfg)
        except FileNotFoundError:
            continue
        gold = load_labels(e.path)
        logn = np.log(nav["nav"].to_numpy(dtype=float))
        for _f, start, end, label, _s, _src, _n in gold.itertuples(index=False):
            if label != "range":
                continue
            pos = np.flatnonzero((nav.index >= start) & (nav.index <= end))
            if len(pos) < 2:
                continue
            seg = logn[pos[0] : pos[-1] + 1]
            amps.append(float(np.expm1(seg.max() - seg.min())))
            net.append(float(np.expm1(abs(seg[-1] - seg[0]))))
            lens.append(int(len(pos)))
    amps = np.asarray(amps)
    lens = np.asarray(lens)
    net = np.asarray(net)
    out = {
        "n_range_segments": int(len(amps)),
        "length_median": float(np.median(lens)) if len(lens) else None,
        "net_move_median": float(np.median(net)) if len(net) else None,
        "internal_amp_median": float(np.median(amps)) if len(amps) else None,
        "internal_amp_p90": float(np.percentile(amps, 90)) if len(amps) else None,
        "share_amp_gt_5pct": float((amps > 0.05).mean()) if len(amps) else None,
        "share_amp_gt_8pct": float((amps > 0.08).mean()) if len(amps) else None,
        "by_len": {},
    }
    for lo, hi in ((0, 20), (21, 60), (61, 120), (121, 10**9)):
        m = (lens >= lo) & (lens <= hi)
        if m.sum():
            out["by_len"][f"{lo}-{hi}" if hi < 10**9 else f">={lo}"] = {
                "segments": int(m.sum()),
                "amp_median": float(np.median(amps[m])),
                "share_amp_gt_5pct": float((amps[m] > 0.05).mean()),
            }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    path = ROOT / "docs" / "range_amplitude.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
