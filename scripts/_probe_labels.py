"""臨時探測：檢查候選段的標籤是否與端點位移一致。

用法：
    python -X utf8 scripts/_probe_labels.py [fund ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from trendseg.dataio import load_nav  # noqa: E402


def main(funds: list[str]) -> None:
    for fund in funds:
        path = ROOT / "labels" / "candidates" / f"{fund}.csv"
        if not path.exists():
            print(f"[skip] {fund}: 無候選檔")
            continue
        nav = load_nav(fund)
        cand = pd.read_csv(path, encoding="utf-8-sig", dtype={"fund": str})
        print(f"\n=== {fund}  {len(nav)} 交易日  候選 {len(cand)} 段 ===")
        mism = 0
        for _, r in cand.iterrows():
            s = pd.Timestamp(r["start_date"])
            e = pd.Timestamp(r["end_date"])
            seg = nav.loc[s:e]
            if seg.empty:
                print(f"  !! {s.date()}~{e.date()} 在 NAV 中無資料")
                continue
            v0 = float(seg["nav"].iloc[0])
            v1 = float(seg["nav"].iloc[-1])
            disp = (v1 / v0 - 1.0) * 100.0
            sign = "up" if disp > 0 else "down"
            tol = 0.05 * 100.0  # range_tol_log=0.05 對應約 5% 位移
            expect = "range" if abs(disp) < tol else sign
            flag = "" if expect == r["label"] else "  <== 不一致"
            if expect != r["label"]:
                mism += 1
            print(
                f"  {s.date()}~{e.date()}  n={len(seg):3d}  "
                f"{v0:.4f}->{v1:.4f}  {disp:+6.2f}%  "
                f"label={r['label']:5s} expect={expect:5s}{flag}"
            )
        print(f"  不一致 {mism}/{len(cand)}")


if __name__ == "__main__":
    args = sys.argv[1:] or ["000369"]
    main(args)
