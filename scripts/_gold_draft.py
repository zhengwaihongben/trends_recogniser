"""由使用者口述分段 + 資料極值產生 000369 草稿金標，並與候選比較。

用法：
    python -X utf8 scripts/_gold_draft.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from trendseg.dataio import candidate_path, label_path, load_config, load_nav  # noqa: E402
from trendseg.labeling import next_trading_day, validate  # noqa: E402

FUND = "000369"
TOL_DAYS = 5


def main() -> None:
    cfg = load_config()
    nav = load_nav(FUND)
    idx = nav.index
    v = nav["nav"]

    def extreme(lo: str, hi: str, kind: str) -> pd.Timestamp:
        s = v.loc[lo:hi]
        return s.idxmax() if kind == "max" else s.idxmin()

    # 使用者口述的轉折；極值視窗由其描述前後各放寬數週取得
    p1 = extreme("2024-04-01", "2024-04-30", "min")    # 04 中的起漲低點
    p2 = extreme("2024-06-01", "2024-09-15", "max")    # 09 初高點
    p3 = extreme("2024-11-15", "2025-01-31", "min")    # 12 尾跌完
    p4 = extreme("2025-02-15", "2025-04-10", "max")    # 03 中高點
    p5 = extreme("2025-04-15", "2025-06-10", "min")    # 05 初跌完
    p6 = extreme("2025-10-20", "2025-11-30", "max")    # 口述缺漏區，補一個高點
    p7 = extreme("2025-12-20", "2026-02-05", "max")    # 2026-01 中高點
    p8 = extreme("2026-02-10", "2026-03-20", "max")    # 02 尾高點
    p9 = extreme("2026-03-15", "2026-04-30", "min")    # 04 跌完
    p10 = extreme("2026-06-01", "2026-07-15", "max")   # 06 尾高點
    p11 = extreme("2026-08-01", "2026-08-31", "max")   # 2026-08-25 高點
    p12 = pd.Timestamp("2026-09-30")                   # 使用者指定：第 11 段延續到 9/30
    p13 = pd.Timestamp("2026-10-01")

    # p1 是 2024-04 的起漲低點；資料從 2024-04-01 開始，故第一段從序列起點算
    turns = [
        p2, p3, p4, p5, pd.Timestamp("2025-09-30"),
        p6, p7, p8, p9, p10, p11, p12, idx[-1],
    ]
    labels = [
        "up", "down", "up", "down", "range", "range",
        "up", "range", "down", "range", "up", "down", "up",
    ]

    rows = []
    prev_end = None
    for i, lab in enumerate(labels):
        start = idx[0] if prev_end is None else next_trading_day(idx, prev_end)
        end = turns[i]
        if end < start:
            end = start
        rows.append(
            {
                "fund": FUND,
                "start_date": start,
                "end_date": end,
                "label": lab,
                "scale": "main",
                "source": "human",
                "note": "draft-from-verbal",
            }
        )
        prev_end = end
    rows[-1]["end_date"] = idx[-1]
    gold = pd.DataFrame(rows)[["fund", "start_date", "end_date", "label", "scale", "source", "note"]]

    print(f"=== 草稿金標 {FUND}：{len(gold)} 段 ===")
    for _, r in gold.iterrows():
        seg = v.loc[r["start_date"]:r["end_date"]]
        print(
            f"  {r['start_date'].date()}~{r['end_date'].date()} n={len(seg):3d} "
            f"{seg.iloc[0]:.4f}->{seg.iloc[-1]:.4f} {((seg.iloc[-1]/seg.iloc[0]-1)*100):+6.2f}% {r['label']}"
        )

    issues = validate(gold, idx, nav=v)
    errs = [i for i in issues if i.level == "error"]
    print(f"\nvalidate: {len(errs)} error / {len(issues)-len(errs)} warn")
    for i in issues:
        print(f"  [{i.level}] {i.code}: {i.msg}")

    out = label_path(FUND, cfg=cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not errs:
        gold.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\nwrote {out}")

    # 邊界 F1（±5 交易日）
    cand_path = candidate_path(FUND, cfg=cfg)
    cand = pd.read_csv(cand_path, encoding="utf-8-sig", dtype={"fund": str})
    gold_b = list(gold["start_date"])[1:]
    pred_b = list(cand["start_date"])[1:]
    pos = {d: i for i, d in enumerate(idx)}

    def to_pos(d: pd.Timestamp) -> int:
        return int(pd.Series(idx).searchsorted(d, side="left"))

    gp = [to_pos(d) for d in gold_b]
    pp = [to_pos(d) for d in pred_b]
    used = set()
    matched = 0
    detail = []
    for g in gp:
        best = None
        for j, p in enumerate(pp):
            if j in used:
                continue
            d = abs(p - g)
            if d <= TOL_DAYS and (best is None or d < best[1]):
                best = (j, d)
        if best is not None:
            used.add(best[0])
            matched += 1
            detail.append((g, best[1]))
        else:
            detail.append((g, None))
    rec = matched / len(gp)
    prec = matched / len(pp)
    f1 = 2 * prec * rec / (prec + rec)
    print(f"\n=== 邊界比對（±{TOL_DAYS} 交易日）===")
    print(f"gold={len(gp)} pred={len(pp)} matched={matched}  recall={rec:.2f} precision={prec:.2f} F1={f1:.2f}")
    for g, d in detail:
        print(f"  gold@{idx[g].date()} -> {('命中, 差 %d 日' % d) if d is not None else '未命中'}")

    # 標籤一致率：取金標段中點所在候選段的標籤
    agree = 0
    for _, r in gold.iterrows():
        mid = r["start_date"] + (r["end_date"] - r["start_date"]) / 2
        hit = cand[(pd.to_datetime(cand["start_date"]) <= mid) & (pd.to_datetime(cand["end_date"]) >= mid)]
        if not hit.empty and hit.iloc[0]["label"] == r["label"]:
            agree += 1
    print(f"\n標籤一致率（以金標段中點取候選標籤）：{agree}/{len(gold)} = {agree/len(gold):.2f}")


if __name__ == "__main__":
    main()
