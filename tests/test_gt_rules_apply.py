"""tests/test_gt_rules_apply.py — `scripts/gt_rules_apply.py` 的計畫邏輯（合成資料）。

跑法::

    python -X utf8 -B tests\\test_gt_rules_apply.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trendseg import dataio as D  # noqa: E402
from trendseg.labeling import COLUMNS  # noqa: E402
import gt_rules_apply as A  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def checks_equal(got, want, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert got == want, f"{msg}: got={got!r} want={want!r}"


def _window(n_days: int = 45, slope: float = 0.005):
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    v = np.exp(slope * np.arange(n_days))
    nav = pd.DataFrame({"nav": v}, index=dates)
    return dates, nav


def _df(dates, segs) -> pd.DataFrame:
    rows = []
    for s, e, label in segs:
        rows.append(["T", dates[s], dates[e], label, "main", "human", ""])
    return pd.DataFrame(rows, columns=COLUMNS)


def _finding(row: int, fix: dict, rules=("R4_reversal",)) -> dict:
    return {"window": "T_20240101_20240301.csv", "fund": "T", "row": row,
            "label": "x", "start": "2024-01-01", "end": "2024-01-02", "days": 5,
            "move_pct": 1.0, "turns": 1, "rules": list(rules), "auto": True,
            "fix": fix}


def main() -> int:
    # 1. 連鎖 merge 的群組（fix.rows 為 1-based 列號）
    groups = A._components(6, [{"fix": {"rows": [2, 3]}}, {"fix": {"rows": [3, 4]}}])
    checks_equal(groups, [[1, 2, 3]], "chain merge group")
    groups = A._components(6, [{"fix": {"rows": [5, 4]}}])
    checks_equal(groups, [[3, 4]], "reversed merge rows still group")

    cfg = D.load_config()
    dates, nav = _window()
    df = _df(dates, [(0, 14, "up"), (15, 29, "range"), (30, 44, "range")])

    # 2. merge 優先於同列 relabel：R3 relabel 被 merge 取代
    fs = [
        _finding(2, {"action": "relabel", "to": "up"}, ("R3_range_width",)),
        _finding(3, {"action": "relabel", "to": "up"}, ("R3_range_width",)),
        _finding(3, {"action": "merge", "rows": [2, 3]}, ("R6_flip_flop",)),
    ]
    res = A.plan_window(df, fs, nav, cfg)
    check(res["rows"] is not None, f"merge precedence plan ok: {res['errors']}")
    checks_equal(len(res["rows"]), 2, "merge rows 3→2")
    checks_equal(res["rows"][1]["label"], "range", "merged label stays range")
    checks_equal(res["applied"].get("merge"), 1, "merge counted")
    check("relabel" not in res["applied"], "relabel superseded not applied")
    checks_equal(len(res["dropped"]), 2, "two relabels dropped")
    check(all(d[2] == "superseded by merge" for d in res["dropped"]), "drop reason")

    # 3. 拆段：一列變兩列
    fs = [_finding(1, {"action": "split", "pieces": [
        {"start": str(dates[0].date()), "end": str(dates[7].date()), "label": "up",
         "days": 8, "move_pct": 4.0},
        {"start": str(dates[8].date()), "end": str(dates[14].date()), "label": "range",
         "days": 7, "move_pct": 0.0},
    ]})]
    res = A.plan_window(df, fs, nav, cfg)
    check(res["rows"] is not None, f"split plan ok: {res['errors']}")
    checks_equal(len(res["rows"]), 4, "split rows 3→4")
    checks_equal(res["rows"][0]["label"], "up", "piece 0 label")
    checks_equal(res["rows"][1]["label"], "range", "piece 1 label")
    checks_equal(res["applied"].get("split"), 1, "split counted")

    # 4. merge 與同一列的 split 衝突 → 放棄 merge、保留 split
    df_r = _df(dates, [(0, 14, "range"), (15, 29, "range"), (30, 44, "range")])
    fs = [
        _finding(1, {"action": "split", "pieces": [
            {"start": str(dates[0].date()), "end": str(dates[7].date()), "label": "up",
             "days": 8, "move_pct": 4.0},
            {"start": str(dates[8].date()), "end": str(dates[14].date()), "label": "up",
             "days": 7, "move_pct": 3.0},
        ]}),
        _finding(2, {"action": "merge", "rows": [1, 2]}, ("R6_flip_flop",)),
    ]
    res = A.plan_window(df_r, fs, nav, cfg)
    check(res["rows"] is not None, f"split vs merge plan ok: {res['errors']}")
    checks_equal(len(res["rows"]), 4, "split kept, merge dropped")
    check(res["applied"].get("merge", 0) == 0, "merge not applied")
    check(res["applied"].get("split") == 1, "split applied")
    check(any(d[2] == "conflict with split" for d in res["dropped"]), "conflict reason")

    # 5. 產出驗證不過（up 卻下跌）→ rows=None、errors 非空
    dates2, nav2 = _window(slope=-0.005)
    df2 = _df(dates2, [(0, 14, "down"), (15, 29, "range"), (30, 44, "range")])
    fs = [_finding(2, {"action": "relabel", "to": "up"}, ("R3_range_width",))]
    res = A.plan_window(df2, fs, nav2, cfg)
    check(res["rows"] is None, "invalid relabel rejected")
    check(len(res["errors"]) > 0, "errors reported")

    # 6. 寫檔位元組：BOM + CRLF + COLUMNS 次序
    raw = A.rows_to_bytes(pd.DataFrame(res["rows"] or [], columns=COLUMNS))
    check(raw.startswith(b"\xef\xbb\xbf"), "bom prefix")

    # 7. 沒有 findings → 原樣保留
    res = A.plan_window(df, [], nav, cfg)
    checks_equal(len(res["rows"]), 3, "no findings keeps rows")
    checks_equal(res["applied"], {}, "no findings no applied")

    print(f"test_gt_rules_apply: all {CHECKS} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
