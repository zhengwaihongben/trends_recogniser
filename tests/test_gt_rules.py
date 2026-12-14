"""tests/test_gt_rules.py — `trendseg/gt_rules.py` 的規則稽核（純函式）。

跑法::

    python -X utf8 -B tests\\test_gt_rules.py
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

from trendseg import gt_rules as GR  # noqa: E402
from trendseg.labeling import COLUMNS  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def checks_equal(got, want, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert got == want, f"{msg}: got={got!r} want={want!r}"


def _nav(n: int, pattern: str) -> pd.DataFrame:
    """pattern: 'up','down','wave5','wave5short','flat'"""
    dates = pd.bdate_range("2024-01-01", periods=n)
    if pattern == "up":
        v = np.geomspace(1.0, 1.5, n)
    elif pattern == "down":
        v = np.geomspace(1.5, 1.0, n)
    elif pattern == "flat":
        v = np.ones(n)
    elif pattern == "wave5":
        # 先漲 10 天 +10%，再跌 10 天 -8%
        a = np.linspace(0.0, 0.10, 10)
        b = np.linspace(0.10, 0.02, 10)
        v = np.exp(np.concatenate([a, b]))
    elif pattern == "wave5short":
        # 3 天急跌 6% 後拉回
        a = np.linspace(0.0, 0.10, 8)
        b = np.linspace(0.10, 0.03, 3)
        c = np.linspace(0.03, 0.12, 9)
        v = np.exp(np.concatenate([a, b, c]))
    else:
        raise ValueError(pattern)
    return pd.DataFrame({"nav": v}, index=dates)


def _df(nav: pd.DataFrame, segs) -> pd.DataFrame:
    rows = []
    for s, e, label in segs:
        rows.append(["T", str(nav.index[s].date()), str(nav.index[e].date()),
                     label, "main", "human", ""])
    return pd.DataFrame(rows, columns=COLUMNS)


RULES = {"min_len": 5, "range_tol": 0.05, "min_move": 0.02,
         "reversal_tol": 0.05, "max_days": 180, "flip_flop": True}


def main() -> int:
    cfg = GR.rules_from_config({"labeling": {"min_len": 7, "range_tol_log": 0.04,
                                             "min_move_log": 0.02}, "scale": {}})
    checks_equal(cfg["min_len"], 7, "config min_len")
    checks_equal(cfg["range_tol"], 0.04, "config range_tol")
    checks_equal(cfg["reversal_tol"], 0.05, "config default reversal_tol")
    checks_equal(cfg["max_days"], 180, "config default max_days")

    # zigzag：上漲 10 天再跌 8 天 → 1 個轉折（剛好 0.08 回撤 > 0.05）
    logp = np.log(_nav(20, "wave5")["nav"].to_numpy())
    turns = GR.zigzag_turns(logp, 0.05)
    checks_equal(len(turns), 1, "zigzag one turn")
    check(turns[0] == 9, "zigzag peak at index 9")
    checks_equal(len(GR.zigzag_turns(np.log(_nav(20, "up")["nav"].to_numpy()), 0.05)), 0,
                 "zigzag no turn on monotonic")

    # R4：整段 up 內含 8% 回撤 → violation + auto split
    nav = _nav(20, "wave5")
    df = _df(nav, [(0, 19, "up")])
    fs = GR.audit_window("T", "T_wave.csv", df, nav, RULES)
    r4 = [f for f in fs if "R4_reversal" in f["rules"]]
    checks_equal(len(r4), 1, "R4 detected")
    check(r4[0]["auto"], "R4 auto split")
    check(r4[0]["fix"]["action"] == "split", "R4 fix split")
    checks_equal([p["label"] for p in r4[0]["fix"]["pieces"]], ["up", "down"], "R4 pieces labels")
    checks_equal(r4[0]["fix"]["pieces"][0]["start"], str(nav.index[0].date()), "piece start aligned")
    checks_equal(r4[0]["fix"]["pieces"][-1]["end"], str(nav.index[-1].date()), "piece end aligned")

    # 短回轉切出 <5 日 up/down → needs human
    nav2 = _nav(20, "wave5short")
    df2 = _df(nav2, [(0, 19, "up")])
    fs2 = GR.audit_window("T", "T_short.csv", df2, nav2, RULES)
    r4b = [f for f in fs2 if "R4_reversal" in f["rules"]]
    checks_equal(len(r4b), 1, "R4 short detected")
    check(not r4b[0]["auto"], "R4 short needs human")
    check("min_len" in r4b[0]["reason"], "R4 short reason mentions min_len")

    # R3：range 端點位移 >5% → relabel up（段長 >=5）
    nav3 = _nav(10, "up")
    df3 = _df(nav3, [(0, 9, "range")])
    fs3 = GR.audit_window("T", "T_rw.csv", df3, nav3, RULES)
    r3 = [f for f in fs3 if "R3_range_width" in f["rules"]]
    checks_equal(len(r3), 1, "R3 detected")
    check(r3[0]["auto"], "R3 auto relabel")
    checks_equal(r3[0]["fix"]["to"], "up", "R3 relabel direction")

    # R3 段長 < min_len → needs human
    nav3b = _nav(4, "up")
    df3b = _df(nav3b, [(0, 3, "range")])
    fs3b = GR.audit_window("T", "T_rw2.csv", df3b, nav3b, RULES)
    r3b = [f for f in fs3b if "R3_range_width" in f["rules"]]
    checks_equal(len(r3b), 1, "R3 short detected")
    check(not r3b[0]["auto"], "R3 short not auto")
    check("too_short" in r3b[0]["reason"], "R3 short reason")

    # R5：長段 >max_days 標出（沒有內部 5% 轉折 → needs human）
    nav5 = _nav(200, "up")
    df5 = _df(nav5, [(0, 199, "up")])
    fs5 = GR.audit_window("T", "T_long.csv", df5, nav5, RULES)
    r5 = [f for f in fs5 if "R5_length_cap" in f["rules"]]
    checks_equal(len(r5), 1, "R5 detected")
    check(not r5[0]["auto"], "R5 needs human without turns")

    # R6：相鄰同標籤 → merge
    nav6 = _nav(20, "up")
    df6 = _df(nav6, [(0, 9, "up"), (10, 19, "up")])
    fs6 = GR.audit_window("T", "T_ff.csv", df6, nav6, RULES)
    r6 = [f for f in fs6 if "R6_flip_flop" in f["rules"]]
    checks_equal(len(r6), 1, "R6 detected")
    check(r6[0]["auto"], "R6 auto merge")
    checks_equal(r6[0]["fix"]["action"], "merge", "R6 merge action")

    # R1/R2：端點方向與 min_len
    nav7 = _nav(20, "down")
    df7 = _df(nav7, [(0, 19, "up")])
    fs7 = GR.audit_window("T", "T_ep.csv", df7, nav7, RULES)
    r1 = [f for f in fs7 if "R1_endpoint" in f["rules"]]
    checks_equal(len(r1), 1, "R1 detected")
    check(not r1[0]["auto"], "R1 needs human")
    nav8 = _nav(20, "up")
    df8 = _df(nav8, [(0, 3, "up"), (4, 19, "up")])
    fs8 = GR.audit_window("T", "T_ml.csv", df8, nav8, RULES)
    r2 = [f for f in fs8 if "R2_min_len" in f["rules"]]
    checks_equal(len(r2), 1, "R2 detected")

    # 乾淨段：無 findings
    nav9 = _nav(20, "up")
    df9 = _df(nav9, [(0, 19, "up")])
    checks_equal(len(GR.audit_window("T", "T_ok.csv", df9, nav9, RULES)), 0, "clean window")

    # summarize
    s = GR.summarize(fs + fs3 + fs5)
    check(s["findings"] == len(fs) + len(fs3) + len(fs5), "summarize findings count")
    check(s["auto_fixable"] >= 2, "summarize auto count")

    print(f"test_gt_rules: {CHECKS} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
