"""tests/test_conflicts.py — `trendseg/conflicts.py` 的矛盾段掃描／清單／複核命令。

跑法::

    python -X utf8 -B tests\\test_conflicts.py

背景：GT 裡約 12% 的 up/down 段端點方向與標籤相反（`docs/gt_normalize_results.md`）。
這裡鎖住「列清單、不寫檔」的工具契約：矛盾判定只看端點位移、排序穩定、缺 NAV 的
窗口被跳過而不是讓整批失敗、複核命令開得起來。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import math

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import pandas as pd  # noqa: E402

from trendseg import conflicts as C  # noqa: E402
from trendseg import dataio as D  # noqa: E402
from trendseg.labeling import COLUMNS  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def checks_equal(got, want, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert got == want, f"{msg}：got={got!r} want={want!r}"


def _nav(dates, values) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    return pd.DataFrame({"nav": values}, index=idx)


def _labels(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


def _tmp_cfg(root: Path) -> dict:
    raw = root / "non_labelled"
    lab = root / "labelled"
    raw.mkdir(parents=True)
    lab.mkdir(parents=True)
    return {
        "data": {
            "raw_dir": str(raw),
            "label_dir": str(lab),
            "retired_dir": str(root / "retired"),
            "autosave_dir": str(root / "autosave"),
        }
    }


def _write_nav(raw_dir: Path, code: str, start: str, end: str, dates, values) -> None:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
            "NAV": values,
            "DailyReturn": [0.0] + [None] * (len(values) - 1),
        }
    )
    frame.to_csv(raw_dir / D.raw_filename(code, start, end), index=False)


def test_window_dates() -> None:
    got = C.window_dates("600519_20150105_20171229.csv")
    check(got is not None, "應解析出窗口")
    checks_equal(got[0].date().isoformat(), "2015-01-05", "窗口起點")
    checks_equal(got[1].date().isoformat(), "2017-12-29", "窗口終點")
    check(C.window_dates("no_dates.csv") is None, "抓不到日期應回 None")


def test_find_conflicts_basic() -> None:
    dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07",
             "2020-01-08", "2020-01-09", "2020-01-10", "2020-01-13"]
    values = [1.00, 1.02, 1.04, 1.03, 1.01, 1.00, 0.99, 1.00]
    nav = _nav(dates, values)
    df = _labels(
        [
            ("600519", "2020-01-02", "2020-01-06", "up", "main", "human", ""),
            ("600519", "2020-01-07", "2020-01-10", "up", "main", "human", ""),
            ("600519", "2020-01-10", "2020-01-13", "down", "main", "human", ""),
            ("600519", "2020-01-13", "2020-01-13", "range", "main", "human", ""),
        ]
    )
    got = C.find_conflicts(df, nav, fund="600519", file="600519_20200102_20200113.csv")
    checks_equal(len(got), 2, "應抓到 2 段矛盾（up 淨跌、down 淨漲）")
    first, second = got
    checks_equal(first["label"], "up", "最嚴重的是 up")
    check(first["delta"] < 0, "up 段位移應為負")
    checks_equal(first["days"], 4, "交易日數（含兩端）")
    checks_equal(second["label"], "down", "第二筆是 down")
    check(second["delta"] > 0, "down 段位移應為正")
    check(
        abs(first["severity"]) >= abs(second["severity"]), "應依 |位移| 由大到小排序"
    )
    check(all(c["fund"] == "600519" for c in got), "每筆都要帶基金代碼")
    checks_equal(
        first["window_start"], "2020-01-02", "窗口起點取自參數（未給時取 NAV 首日）"
    )


def test_find_conflicts_ignores_consistent_and_range() -> None:
    dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
    nav = _nav(dates, [1.0, 0.99, 1.02])
    df = _labels(
        [
            ("A", "2020-01-02", "2020-01-06", "up", "main", "human", ""),
            ("A", "2020-01-06", "2020-01-06", "range", "main", "human", ""),
        ]
    )
    checks_equal(len(C.find_conflicts(df, nav, fund="A", file="A.csv")), 0, "方向一致不該列")


def test_find_leaks() -> None:
    dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    # up 段內部最高 1.10 在 01-03，段終點 1.05 → 越界 4.8%
    nav = _nav(dates, [1.00, 1.10, 1.05, 1.20])
    df = _labels([("A", "2020-01-02", "2020-01-06", "up", "main", "human", "")])
    got = C.find_leaks(df, nav, fund="A", file="A.csv", min_overshoot=0.02)
    checks_equal(len(got), 1, "越界超過門檻要列出")
    checks_equal(got[0]["kind"], "leak", "標記為 leak")
    check(
        abs(got[0]["severity"] - (math.log(1.10) - math.log(1.05))) < 1e-4,
        "越界量＝log 高點−log 終點",
    )
    checks_equal(got[0]["delta"], round(math.log(1.05 / 1.0), 6), "位移仍記錄")
    checks_equal(len(C.find_leaks(df, nav, fund="A", file="A.csv", min_overshoot=0.10)), 0, "門檻提高就不列")
    # down 段對稱：終點不是最低點
    df2 = _labels([("A", "2020-01-03", "2020-01-07", "down", "main", "human", "")])
    got2 = C.find_leaks(df2, nav, fund="A", file="A.csv", min_overshoot=0.02)
    checks_equal(len(got2), 1, "down 段內部低點低於終點也要列")


def test_scan_conflicts_skips_missing_nav() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = _tmp_cfg(root)
        raw = Path(cfg["data"]["raw_dir"])
        lab = Path(cfg["data"]["label_dir"])
        dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
        _write_nav(raw, "600519", "20200102", "20200107", dates, [1.0, 1.05, 1.02, 1.04])
        _labels(
            [
                ("600519", "2020-01-02", "2020-01-06", "up", "main", "human", ""),
                ("600519", "2020-01-06", "2020-01-07", "down", "main", "human", ""),
            ]
        ).to_csv(lab / "600519_20200102_20200107.csv", index=False)
        # 另一窗只有標註、沒有 NAV → 應被跳過
        _labels(
            [("000001", "2021-01-04", "2021-01-08", "up", "main", "human", "")]
        ).to_csv(lab / "000001_20210104_20210108.csv", index=False)

        payload = C.scan_conflicts(cfg)
        checks_equal(payload["mode"], "conflict", "預設模式是 conflict")
        checks_equal(payload["windows_scanned"], 2, "兩個標註窗")
        checks_equal(payload["total"], 1, "只有一窗有 NAV 且有矛盾")
        check(isinstance(payload["skipped"], list), "payload 一定要有 skipped 清單")

        # 讀不到 NAV 的窗口：不能讓整批掃描失敗，要記進 skipped
        original = D.load_window_nav

        def _boom(fund, *a, **kw):
            if str(fund) == "000001":
                raise FileNotFoundError("no nav")
            return original(fund, *a, **kw)

        D.load_window_nav = _boom
        try:
            payload2 = C.scan_conflicts(cfg)
        finally:
            D.load_window_nav = original
        checks_equal(len(payload2["skipped"]), 1, "缺 NAV 的窗要記在 skipped")
        checks_equal(payload2["skipped"][0]["file"], "000001_20210104_20210108.csv", "跳過檔名")
        checks_equal(payload2["total"], 1, "跳過不影響其他窗")

        # leak 模式的 payload 要能區分
        payload3 = C.scan_conflicts(cfg, mode="leak", min_overshoot=0.001)
        checks_equal(payload3["mode"], "leak", "leak 模式")
        check(payload3["total"] >= 1, "門檻很低時所有 up/down 段都算越界")
        check("generated_at" in payload and payload["label_dir"], "payload 要有時間與標籤目錄")


def test_save_load_and_note() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        payload = {
            "total": 1,
            "conflicts": [
                {
                    "fund": "161725",
                    "file": "161725_20150527_20170831.csv",
                    "window_start": "2015-05-27",
                    "window_end": "2017-08-31",
                    "start": "2015-06-01",
                    "end": "2015-06-15",
                    "label": "up",
                    "delta": -0.031,
                    "days": 11,
                    "severity": 0.031,
                    "kind": "conflict",
                    "overshoot": None,
                }
            ],
        }
        path = C.save_conflicts(payload, Path(tmp) / "c.json")
        loaded = C.load_conflicts(path)
        checks_equal(loaded["total"], 1, "存讀一致")
        note = C.conflict_note(loaded["conflicts"][0], 1, 1)
        check("複核 1/1" in note, "提示要帶序號")
        check("161725" in note and "up" in note, "提示要帶基金與標籤")
        check("-3.10%" in note, "提示要帶位移百分比")

        leak = dict(payload["conflicts"][0], kind="leak", overshoot=0.123, severity=0.123)
        leak_note = C.conflict_note(leak, 2, 9)
        check("段內越界 12.30%" in leak_note, "leak 提示要帶越界量")


def test_materialize_raw_and_review_cmd() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = _tmp_cfg(root)
        raw = Path(cfg["data"]["raw_dir"])
        dates = ["2020-01-02", "2020-01-03", "2020-01-06"]
        _write_nav(raw, "600519", "20200102", "20200106", dates, [1.0, 1.1, 1.2])
        c = {
            "fund": "600519",
            "file": "600519_20200102_20200106.csv",
            "window_start": "2020-01-02",
            "window_end": "2020-01-06",
            "start": "2020-01-02",
            "end": "2020-01-06",
            "label": "up",
            "delta": 0.02,
            "days": 3,
            "severity": 0.02,
        }
        out = C.materialize_raw(c, root / "review_raw", cfg=cfg)
        frame = pd.read_csv(out)
        checks_equal(list(frame.columns), ["Date", "NAV", "DailyReturn"], "3 欄格式")
        checks_equal(len(frame), 3, "行數等於窗口交易日")
        check(abs(frame["DailyReturn"].iloc[1] - 10.0) < 1e-6, "日報酬換算成百分比")

        cmd = C.review_cmd(c, 2, 7, root / "c.json", cfg=cfg)
        check("--raw" in cmd, "用 --raw 開標注器")
        check("--conflicts" in cmd and "--conflict-index" in cmd, "要帶矛盾清單與序號")
        checks_equal(cmd[cmd.index("--conflict-index") + 1], "2", "序號原樣傳入")
        check("--source" in cmd and "auto" in cmd, "由 auto 載入既有標註")


def main() -> int:
    tests = [
        test_window_dates,
        test_find_conflicts_basic,
        test_find_conflicts_ignores_consistent_and_range,
        test_find_leaks,
        test_scan_conflicts_skips_missing_nav,
        test_save_load_and_note,
        test_materialize_raw_and_review_cmd,
    ]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"test_conflicts: OK（{CHECKS} checks）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
