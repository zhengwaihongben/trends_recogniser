"""tests/test_validate_labels.py — `scripts/validate_labels.py` 無窗口模式的回歸測試。

跑法::

    python -X utf8 -B tests\\test_validate_labels.py

背景：不給 `--start/--end` 時，舊版用 `dataio.load_nav(fund)` 找 NAV；同一檔有
多個窗口時會挑到**別的窗口**（例：`600519` 的 2015–2017），導致整批驗證誤報
`bad_date`。現在改成從標注列推窗口、只接受真的蓋住該窗的來源。這裡鎖住三件事：

1. `_label_span` 吃得下 `Timestamp`／字串／`datetime` 三種日期欄型別；
2. `_covering_sources` 只留真的蓋住窗口的來源，並排除別檔；
3. 整批模式（無 `--start/--end`）對「標注窗 + 蓋得住的 NAV」回 0 error。
"""

from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import pandas as pd  # noqa: E402

import validate_labels as V  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def checks_equal(got, want, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert got == want, f"{msg}：got={got!r} want={want!r}"


# --------------------------------------------------------------------------- #
# _label_span
# --------------------------------------------------------------------------- #
def test_label_span_dtypes() -> None:
    base = {
        "fund": ["600519", "600519"],
        "start_date": ["2010-01-04", "2010-02-11"],
        "end_date": ["2010-02-10", "2012-12-31"],
    }
    for label, series in (
        ("Timestamp", pd.to_datetime(base["start_date"])),
        ("datetime", [datetime(2010, 1, 4), datetime(2010, 2, 11)]),
        ("str", base["start_date"]),
    ):
        frame = pd.DataFrame(
            {
                "fund": base["fund"],
                "start_date": series,
                "end_date": pd.to_datetime(base["end_date"]),
            }
        )
        lo, hi = V._label_span(frame)
        check(lo == date(2010, 1, 4), f"{label}：起日應為 2010-01-04，got {lo!r}")
        check(hi == date(2012, 12, 31), f"{label}：迄日應為 2012-12-31，got {hi!r}")

    empty = pd.DataFrame({"start_date": [], "end_date": []})
    checks_equal(V._label_span(empty), (None, None), "空表回 (None, None)")

    broken = pd.DataFrame({"start_date": ["not-a-date"], "end_date": ["x"]})
    checks_equal(V._label_span(broken), (None, None), "壞日期回 (None, None)")


# --------------------------------------------------------------------------- #
# _covering_sources
# --------------------------------------------------------------------------- #
def _entry(fund, start, end, name):
    return SimpleNamespace(fund=fund, start=start, end=end, path=Path(name))


def test_covering_sources_filters() -> None:
    raw = [
        _entry("600519", date(2001, 8, 27), date(2026, 12, 8), "600519_full.csv"),
        _entry("600519", date(2014, 1, 2), date(2014, 12, 31), "600519_2014.csv"),
    ]
    retired = [
        _entry("600519", date(2010, 1, 4), date(2012, 12, 31), "600519_2010_2012.csv"),
        _entry("000001", date(2010, 1, 4), date(2012, 12, 31), "000001_2010_2012.csv"),
    ]
    originals = (
        V.dataio.list_raw_entries,
        V.dataio.list_retired_entries,
        V.dataio.cached_nav_path,
    )
    V.dataio.list_raw_entries = lambda cfg=None, **kw: list(raw)
    V.dataio.list_retired_entries = lambda cfg=None, **kw: list(retired)
    V.dataio.cached_nav_path = lambda fund: Path(f"data/.cache/stock/{fund}_hfq.csv")
    try:
        got = V._covering_sources(
            "600519", {}, date(2010, 1, 4), date(2012, 12, 31)
        )
    finally:
        (
            V.dataio.list_raw_entries,
            V.dataio.list_retired_entries,
            V.dataio.cached_nav_path,
        ) = originals
    names = [p.name for p in got]
    check("600519_full.csv" in names, "全歷史 raw 應被保留")
    check("600519_2010_2012.csv" in names, "蓋住窗口的 retired 應被保留")
    check("600519_2014.csv" not in names, "沒蓋住窗口的不該留")
    check("000001_2010_2012.csv" not in names, "別檔不該留")
    check(names[-1] == "600519_hfq.csv", "最後才是股票快取")


# --------------------------------------------------------------------------- #
# 整批模式端到端：標注窗 + 蓋得住的 NAV → 0 error
# --------------------------------------------------------------------------- #
def test_batch_mode_uses_covering_nav() -> None:
    days = pd.bdate_range("2020-01-02", periods=12)
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        nav_path = tmpdir / "600519_raw.csv"
        pd.DataFrame(
            {
                "Date": [f"{d:%Y-%m-%d}" for d in days],
                "NAV": [1.0 + 0.01 * i for i in range(len(days))],
                "DailyReturn": [""] + ["1.0"] * (len(days) - 1),
            }
        ).to_csv(nav_path, index=False, encoding="utf-8-sig")

        label_path = tmpdir / "600519_20200102_20200109.csv"
        pd.DataFrame(
            [
                {
                    "fund": "600519",
                    "start_date": f"{days[0]:%Y-%m-%d}",
                    "end_date": f"{days[-1]:%Y-%m-%d}",
                    "label": "up",
                    "scale": "main",
                    "source": "human",
                    "note": "",
                }
            ]
        ).to_csv(label_path, index=False, encoding="utf-8-sig")

        originals = (
            V.dataio.list_raw_entries,
            V.dataio.list_retired_entries,
            V.dataio.cached_nav_path,
            V.dataio.load_config,
        )
        V.dataio.list_raw_entries = lambda cfg=None, **kw: [
            _entry("600519", date(2020, 1, 2), date(2020, 1, 9), str(nav_path))
        ]
        V.dataio.list_retired_entries = lambda cfg=None, **kw: []
        V.dataio.cached_nav_path = lambda fund: None
        V.dataio.load_config = lambda *a, **kw: {}
        buffer = io.StringIO()
        try:
            with redirect_stdout(buffer):
                code = V.main([str(label_path)])
        finally:
            (
                V.dataio.list_raw_entries,
                V.dataio.list_retired_entries,
                V.dataio.cached_nav_path,
                V.dataio.load_config,
            ) = originals
        out = buffer.getvalue()

    checks_equal(code, 0, f"整批模式應 0 error（輸出：{out[-400:]!r}）")
    check("0 error" in out, "輸出應印 0 error")
    check("bad_date" not in out, "不該有 bad_date（代表挑錯窗口的 NAV）")


def main() -> int:
    test_label_span_dtypes()
    test_covering_sources_filters()
    test_batch_mode_uses_covering_nav()
    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
