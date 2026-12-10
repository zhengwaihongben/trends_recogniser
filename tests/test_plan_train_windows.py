"""`scripts/plan_train_windows.py` 的離線測試（**完全離線**、不連網）：

    python -X utf8 tests/test_plan_train_windows.py

做法：用 importlib 直接載入腳本模組（不執行 __main__），抓取一律用假資料注入
（`main(..., loader=...)`／自己造 frame），不碰騰訊／Yahoo／東方財富。覆蓋：

1. 年度窗口邊界（首日／末日、該年無資料、2026 截到資料末日）；
2. `<200` 交易日排除、2026 放寬到 `<180`；
3. vol 計算（造已知序列，用 math/statistics 手算比對，只用窗口內資料）；
4. 每年 12 窗、同代碼全計畫 ≤3 次且每年 ≤1 次；
5. 類型每年 ≤4 次、非寬基保底；
6. 重疊 >50% 去重（含 50% 邊界不跳過、不同代碼不互相比）；
7. `--per-year` 生效、dry-run 不寫淨值檔；
8. 三欄寫檔格式（`Date,NAV,DailyReturn`、首列空字串、百分比）與檔名慣例；
9. `--write`（寫到 tmp 目錄）流程。

只寫 `data/.tmp/<uuid>/`，finally 一律清掉。純 assert（環境沒有 pytest），
風格跟 `tests/test_fetch_stock.py` 一致。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import shutil
import statistics
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import trendseg  # noqa: E402,F401  （先 bootstrap BLAS DLL，再 import pandas）
from trendseg import dataio  # noqa: E402

MODULE_PATH = REPO_ROOT / "scripts" / "plan_train_windows.py"
_SPEC = importlib.util.spec_from_file_location("plan_train_windows_under_test", MODULE_PATH)
plan = importlib.util.module_from_spec(_SPEC)
# dataclass 需要能從 sys.modules 找到模組（否則 frozen dataclass 會炸 AttributeError）
sys.modules[_SPEC.name] = plan
_SPEC.loader.exec_module(plan)

CHECKS = 0
TMP_ROOT = REPO_ROOT / "data" / ".tmp" / f"planwin_{uuid.uuid4().hex[:12]}"


def check(cond: bool, msg: str) -> None:
    """記一條檢查；失敗就 assert 中止。"""
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


# --------------------------------------------------------------------------- #
# 假資料
# --------------------------------------------------------------------------- #
def biz_days(start: date, count: int) -> list[date]:
    """從 start 起算 count 個「只跳週末」的日期（合成交易日曆，與真實假日無關）。"""
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def frame_from(dates, navs) -> pd.DataFrame:
    """造 index=Date、單欄 NAV 的標準化表。"""
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in dates], name="Date")
    return pd.DataFrame({"NAV": [float(v) for v in navs]}, index=index)


def steady_frame(dates, *, base: float = 1.0, step: float = 0.001) -> pd.DataFrame:
    """造一條穩定成長的淨值（vol 很小、變動固定）。"""
    navs = [base * (1.0 + step) ** i for i in range(len(dates))]
    return frame_from(dates, navs)


def target(code: str, type_: str = "行業", market: str = "stock") -> "plan.Target":
    return plan.Target(code, market, type_, f"測試{code}")


def window(target_, year: int, vol: float, *, days: int = 240) -> "plan.Window":
    return plan.Window(target_, year, date(year, 1, 2), date(year, 12, 30), days, vol)


def quiet_main(argv, **kwargs) -> int:
    """跑 main() 但吞掉它的表格輸出（測試只看檔案與回傳值）。"""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return plan.main(argv, **kwargs)


# --------------------------------------------------------------------------- #
# 測試
# --------------------------------------------------------------------------- #
def test_year_window_boundaries() -> None:
    """首日＝該年第一個交易日、末日＝該年最後交易日、該年沒資料回 None。"""
    dates = biz_days(date(2017, 12, 25), 300)  # 跨 2018 進到 2019
    frame = steady_frame(dates)
    in_2018 = [d for d in dates if d.year == 2018]
    span = plan.year_window(frame.index, 2018)
    check(span is not None, "2018 應該有窗口")
    check(span[0] == in_2018[0], f"首日應是 {in_2018[0]}，實際 {span[0]}")
    check(span[0] == date(2018, 1, 1), f"2018 首個交易日應是 2018-01-01，實際 {span[0]}")
    check(span[1] == in_2018[-1], f"末日應是 {in_2018[-1]}，實際 {span[1]}")
    check(span[2] == len(in_2018), f"交易日數應是 {len(in_2018)}，實際 {span[2]}")
    check(plan.year_window(frame.index, 2015) is None, "2015 沒有任何資料應回 None")
    check(plan.year_window(pd.DatetimeIndex([]), 2018) is None, "空 index 應回 None")

    # 2026 截到資料末日（不是 12/31）
    tail = biz_days(date(2026, 12, 1), 5)
    check(tail[-1] < date(2026, 12, 31), "合成序列本來就該在 12/31 前結束")
    span26 = plan.year_window(steady_frame(tail).index, 2026)
    check(span26 == (tail[0], tail[-1], 5), f"2026 應截到資料末日 {tail[-1]}，實際 {span26}")
    check(span26[1] == date(2026, 12, 7), f"2026 末日應是 2026-12-07，實際 {span26[1]}")


def test_min_days_threshold() -> None:
    """該年 <200 交易日不選；2026 放寬到 >=180。表格外的年份照舊 200。"""
    check(plan.min_days_for(2018) == 200, "2018 門檻應是 200")
    check(plan.min_days_for(2025) == 200, "2025 門檻應是 200")
    check(plan.min_days_for(2026) == 180, "2026 門檻應是 180")

    t = target("SH510300", plan.BROAD)
    short = steady_frame(biz_days(date(2018, 1, 1), 199))
    exact = steady_frame(biz_days(date(2018, 1, 1), 200))
    check(plan.year_window(short.index, 2018)[2] == 199, "合成序列應有 199 個交易日")
    check(
        len(plan.build_candidates([t], {t.code: short}, [2018])) == 0,
        "199 交易日（<200）不該成為候選",
    )
    check(
        len(plan.build_candidates([t], {t.code: exact}, [2018])) == 1,
        "200 交易日應該成為候選",
    )
    check(
        plan.build_candidates([t], {t.code: exact}, [2018])[0].days == 200,
        "候選窗口的交易日數應是 200",
    )

    short26 = steady_frame(biz_days(date(2026, 1, 1), 179))
    exact26 = steady_frame(biz_days(date(2026, 1, 1), 180))
    check(
        len(plan.build_candidates([t], {t.code: short26}, [2026])) == 0,
        "2026 的 179 交易日（<180）不該成為候選",
    )
    check(
        len(plan.build_candidates([t], {t.code: exact26}, [2026])) == 1,
        "2026 的 180 交易日應該成為候選",
    )

    # 沒資料的年份不產生候選、也不該炸
    check(
        len(plan.build_candidates([t], {t.code: exact}, [2017, 2019])) == 0,
        "沒有資料的年份不該產生候選",
    )
    check(
        len(plan.build_candidates([t], {}, [2018])) == 0,
        "完全抓不到的標的不該產生候選",
    )


def test_annual_vol_matches_hand_calc() -> None:
    """vol = std(log 報酬, ddof=1) * sqrt(244)，且只吃傳進來的窗口內資料。"""
    navs = [100.0, 110.0, 99.0, 108.9]
    log_returns = [math.log(navs[i + 1] / navs[i]) for i in range(len(navs) - 1)]
    manual = statistics.stdev(log_returns) * math.sqrt(244)
    got = plan.annual_vol(navs)
    check(abs(got - manual) < 1e-12, f"vol 應是 {manual}，實際 {got}")

    # 用 ddof=0 會得到不同答案，確認真的是 ddof=1
    population = statistics.pstdev(log_returns) * math.sqrt(244)
    check(abs(got - population) > 1e-9, "vol 應該用樣本標準差（ddof=1），不是母體標準差")

    # 只有 2 筆 → 算不出樣本標準差，回 0
    check(plan.annual_vol([1.0, 1.1]) == 0.0, "2 筆資料應回 0.0")
    check(plan.annual_vol([1.0]) == 0.0, "1 筆資料應回 0.0")
    check(plan.annual_vol([]) == 0.0, "空序列應回 0.0")

    # 窗口外的高波動不該汙染：2017 亂跳、2018 平穩
    dates = biz_days(date(2017, 1, 2), 260) + biz_days(date(2018, 1, 1), 210)
    navs_all = []
    for i in range(260):
        navs_all.append(1.0 + (0.2 if i % 2 else -0.1) * (i % 7))
    for i in range(210):
        navs_all.append(2.0 * (1.001**i))
    frame = frame_from(dates, navs_all)
    t = target("SH510300", plan.BROAD)
    candidates = plan.build_candidates([t], {t.code: frame}, [2018])
    check(len(candidates) == 1, "2018 應該有一個候選")
    in_2018 = [navs_all[i] for i, d in enumerate(dates) if d.year == 2018]
    returns_2018 = [
        math.log(in_2018[i + 1] / in_2018[i]) for i in range(len(in_2018) - 1)
    ]
    manual_2018 = statistics.stdev(returns_2018) * math.sqrt(244)
    check(
        abs(candidates[0].vol - manual_2018) < 1e-12,
        f"2018 vol 應是 {manual_2018}，實際 {candidates[0].vol}",
    )
    # 全部資料算出來的 vol 明顯不同 → 證明真的只用了窗口內資料
    all_returns = [math.log(navs_all[i + 1] / navs_all[i]) for i in range(len(navs_all) - 1)]
    check(
        abs(candidates[0].vol - statistics.stdev(all_returns) * math.sqrt(244)) > 0.1,
        "窗口 vol 不該等於全歷史 vol",
    )


def test_per_year_and_code_cap() -> None:
    """每年 12 窗；同一代碼全計畫 ≤3 次、每年最多 1 次。"""
    years = list(range(2018, 2027))
    # 40 檔、類型輪流（每類 6-7 檔）→ 類型上限（4／年）不會先卡住，只有代碼上限會
    targets = [
        target(f"SH{510000 + i}", plan.TYPE_ORDER[i % len(plan.TYPE_ORDER)])
        for i in range(40)
    ]
    candidates = [
        window(t, year, vol=0.10 + 0.001 * i + 0.00005 * year)
        for i, t in enumerate(targets)
        for year in years
    ]
    chosen, notes = plan.select_windows(candidates, years, 12, bond_floor_years=())
    check(notes == {}, f"這組資料不該觸發保底換人，實際備註 {notes}")
    check(len(chosen) == 108, f"9 年 × 12 窗 = 108 窗，實際 {len(chosen)}")
    for year in years:
        count = sum(1 for w in chosen if w.year == year)
        check(count == 12, f"{year} 應該剛好 12 窗，實際 {count}")
    uses: dict[str, int] = {}
    for w in chosen:
        uses[w.code] = uses.get(w.code, 0) + 1
    check(max(uses.values()) == 3, f"每檔最多 3 次，實際 {sorted(uses.values())}")
    check(
        len(uses) >= 36,
        f"108 窗／每檔上限 3 次 → 至少要用到 36 檔，實際 {len(uses)} 檔",
    )
    keys = [(w.code, w.year) for w in chosen]
    check(len(keys) == len(set(keys)), "同一年不該重複選到同一代碼")
    # 蛇形輪抽（每輪每年各拿一個）是為了在「代碼 ≤3 次」的全局限制下讓每年都湊滿
    # 12 窗；被淘汰的是「代碼已被別年用滿」或較低 vol 的候選。這裡只驗證數量與
    # 上限（逐年的取捨細節由上面 108／12／3 三條恆等式保證）。

    # per_year 調小真的生效
    chosen3, _ = plan.select_windows(candidates, [2018, 2019], 3)
    check(len(chosen3) == 6, f"per_year=3、2 年應 6 窗，實際 {len(chosen3)}")

    # 候選不足時就少於 per_year（不重複補位）
    one = [window(targets[0], 2018, 0.3)]
    chosen_one, _ = plan.select_windows(one, [2018], 12)
    check(len(chosen_one) == 1, "只有 1 個候選就只選 1 個")


def test_type_cap_and_broad_floor() -> None:
    """同一類型每年 ≤4；每年至少 1 個非寬基（候選足夠時）。"""
    industry = [target(f"SH{512000 + i}", "行業") for i in range(5)]
    qdii = [target(f"SH{513000 + i}", "QDII") for i in range(5)]
    candidates = []
    for i, t in enumerate(industry):
        candidates.append(window(t, 2020, vol=0.50 - 0.01 * i))
    for i, t in enumerate(qdii):
        candidates.append(window(t, 2020, vol=0.49 - 0.01 * i))
    chosen, _ = plan.select_windows(candidates, [2020], 12)
    dist = dict(plan.type_distribution(chosen))
    check(len(chosen) == 8, f"4+4 類型上限應只選 8 窗，實際 {len(chosen)}")
    check(dist.get("行業") == 4, f"行業應 4 窗，實際 {dist.get('行業')}")
    check(dist.get("QDII") == 4, f"QDII 應 4 窗，實際 {dist.get('QDII')}")

    # 保底：6 個寬基（高 vol，但類型上限只放 4 個）+ 2 個行業（低 vol），
    # per_year=4 → 4 個名額全被寬基吃掉，必須用最低 vol 的寬基換進 1 個行業
    broad = [target(f"SH{510000 + i}", plan.BROAD) for i in range(6)]
    low = [target(f"SH{515000 + i}", "行業") for i in range(2)]
    pool = [window(t, 2021, vol=0.60 - 0.01 * i) for i, t in enumerate(broad)]
    pool += [window(t, 2021, vol=0.05 - 0.01 * i) for i, t in enumerate(low)]
    chosen2, notes2 = plan.select_windows(pool, [2021], 4)
    check(len(chosen2) == 4, f"per_year=4 應選 4 窗，實際 {len(chosen2)}")
    check(
        any(w.type != plan.BROAD for w in chosen2),
        f"每年至少要 1 個非寬基，實際 {[w.type for w in chosen2]}",
    )
    check(len(notes2) == 1, f"應該有一筆保底換人備註，實際 {notes2}")
    swapped = next(iter(notes2.values()))
    check("保底" in swapped, f"備註應說明保底換人，實際 {swapped!r}")
    # 換掉的是 vol 最低的寬基、補進的是 vol 最高的非寬基（window.code 是檔名用代碼）
    kept = {w.code for w in chosen2}
    check("515000" in kept, f"應該換進 vol 最高的行業（515000），實際 {sorted(kept)}")
    check("510003" not in kept, f"應該換掉 vol 最低的寬基（510003），實際 {sorted(kept)}")

    # 全部都是寬基、沒有非寬基候選 → 不換、不報錯
    only_broad = [window(t, 2022, vol=0.4 - 0.01 * i) for i, t in enumerate(broad)]
    chosen3, notes3 = plan.select_windows(only_broad, [2022], 4)
    check(len(chosen3) == 4 and notes3 == {}, "沒有非寬基候選時不該換人")


def test_overlap_dedupe() -> None:
    """重疊占新窗口 >50% 才跳過；恰好 50% 不跳；不同代碼不互相比。"""
    check(plan.overlap_ratio(date(2018, 1, 1), date(2018, 1, 10),
                             date(2018, 1, 1), date(2018, 1, 5)) == 0.5,
          "1/1–1/10 與 1/1–1/5 的重疊應是 0.5")
    check(plan.overlap_ratio(date(2018, 1, 1), date(2018, 1, 10),
                             date(2018, 6, 1), date(2018, 7, 1)) == 0.0,
          "不相交應是 0.0")
    check(plan.overlap_ratio(date(2018, 1, 1), date(2018, 1, 10),
                             date(2017, 1, 1), date(2019, 1, 1)) == 1.0,
          "完全被覆蓋應是 1.0")

    t = target("SH510300", plan.BROAD)
    cand = plan.Window(t, 2018, date(2018, 1, 1), date(2018, 12, 31), 244, 0.2)

    mid = plan.ExistingSpan("510300", date(2018, 1, 1), date(2018, 7, 15), "labelled")
    kept, skipped = plan.split_duplicates([cand], [mid])
    check(not kept and len(skipped) == 1, "重疊 54% 應被跳過")
    check(skipped[0][2] > 0.5, f"跳過原因應記錄重疊比例，實際 {skipped[0][2]}")
    check(skipped[0][1].source == "labelled", "應記錄來源目錄")

    tail = plan.ExistingSpan("510300", date(2018, 11, 1), date(2018, 12, 31), "non_labelled")
    kept2, skipped2 = plan.split_duplicates([cand], [tail])
    check(len(kept2) == 1 and not skipped2, "重疊 17% 不該被跳過")

    exact_half = plan.Window(t, 2018, date(2018, 1, 1), date(2018, 1, 10), 10, 0.2)
    half = plan.ExistingSpan("510300", date(2018, 1, 1), date(2018, 1, 5), "labelled")
    kept3, skipped3 = plan.split_duplicates([exact_half], [half], limit=0.5)
    check(len(kept3) == 1 and not skipped3, "恰好 50% 不該被跳過（規則是「超過」50%）")
    check(plan.overlap_ratio(exact_half.start, exact_half.end,
                             half.start, half.end) == 0.5,
          "這組的重疊應恰好是 0.5")

    other = plan.ExistingSpan("159915", date(2018, 1, 1), date(2018, 7, 15), "labelled")
    kept4, _ = plan.split_duplicates([cand], [other])
    check(len(kept4) == 1, "不同代碼的既有窗口不該參與去重")

    # 大小寫／市場前綴不同但其實同一檔
    check(plan.canonical_code("SZ159915") == "159915", "SZ 前綴應被去掉")
    check(plan.canonical_code("sz159915") == "159915", "小寫前綴也應被去掉")
    check(plan.canonical_code("US.SPY") == "SPY", "US. 前綴應被去掉")
    check(plan.canonical_code("000216") == "000216", "純數字代碼原樣保留")
    prefixed = plan.ExistingSpan("sh510300", date(2018, 1, 1), date(2018, 7, 15), "labelled")
    kept5, _ = plan.split_duplicates([cand], [prefixed])
    check(not kept5, "sh510300 與 510300 應視為同一檔")


def test_cli_dry_run_and_per_year() -> None:
    """`--per-year` 生效；dry-run 不寫淨值檔；顯式 --plan-out 只寫計畫 CSV。"""
    tmp = TMP_ROOT / "cli"
    tmp.mkdir(parents=True, exist_ok=True)
    years = [2020, 2021]
    targets = [target(f"SH{510000 + i}", "行業") for i in range(8)]
    histories = {}
    for i, t in enumerate(targets):
        frames = {}
        for year in years:
            dates = biz_days(date(year, 1, 1), 210)
            frames[year] = steady_frame(dates, base=1.0 + i, step=0.001 * (i + 1))
        histories[t.code] = pd.concat([frames[y] for y in years])
    loader = lambda t: histories[t.code]  # noqa: E731 - 測試用的注入點

    plan_path = tmp / "plan.csv"
    out_dir = tmp / "nav_out"
    rc = quiet_main(
        ["--dry-run", "--per-year", "3", "--years", "2020-2021",
         "--plan-out", str(plan_path)],
        loader=loader,
        existing=[],
        targets=targets,
        out_dir=str(out_dir),
    )
    check(rc == 0, f"exit code 應是 0，實際 {rc}")
    check(plan_path.exists(), "顯式 --plan-out 應該寫出計畫 CSV")
    check(not out_dir.exists(), "dry-run 不該建立淨值輸出目錄")
    table = pd.read_csv(plan_path, encoding="utf-8-sig")
    check(list(table.columns) == list(plan.PLAN_COLUMNS),
          f"計畫 CSV 欄位應是 {plan.PLAN_COLUMNS}，實際 {list(table.columns)}")
    check(len(table) == 6, f"per_year=3、2 年應 6 列，實際 {len(table)}")
    check(sorted(table["year"].unique().tolist()) == years, "兩年都該有列")
    check(set(table["written"].tolist()) == {0}, "dry-run 的 written 應全為 0")
    check(
        all(len(code) == 6 and code.isdigit() for code in table["code"].astype(str)),
        f"計畫表的 code 應是檔名用代碼（6 位數字），實際 {table['code'].tolist()}",
    )

    # 沒給 --plan-out 的 dry-run：連計畫 CSV 都不寫
    default_before = plan.DEFAULT_PLAN_PATH.exists()
    rc2 = quiet_main(["--dry-run", "--per-year", "2", "--years", "2020"],
                     loader=loader, existing=[], targets=targets)
    check(rc2 == 0, f"exit code 應是 0，實際 {rc2}")
    check(
        plan.DEFAULT_PLAN_PATH.exists() == default_before,
        "dry-run 預設不該寫 data/train_window_plan.csv",
    )


def test_write_mode_and_three_columns() -> None:
    """三欄寫檔格式（Date/NAV/DailyReturn、首列空字串、百分比）與檔名慣例。"""
    dates = [date(2018, 1, 2), date(2018, 1, 3), date(2018, 1, 4)]
    navs = [1.0, 1.1, 0.99]
    frame = frame_from(dates, navs)

    rows = plan.window_rows(frame, dates[0], dates[-1])
    check(list(rows.columns) == ["Date", "NAV", "DailyReturn"],
          f"欄位應是 Date,NAV,DailyReturn，實際 {list(rows.columns)}")
    check(str(rows["Date"].iloc[0]) == "2018-01-02", "Date 應是 YYYY-MM-DD 字串")
    check(str(rows["Date"].iloc[2]) == "2018-01-04", "Date 應是 YYYY-MM-DD 字串")
    check(rows["DailyReturn"].iloc[0] == "", "首列 DailyReturn 應是空字串")
    check(abs(float(rows["DailyReturn"].iloc[1]) - 10.0) < 1e-9,
          f"第二列日報酬應是 +10%，實際 {rows['DailyReturn'].iloc[1]}")
    check(abs(float(rows["DailyReturn"].iloc[2]) + 10.0) < 1e-9,
          f"第三列日報酬應是 -10%，實際 {rows['DailyReturn'].iloc[2]}")
    check(abs(float(rows["NAV"].iloc[2]) - 0.99) < 1e-12, "NAV 應是復權後淨值原值")

    # 只有 1 筆的窗口不能寫（算不出日報酬）
    try:
        plan.window_rows(frame, dates[0], dates[0])
    except Exception as exc:  # noqa: BLE001 - 預期就是 FetchError
        check("不足 2 筆" in str(exc), f"錯誤訊息應說明筆數不足，實際 {exc}")
    else:
        check(False, "1 筆的窗口應該丟錯")

    tmp = TMP_ROOT / "write_fmt"
    tmp.mkdir(parents=True, exist_ok=True)
    name = dataio.raw_filename("510300", dates[0], dates[-1])
    check(name == "510300_20180102_20180104.csv", f"檔名慣例不符：{name}")
    path = tmp / name
    plan.write_window_csv(frame, dates[0], dates[-1], path, "510300")
    back = pd.read_csv(path, encoding="utf-8-sig")
    check(list(back.columns) == ["Date", "NAV", "DailyReturn"],
          f"寫出檔案應是三欄，實際 {list(back.columns)}")
    check(str(back["Date"].iloc[0]) == "2018-01-02", "檔案首列日期不對")
    check(pd.isna(back["DailyReturn"].iloc[0]), "檔案首列 DailyReturn 應為空")
    check(back["NAV"].iloc[1] == 1.1, f"檔案 NAV 不對：{back['NAV'].iloc[1]}")


def test_write_mode_cli() -> None:
    """`--write` 會把窗口寫進指定目錄、計畫 CSV 的 written 標 1。"""
    tmp = TMP_ROOT / "write_cli"
    out_dir = tmp / "non_labelled"
    tmp.mkdir(parents=True, exist_ok=True)
    targets = [target(f"SH{510000 + i}", "行業") for i in range(4)]
    histories = {
        t.code: steady_frame(biz_days(date(2020, 1, 1), 210), base=1.0 + i, step=0.002)
        for i, t in enumerate(targets)
    }
    loader = lambda t: histories[t.code]  # noqa: E731 - 測試用的注入點
    plan_path = tmp / "plan.csv"
    project_before = sorted(p.name for p in dataio.get_raw_dir().glob("*.csv"))
    rc = quiet_main(
        ["--write", "--per-year", "2", "--years", "2020",
         "--plan-out", str(plan_path), "--out-dir", str(out_dir)],
        loader=loader,
        existing=[],
        targets=targets,
        out_dir=str(out_dir),
    )
    check(rc == 0, f"exit code 應是 0，實際 {rc}")
    check(
        sorted(p.name for p in dataio.get_raw_dir().glob("*.csv")) == project_before,
        "測試不可以寫到專案的 data/non_labelled",
    )
    written = sorted(p.name for p in out_dir.glob("*.csv"))
    check(len(written) == 2, f"應寫出 2 個淨值檔，實際 {written}")
    check(all(name.startswith("5100") for name in written), f"檔名應帶代碼：{written}")
    check(all(name.endswith(".csv") and "_2020" in name for name in written),
          f"檔名應含 2020 與 .csv：{written}")
    first = pd.read_csv(out_dir / written[0], encoding="utf-8-sig")
    check(list(first.columns) == ["Date", "NAV", "DailyReturn"], "寫出的檔應是三欄")
    check(len(first) == 210, f"整年窗口應有 210 列，實際 {len(first)}")
    check(pd.isna(first["DailyReturn"].iloc[0]), "首列 DailyReturn 應為空")
    table = pd.read_csv(plan_path, encoding="utf-8-sig")
    check(len(table) == 2, f"計畫表應有 2 列，實際 {len(table)}")
    check(set(table["written"].tolist()) == {1}, "--write 的 written 應全為 1")


def test_bond_floor_and_us_cap() -> None:
    """債券保底（2018/2021/2024/2026 至少 1 窗）與美股每年的上限（預設 3）。"""
    # 1) 2018：12 個高 vol 候選（行業／商品／寬基各 4）+ 1 個超低 vol 債券 →
    #    債券硬塞、擠掉 vol 最低的寬基
    def _year_pool(year: int, base: int = 512000) -> list:
        pool = []
        for i in range(4):
            pool.append(window(target(f"SH{base + i}", "行業"), year, vol=0.40 - 0.01 * i))
        for i in range(4):
            pool.append(window(target(f"SH{base + 100 + i}", "商品"), year, vol=0.36 - 0.01 * i))
        for i in range(4):
            pool.append(window(target(f"SH{base + 200 + i}", plan.BROAD), year, vol=0.32 - 0.01 * i))
        return pool

    bond = target("SH511380", plan.BOND)
    pool = _year_pool(2018) + [window(bond, 2018, vol=0.02)]
    chosen, notes = plan.select_windows(pool, [2018], 12)
    check(len(chosen) == 12, f"債券保底後仍應 12 窗，實際 {len(chosen)}")
    check(
        sum(1 for w in chosen if w.type == plan.BOND) == 1,
        f"2018 應剛好 1 個債券窗，實際 {[w.type for w in chosen]}",
    )
    check("511380" in {w.code for w in chosen}, "債券窗應是 511380")
    check("512203" not in {w.code for w in chosen}, "應擠掉 vol 最低的寬基（512203）")
    check(
        any("債券" in note for note in notes.values()),
        f"應有一筆債券保底備註，實際 {notes}",
    )

    # 2) 非保底年份（2019）不硬塞
    pool19 = _year_pool(2019) + [window(bond, 2019, vol=0.02)]
    chosen19, notes19 = plan.select_windows(pool19, [2019], 12)
    check(
        not any(w.type == plan.BOND for w in chosen19),
        "2019 不是保底年份，不該硬塞債券",
    )
    check(notes19 == {}, f"2019 不該有保底備註，實際 {notes19}")

    # 3) 硬塞也受「同代碼 ≤3 次」限制：前三年已用滿 → 第四年不能再塞
    pool_multi = []
    for year in (2018, 2021, 2024, 2026):
        pool_multi += _year_pool(year)
        pool_multi.append(window(bond, year, vol=0.02))
    chosen_multi, _ = plan.select_windows(pool_multi, [2018, 2021, 2024, 2026], 12)
    uses = {}
    for w in chosen_multi:
        uses[w.code] = uses.get(w.code, 0) + 1
    check(uses.get("511380") == 3, f"511380 應被用滿 3 次，實際 {uses.get('511380')}")
    bond_years = sorted(w.year for w in chosen_multi if w.code == "511380")
    check(bond_years == [2018, 2021, 2024], f"第 4 年（2026）不該再塞，實際 {bond_years}")
    check(
        not any(w.year == 2026 and w.type == plan.BOND for w in chosen_multi),
        "2026 沒有可用債券代碼時就 0 債券窗（不重複用同一檔）",
    )

    # 4) 美股每年上限：預設 3，可用 max_per_us 覆寫或關掉
    us = [target(f"US.T{i}", plan.US, "us") for i in range(6)]
    ind = [target(f"SH{513000 + i}", "行業") for i in range(6)]
    pool_us = [window(t, 2020, vol=0.60 - 0.01 * i) for i, t in enumerate(us)]
    pool_us += [window(t, 2020, vol=0.30 - 0.01 * i) for i, t in enumerate(ind)]
    chosen_us, _ = plan.select_windows(pool_us, [2020], 12)
    dist_us = dict(plan.type_distribution(chosen_us))
    check(dist_us.get(plan.US) == 3, f"美股每年應只 3 窗，實際 {dist_us.get(plan.US)}")
    check(
        dist_us.get("行業") == 4,
        f"剩餘名額由其他類型按 vol 補（行業上限 4），實際 {dist_us.get('行業')}",
    )
    check(len(chosen_us) == 7, f"3 美股 + 4 行業 = 7 窗，實際 {len(chosen_us)}")
    chosen_us2, _ = plan.select_windows(pool_us, [2020], 12, max_per_us=None)
    check(
        dict(plan.type_distribution(chosen_us2)).get(plan.US) == plan.MAX_PER_TYPE,
        "max_per_us=None 時美股只受一般類型上限（4）限制",
    )
    chosen_us3, _ = plan.select_windows(pool_us, [2020], 12, max_per_us=2)
    check(
        dict(plan.type_distribution(chosen_us3)).get(plan.US) == 2,
        "max_per_us=2 應只選 2 檔美股",
    )
    check(plan.MAX_PER_US == 3, "美股上限常數應是 3")
    check(
        list(plan.BOND_FLOOR_YEARS) == [2018, 2021, 2024, 2026],
        f"債券保底年份應是 2018/2021/2024/2026，實際 {plan.BOND_FLOOR_YEARS}",
    )
    args = plan.build_parser().parse_args([])
    check(
        args.max_per_type == plan.MAX_PER_TYPE and args.max_per_us == plan.MAX_PER_US,
        f"CLI 預設上限應是 4／3，實際 {args.max_per_type}／{args.max_per_us}",
    )
    check(
        plan.build_parser().parse_args(["--max-per-us", "2"]).max_per_us == 2,
        "--max-per-us 應可覆寫",
    )

    # 5) 計畫 CSV 必須是純 utf-8（無 BOM）
    out = TMP_ROOT / "plan_utf8.csv"
    plan.write_plan([plan._plan_row(chosen[0], written=0, note="")], out)
    raw = out.read_bytes()
    check(not raw.startswith(b"\xef\xbb\xbf"), "計畫 CSV 不該有 UTF-8 BOM")
    check(
        raw.decode("utf-8").splitlines()[0] == ",".join(plan.PLAN_COLUMNS),
        "計畫 CSV 表頭應是固定欄序",
    )


def test_helpers() -> None:
    """parse_years / file_code / min_days_for 這些小工具。"""
    check(plan.parse_years("2018-2021") == [2018, 2019, 2020, 2021], "區間解析不對")
    check(plan.parse_years("2018,2020") == [2018, 2020], "逗號清單解析不對")
    check(plan.parse_years("2018-2019,2023") == [2018, 2019, 2023], "混合解析不對")
    check(plan.parse_years("2020,2019,2020") == [2019, 2020], "應去重並排序")
    try:
        plan.parse_years("2026-2018")
    except ValueError:
        check(True, "")
    else:
        check(False, "反向區間應丟 ValueError")

    check(plan.file_code("SH510300") == "510300", "SH 前綴應去掉")
    check(plan.file_code("SZ159915") == "159915", "SZ 前綴應去掉")
    check(plan.file_code("US.SPY") == "SPY", "US. 前綴應去掉")
    check(plan.file_code("162411") == "162411", "基金代碼原樣保留")
    check(plan.file_code("000216") == "000216", "基金代碼原樣保留")

    check(plan.MIN_DAYS == 200 and plan.MIN_DAYS_2026 == 180, "門檻常數不對")
    check(plan.MAX_PER_CODE == 3 and plan.MAX_PER_TYPE == 4, "上限常數不對")
    check(plan.OVERLAP_LIMIT == 0.5, "重疊門檻應是 0.5")
    check(plan.BROAD == "寬基", "寬基常數不對")
    check(len(plan.TARGETS) > 20, "內建標的清單太少")
    codes = [t.code for t in plan.TARGETS]
    check(len(codes) == len(set(codes)), "內建清單有重複代碼")
    check(
        all(t.type in plan.TYPE_ORDER for t in plan.TARGETS),
        "每個標的的類型都必須是 TYPE_ORDER 之一",
    )
    check(
        all(t.market in {"fund", "stock", "us"} for t in plan.TARGETS),
        "抓取方式只能是 fund/stock/us",
    )


TESTS = (
    test_year_window_boundaries,
    test_min_days_threshold,
    test_annual_vol_matches_hand_calc,
    test_per_year_and_code_cap,
    test_type_cap_and_broad_floor,
    test_overlap_dedupe,
    test_cli_dry_run_and_per_year,
    test_write_mode_and_three_columns,
    test_write_mode_cli,
    test_bond_floor_and_us_cap,
    test_helpers,
)


def main() -> int:
    """跑全部測試；全部都過才印 ALL PASS。"""
    assert TMP_ROOT.parent.name == ".tmp", f"暫存目錄必須在 data/.tmp 底下：{TMP_ROOT}"
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    passed = 0
    try:
        for test in TESTS:
            print(f"[{passed + 1}/{len(TESTS)}] {test.__name__} …", flush=True)
            test()
            passed += 1
    finally:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)
    assert not TMP_ROOT.exists(), f"暫存目錄沒清掉：{TMP_ROOT}"
    print(f"ALL PASS {passed}/{len(TESTS)}（{CHECKS} 項檢查）")
    return 0 if passed == len(TESTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
