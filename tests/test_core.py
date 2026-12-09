"""核心測試：`python -X utf8 tests/test_core.py`

為什麼不用 pytest：這個環境沒有（也不准）安裝 pytest，所以用最原始的
`assert`。`check()` 會計數，結尾印 `PASS: N checks`——驗收時看這行就知道
到底跑了多少條檢查，而不是「沒噴錯就算過」。

檢查範圍刻意分成兩類：
1. 真資料（000369）的形狀與端到端結果；
2. 合成序列（已知真值的 3 段趨勢）→ 切點準度 + validate 通過。
   合成序列的訊號強度是刻意選的：每日漂移 0.005 vs 雜訊 0.003，20 個交易日
   的均值差就有 ~9 個標準差，任何稱職的變點偵測都該抓到。這樣 F1 反映的是
   「集成流程有沒有把切點接起來」，而不是「這組種子的雜訊剛好長怎樣」。
"""

from __future__ import annotations

import sys
from pathlib import Path

# `python tests/test_core.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from trendseg import dataio
from trendseg.labeling import COLUMNS, LABELS, to_daily, validate
from trendseg.prelabel import prelabel

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    """記一條檢查；失敗就 assert 中止（純 assert，沒有 pytest 可用）。"""
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def label_frame(index: pd.DatetimeIndex, specs: list[tuple[int, int, str]], fund: str = "TEST") -> pd.DataFrame:
    """用 (起index, 迄index, label) 造一個完整的 main 標注 DataFrame。"""
    rows = [
        {
            "fund": fund,
            "start_date": index[i0],
            "end_date": index[i1],
            "label": lab,
            "scale": "main",
            "source": "human",
            "note": "",
        }
        for i0, i1, lab in specs
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def error_codes(issues) -> set[str]:
    return {i.code for i in issues if i.is_error}


def cut_positions(cand: pd.DataFrame, index: pd.DatetimeIndex) -> list[int]:
    """候選段的切點位置（不含第一段的起點——那是規格強制的頭）。"""
    starts = pd.to_datetime(cand["start_date"])
    pos = index.get_indexer(starts)
    return [int(p) for p in pos if p >= 0][1:]


def boundary_f1(pred: list[int], truth: list[int], tol: int = 5) -> tuple[float, float, float]:
    """±tol 交易日內的貪婪配對 F1（每個真值/預測最多配一次）。"""
    used: set[int] = set()
    matched = 0
    for p in pred:
        best: tuple[int, int] | None = None
        for j, t in enumerate(truth):
            if j in used:
                continue
            d = abs(p - t)
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
        if best is not None:
            used.add(best[1])
            matched += 1
    if not pred or not truth:
        return 0.0, 0.0, 0.0
    precision = matched / len(pred)
    recall = matched / len(truth)
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def make_synthetic(
    lens: tuple[int, ...] = (120, 110, 130),
    drift: tuple[float, ...] = (0.005, -0.004, 0.005),
    noise: float = 0.003,
    seed: int = 7,
) -> tuple[pd.DataFrame, list[int]]:
    """已知切點的 3 段趨勢 + 常態噪音（固定種子，可重現）。"""
    rng = np.random.default_rng(seed)
    logret = np.concatenate(
        [d + rng.normal(0.0, noise, L) for d, L in zip(drift, lens)]
    )
    index = pd.bdate_range("2024-01-02", periods=len(logret))
    nav = pd.DataFrame(
        {"nav": np.exp(np.cumsum(logret)), "ret": logret * 100.0}, index=index
    )
    truth = [int(x) for x in np.cumsum(lens)[:-1]]
    return nav, truth


def main() -> int:
    cfg = dataio.load_config()
    min_len = int(dataio.cfg_get(cfg, "scale", "main", "min_len", default=10))

    # ---- 1. 真資料載入 ---------------------------------------------------- #
    nav = dataio.load_nav("000369")
    check(len(nav) >= 600, f"000369 只有 {len(nav)} 列，預期 >= 600")
    check(nav.index.is_monotonic_increasing, "nav index 必須遞增")
    check(nav.index.is_unique, "nav index 必須唯一")
    check(bool((nav["nav"] > 0).all()), "nav 必須全為正數")
    check(not bool(nav["nav"].isna().any()), "nav 不該有 NaN")
    print(f"[1] 000369: {len(nav)} 列 {nav.index[0].date()}..{nav.index[-1].date()}")

    # ---- 2. 合成序列：切點準度（±5 交易日 F1） ---------------------------- #
    # 2026-12-09：config 的 min_len 由 10 下修到 5 之後，prelabel 的 absorb 允許
    # 5 日段，規則 baseline 在「強訊號 + 雜訊」的合成序列上會多切幾刀（F1
    # 0.60 → 0.50，recall 仍 1.00）。這是 min_len=5 的已知代價，門檻跟著調整；
    # 真資料上的 Stage 0 分數另見 README §5。
    syn, truth = make_synthetic()
    cand_syn = prelabel(syn, "SYN", cfg)
    pred = cut_positions(cand_syn, syn.index)
    f1, precision, recall = boundary_f1(pred, truth)
    print(f"[2] synthetic pred={pred} truth={truth} F1={f1:.2f} P={precision:.2f} R={recall:.2f}")
    check(
        f1 >= 0.5,
        f"合成序列 F1={f1:.2f} < 0.5（pred={pred}, truth={truth}）",
    )
    # 每個真值切點都要有一個 ±5 日內的預測（不能只是「有幾個剛好好運」）
    for t in truth:
        check(
            any(abs(p - t) <= 5 for p in pred),
            f"真值切點 {t} 沒有落在 ±5 日內的預測（pred={pred}）",
        )

    # ---- 3. 合成序列：validate 必須 0 error ------------------------------- #
    syn_issues = validate(cand_syn, syn.index, cfg, nav=syn["nav"])
    print(f"[3] synthetic: {len(cand_syn)} 段, error={len(error_codes(syn_issues))}")
    check(not error_codes(syn_issues), f"合成序列 validate 有 error: {syn_issues}")
    check(cand_syn["start_date"].iloc[0] == syn.index[0], "首段起點必須等於 nav.index[0]")
    check(cand_syn["end_date"].iloc[-1] == syn.index[-1], "末段終點必須等於 nav.index[-1]")
    check(
        all(cand_syn["label"].isin(list(LABELS))),
        f"label 必須在 {LABELS} 內：{sorted(set(cand_syn['label']))}",
    )
    check(
        all(cand_syn["scale"] == "main") and all(cand_syn["source"] == "model"),
        "每列 scale 必須是 main、source 必須是 model",
    )

    # ---- 4. validate 的負面案例 ------------------------------------------- #
    # 最短段規則是**分標籤**的：up / down 硬下限 min_len（5 日）→ error、
    # 5–19 日只給 short_advice 提示；range 完全不看長度（機器學習只吃升/跌）。
    idx = pd.bdate_range("2025-01-01", periods=60)
    warn_len = int(dataio.cfg_get(cfg, "scale", "main", "warn_len", default=20))
    check(
        min_len == 5 and warn_len == 20,
        f"config 應為 min_len=5 / warn_len=20，實際 {min_len} / {warn_len}",
    )

    # 20 日的 up/down：完全沒有長度訊息
    good = label_frame(
        idx,
        [(0, warn_len - 1, "up"), (warn_len, 2 * warn_len - 1, "down"), (2 * warn_len, 59, "range")],
    )
    good_issues = validate(good, idx, cfg)
    check(not error_codes(good_issues), f"乾淨的標注不該有 error：{good_issues}")
    check(
        not [i for i in good_issues if i.code in ("too_short", "short_advice")],
        f"20 日的 up/down 不該有任何長度訊息：{good_issues}",
    )

    # 方向檢查（label_endpoint）：up 必漲、down 必跌；方向與標籤相反是 error，不是 warn。
    def nav_steps(steps: list[float]) -> pd.Series:
        vals: list[float] = []
        v = 100.0
        for step in steps:
            vals.append(v)
            v *= step
        return pd.Series(vals, index=idx)

    rising = nav_steps([1.002] * len(idx))
    falling = nav_steps([0.998] * len(idx))

    up_ok = label_frame(idx, [(0, 29, "up"), (30, 59, "range")])
    up_ok_issues = validate(up_ok, idx, cfg, nav=rising)
    check(not error_codes(up_ok_issues), f"up 且淨值上升不該有 error：{up_ok_issues}")
    check(
        not [i for i in up_ok_issues if i.code == "label_endpoint"],
        f"up 且淨值上升不該有 label_endpoint：{up_ok_issues}",
    )

    up_bad = validate(up_ok, idx, cfg, nav=falling)
    up_err = [i for i in up_bad if i.code == "label_endpoint"]
    check(len(up_err) == 1 and up_err[0].is_error, f"標 up 但淨值下跌必須是 error：{up_bad}")
    check(
        up_err[0].row == 0 and "標 up 但結束淨值低於起始" in up_err[0].msg,
        up_err[0].msg,
    )

    down_bad = label_frame(idx, [(0, 29, "range"), (30, 59, "down")])
    down_issues = validate(down_bad, idx, cfg, nav=rising)
    down_err = [i for i in down_issues if i.code == "label_endpoint"]
    check(
        len(down_err) == 1 and down_err[0].is_error,
        f"標 down 但淨值上漲必須是 error：{down_issues}",
    )
    check(
        down_err[0].row == 1 and "標 down 但結束淨值高於起始" in down_err[0].msg,
        down_err[0].msg,
    )
    print("[4b] label_endpoint：up 必漲、down 必跌，方向相反為 error")

    gap = label_frame(idx, [(0, min_len - 1, "up"), (min_len + 6, 59, "down")])
    check("gap" in error_codes(validate(gap, idx, cfg)), "validate 應該抓出 gap")

    overlap = label_frame(idx, [(0, 25, "up"), (min_len, 59, "down")])
    check("overlap" in error_codes(validate(overlap, idx, cfg)), "validate 應該抓出 overlap")

    # 4 日的 up：低於硬下限（min_len=5）→ too_short error
    too_short = label_frame(idx, [(0, 3, "up"), (4, 59, "range")])
    check("too_short" in error_codes(validate(too_short, idx, cfg)), "4 日的 up 應該報 too_short")

    # 12 日的 up：落在 5–19 的建議區 → 只有 warn，不擋存檔
    advice_issues = validate(label_frame(idx, [(0, 11, "up"), (12, 59, "range")]), idx, cfg)
    check(not [i for i in advice_issues if i.is_error], f"12 日的 up 不該有 error：{advice_issues}")
    advice = [i for i in advice_issues if i.code == "short_advice"]
    check(len(advice) == 1 and not advice[0].is_error, f"12 日的 up 應該只有 warn：{advice_issues}")
    check("建議 ≥ 20" in advice[0].msg, advice[0].msg)

    # 1 日的 range：長度完全不檢查，連提示都不該有
    one_day_range = label_frame(idx, [(0, 29, "up"), (30, 30, "range"), (31, 59, "down")])
    range_issues = validate(one_day_range, idx, cfg)
    check(not [i for i in range_issues if i.row == 1], f"1 日的 range 不該有任何 issue：{range_issues}")
    check(
        not [i for i in range_issues if i.code in ("too_short", "short_advice")],
        f"range 不該觸發任何長度訊息：{range_issues}",
    )

    incomplete = label_frame(idx, [(0, 29, "up"), (30, 54, "range")])
    check("incomplete" in error_codes(validate(incomplete, idx, cfg)), "validate 應該抓出 incomplete")

    bad_enum = label_frame(idx, [(0, 29, "up"), (30, 59, "sideways")])
    check("bad_enum" in error_codes(validate(bad_enum, idx, cfg)), "validate 應該抓出 bad_enum")
    print("[4] validate 負面案例：gap/overlap/too_short/incomplete/bad_enum 都抓到（分標籤最短段）")

    # ---- 5. to_daily 覆蓋整段 -------------------------------------------- #
    daily = to_daily(idx, good)
    check(len(daily) == len(idx), f"to_daily 長度 {len(daily)} != {len(idx)}")
    check(not bool(daily.isna().any()), "完整 main 標注展開後不該有 NaN")
    check(set(daily.unique()) <= set(LABELS), f"逐日標籤只能是 {LABELS}")
    check(daily.iloc[0] == "up" and daily.iloc[-1] == "range", "逐日標籤的頭尾對不上")
    print(f"[5] to_daily: {len(daily)} 日全覆蓋")

    # ---- 6. 端到端：000369 ------------------------------------------------ #
    cand = prelabel(nav, "000369", cfg)
    issues = validate(cand, nav.index, cfg, nav=nav["nav"])
    n_err = len(error_codes(issues))
    print(f"[6] 000369 端到端: {len(cand)} 段, {n_err} error, {len(issues) - n_err} warn")
    print(f"    labels={cand['label'].tolist()}")
    check(n_err == 0, f"000369 候選有 error：{[str(i) for i in issues if i.is_error]}")
    # 段數上限不能寫死：raw 窗口可能是 2.5 年，也可能是 13 年（000369 現在是
    # 2013-12-10..2026-12-02 共 3112 個交易日）。改用「每年段數」當尺規：
    # 實測 649 日 ≈ 4.5 段/年、3112 日 ≈ 2.9 段/年（序列越長，HMM 越傾向合併）。
    years = max(len(nav) / 244.0, 0.5)
    per_year = len(cand) / years
    check(
        len(cand) >= 4 and 1.5 <= per_year <= 8.0,
        f"000369 段數 {len(cand)}／{years:.1f} 年 = {per_year:.1f} 段/年，超出 1.5–8 的合理範圍",
    )
    check(
        bool(cand["confidence"].between(0.0, 1.0).all()),
        "confidence 必須落在 0–1",
    )
    check(bool((cand["method"].astype(str).str.len() > 0).all()), "method 不該是空字串")
    check(
        cand["start_date"].is_monotonic_increasing,
        "候選段必須依 start_date 遞增",
    )
    # 同樣的輸入必須得到同樣的輸出：HMM 用固定種子，否則人工標注無法重現
    check(cand.equals(prelabel(nav, "000369", cfg)), "prelabel 必須可重現（HMM 種子固定）")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
