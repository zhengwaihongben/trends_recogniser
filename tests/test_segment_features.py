"""tests/test_segment_features.py — 段級形狀特徵自檢（不使用 pytest）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import segment_features as SF  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def main() -> int:
    cfg = {"segment_model": {"n_path_points": 32}}
    names = SF.feature_names(cfg)
    check(len(names) == 49, "32 路徑點 + 17 統計特徵 = 49")
    check(len(set(names)) == 49, "特徵名稱不得重複")
    check(names[0] == "path_00" and names[31] == "path_31", "路徑名稱位置")
    check(names[32:] == SF.STAT_NAMES, "統計特徵名稱順序")
    check(SF.n_features(cfg) == 49, "n_features 一致")
    cfg2 = {"segment_model": {"n_path_points": 8}}
    check(SF.n_features(cfg2) == 25, "n_path_points 改 8 → 8+17")
    check(SF.feature_names(cfg2)[8] == "length", "path 後的統計特徵")
    check(SF.n_features({}) == 49, "預設 32 點")

    rng = np.random.default_rng(7)
    log_nav = np.cumsum(rng.normal(0.0, 0.02, 60))
    y = SF.interval_features(log_nav, 5, 35, cfg)
    check(y.shape == (49,), "單區間特徵形狀")
    check(np.all(np.isfinite(y)), "特徵全部有限")
    # 路徑端點
    check(abs(y[0]) < 1e-12, "path_00 = 0")
    check(abs(y[31] - float(log_nav[34] - log_nav[5])) < 1e-9, "path_last = total_return")
    idx_total = 32 + SF.STAT_NAMES.index("total_return")
    check(abs(y[idx_total] - float(log_nav[34] - log_nav[5])) < 1e-12, "total_return = y_end - y_start")
    idx_len = 32 + SF.STAT_NAMES.index("length")
    check(y[idx_len] == 30.0, "length = end-start")
    idx_log_len = 32 + SF.STAT_NAMES.index("log_length")
    check(abs(y[idx_log_len] - np.log(30.0)) < 1e-12, "log_length")

    # 平移不變
    y2 = SF.interval_features(log_nav + 4.2, 5, 35, cfg)
    check(np.allclose(y, y2, atol=1e-12), "加常數平移不變")
    # 只依賴區間內
    y3 = SF.interval_features(log_nav, 5, 35, cfg)
    check(np.array_equal(y, y3), "同一區間決定性")

    # 常數序列（全 0 報酬）
    flat = np.full(20, 3.14)
    yf = SF.interval_features(flat, 0, 20, cfg)
    check(np.all(np.isfinite(yf)), "常數序列有限")
    check(np.allclose(yf[:32], 0.0), "常數序列路徑為 0")
    check(yf[idx_len] == 20.0, "常數序列 length")
    # L=1
    y1 = SF.interval_features(flat, 0, 1, cfg)
    check(y1.shape == (49,), "L=1 特徵形狀")
    check(np.all(np.isfinite(y1)), "L=1 全部有限")
    check(np.allclose(y1[:32], 0.0), "L=1 路徑為 0")
    check(y1[idx_len] == 1.0, "L=1 length")
    # L=2
    y2r = SF.interval_features(np.array([0.0, 0.1]), 0, 2, cfg)
    check(np.all(np.isfinite(y2r)), "L=2 有限")
    check(abs(y2r[32 + SF.STAT_NAMES.index("total_return")] - 0.1) < 1e-12, "L=2 total_return")

    # 反轉序列：total_return 反號、up_ratio 互補（不含 0 日）
    yneg = SF.interval_features(-log_nav, 5, 35, cfg)
    it = 32 + SF.STAT_NAMES.index("total_return")
    check(abs(yneg[it] + y[it]) < 1e-9, "反轉 total_return 反號")
    iu = 32 + SF.STAT_NAMES.index("up_ratio")
    rets = np.diff(log_nav[5:35])
    zero_frac = float(np.mean(rets == 0.0))
    check(abs((yneg[iu] + y[iu]) - (1.0 - zero_frac)) < 1e-9, "反轉 up_ratio 互補")

    # 單調上升序列：slope > 0、r2=1、max_dd=0
    mono = np.linspace(0.0, 1.0, 30)
    ym = SF.interval_features(mono, 0, 30, cfg)
    isl = 32 + SF.STAT_NAMES.index("slope")
    ir2 = 32 + SF.STAT_NAMES.index("r2")
    idd = 32 + SF.STAT_NAMES.index("max_drawdown")
    check(ym[isl] > 0, "上升序列 slope > 0")
    check(abs(ym[ir2] - 1.0) < 1e-9, "上升序列 r2 = 1")
    check(abs(ym[idd]) < 1e-12, "上升序列 max_drawdown = 0")
    iru = 32 + SF.STAT_NAMES.index("max_runup")
    check(abs(ym[iru] - 1.0) < 1e-9, "上升序列 max_runup = 總漲幅")

    # 批次與單筆一致
    intervals = [(0, 10), (5, 30), (40, 41)]
    X = SF.intervals_matrix(log_nav, intervals, cfg)
    check(X.shape == (3, 49), "批次特徵形狀")
    for row, (s, e) in zip(X, intervals):
        check(np.allclose(row, SF.interval_features(log_nav, s, e, cfg)), "批次列 = 單筆")
    check(SF.intervals_matrix(log_nav, [], cfg).shape == (0, 49), "空批次形狀")

    # 非法區間
    raised = 0
    for s, e in [(5, 5), (6, 5), (-1, 3), (0, 61)]:
        try:
            SF.interval_features(log_nav, s, e, cfg)
        except ValueError:
            raised += 1
    check(raised == 4, "非法區間 raise ValueError")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
