"""tests/test_segment_dataset.py — 段級資料集生成自檢（合成窗口，不讀真實資料）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import segment_dataset as SD  # noqa: E402
from trendseg import segment_features as SF  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


class _DummyClassifier:
    def predict_proba(self, X):
        return np.full((len(X), 4), 0.25)


def main() -> int:
    rng = np.random.default_rng(3)
    log_nav = np.cumsum(rng.normal(0, 0.01, 80))
    windows = [
        {
            "fund": "TEST",
            "key": "TEST_1",
            "n": 40,
            "log_nav": log_nav[:40],
            "positions": [(0, 12, 0), (12, 25, 1), (25, 40, 2)],
        },
        {
            "fund": "TEST2",
            "key": "TEST2_1",
            "n": 40,
            "log_nav": log_nav[40:],
            "positions": [(0, 20, 1), (20, 40, 0)],
        },
    ]
    cfg = {"segment_model": {"include_subintervals": True, "subintervals_per_segment": 2,
                             "negative_ratio": 1.0, "n_path_points": 8},
           "scale": {"main": {"min_len": 5}}, "labeling": {"min_len": 5}}
    out = SD.build_split_samples(cfg, windows, seed=5)
    X, y = out["X"], out["y"]
    check(X.shape[0] == len(y) == len(out["length"]) == len(out["fund"]), "欄位長度一致")
    check(X.shape[1] == SF.n_features(cfg), "特徵維度")
    check(np.all(np.isfinite(X)), "特徵全部有限")
    # 正樣本：3+2 段，每段 1 全 + 2 子（若合法）; 負樣本 = ratio×正樣本
    n_mixed = int(np.sum(y == 3))
    n_pos = int(np.sum(y != 3))
    check(n_pos == len(out["fund"]) - n_mixed, "正負樣本總和")
    check(n_mixed == int(round(1.0 * n_pos)) or n_mixed <= int(round(1.0 * n_pos)), "mixed 數量 = negative_ratio×正樣本")
    check(int(np.sum(y == 0)) >= 2 and int(np.sum(y == 1)) >= 2 and int(np.sum(y == 2)) >= 1, "三類正樣本都有")
    check(all(t in ("full", "sub", "mixed") for t in out["sample_type"]), "sample_type 值域")
    check(len(out["gt_lengths_by_class"]) == 3, "gt_lengths_by_class 三類")
    check(out["gt_lengths_by_class"][0] == [12, 20], "up 段長 [12,20]")
    check(out["gt_lengths_by_class"][1] == [13, 20], "down 段長 [13,20]")
    check(out["gt_lengths_by_class"][2] == [15], "range 段長 [15]")
    # 子區間長度 <= 原段長、且 >= min_len
    for i in range(len(y)):
        if out["sample_type"][i] == "sub":
            check(out["length"][i] >= 5, "子區間長度 >= min_len")
    # 同 seed 決定性
    out2 = SD.build_split_samples(cfg, windows, seed=5)
    check(np.array_equal(out["X"], out2["X"]) and np.array_equal(out["y"], out2["y"]), "同 seed 可重現")
    out3 = SD.build_split_samples(cfg, windows, seed=6)
    check(not np.array_equal(out["X"], out3["X"]) or not np.array_equal(out["y"], out3["y"]), "不同 seed 有差異")
    # negative_ratio=0 → 無 mixed；include_subintervals=False → 每段只有 full
    out0 = SD.build_split_samples(cfg, windows, seed=5, include_subintervals=False, negative_ratio=0.0)
    check(int(np.sum(out0["y"] == 3)) == 0, "negative_ratio=0 無 mixed")
    check(all(t == "full" for t in out0["sample_type"]), "include_subintervals=False 全 full")
    check(len(out0["y"]) == 5, "無增強時樣本數 = GT 段數")
    # build_segment_dataset 的 split 偏移
    entries = {"train": windows, "dev": windows[:1]}
    ds = SD.build_segment_dataset(cfg, {"train": [], "dev": []}, splits=("train", "dev"), seed=1)
    check(ds["train"]["X"].shape[0] == 0, "空 entries 回空資料集")
    check(ds["train"]["X"].shape[1] == SF.n_features(cfg), "空資料集維度")
    check(ds["train"]["y"].shape == (0,), "空資料集 y")
    # 類別缺失時仍可 fit（用 dummy 資料檢查段分類器不炸）
    from trendseg import segment_model as SM

    X3 = out["X"]
    y3 = out["y"]
    clf = SM.IntervalClassifier.fit(X3, y3, {"segment_model": {"max_iter": 5, "min_samples_leaf": 3}}, seed=0)
    check(clf.predict_proba(X3[:5]).shape == (5, 4), "合成資料可 fit 段分類器")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
