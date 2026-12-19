"""tests/test_segment_model.py — 段分類器/溫度/長度 prior/ensemble 自檢。"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import segment_model as SM  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def main() -> int:
    # apply_temperature
    p = np.array([[0.7, 0.2, 0.1, 0.0], [0.2, 0.6, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]])
    p = np.clip(p, 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    t1 = SM.apply_temperature(p, 1.0)
    check(np.allclose(t1, p, atol=1e-9), "T=1 不變")
    hot = SM.apply_temperature(p, 2.0)
    cold = SM.apply_temperature(p, 0.5)
    check(np.allclose(hot.sum(axis=1), 1.0) and np.allclose(cold.sum(axis=1), 1.0), "溫度後列和為 1")
    check(hot[:1].max() < p[:1].max(), "T>1 更平滑")
    check(cold[:1].max() > p[:1].max(), "T<1 更尖銳")
    check(np.allclose(hot[2], 0.25), "均勻分布不變")

    # multiclass_logloss
    y = np.array([0, 1, 2, 3])
    pe = np.full((4, 4), 0.25)
    check(abs(SM.multiclass_logloss(pe, y) - np.log(4.0)) < 1e-9, "均勻分布 logloss = log4")
    pg = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7]])
    check(SM.multiclass_logloss(pg, y) < SM.multiclass_logloss(pe, y), "正確預測 logloss 較低")

    # fit_temperature：建構真實溫度 2 的 softmax，再以 T=1 機率過度自信 → 應擬合回 ~2
    rng = np.random.default_rng(11)
    n = 3000
    logits = rng.normal(0.0, 1.5, size=(n, 4))
    true_p = SM._softmax_rows(logits / 2.0)
    labels = np.array([rng.choice(4, p=true_p[i]) for i in range(n)])
    sharp = SM._softmax_rows(logits)
    fitted = SM.fit_temperature(sharp, labels)
    check(1.2 < fitted < 3.5, f"溫度擬合在合理範圍（got {fitted:.3f}）")
    check(SM.multiclass_logloss(SM.apply_temperature(sharp, fitted), labels) < SM.multiclass_logloss(sharp, labels), "校準後 NLL 降低")
    perfect = np.zeros((n, 4))
    perfect[np.arange(n), labels] = 1.0
    fit_perfect = SM.fit_temperature(SM.apply_temperature(perfect, 1.0) * 0.999 + 0.001 / 4, labels)
    check(0.05 <= fit_perfect <= 8.5 and np.isfinite(fit_perfect), "fit_temperature 可執行且有限")
    check(np.isfinite(SM.fit_temperature(sharp, labels)), "fit_temperature 回傳有限值")

    # fit_length_prior
    lens = [[10, 12, 14, 16, 18], [5, 6, 7, 8], [30, 32, 34, 36]]
    prior = SM.fit_length_prior(lens, sigma=2.0)
    check(prior.shape == (37, 3), "length prior 形狀 (max_len+1,3)")
    check(np.all(np.isfinite(prior)), "length prior 有限")
    for ci in range(3):
        total = float(np.exp(prior[1:, ci]).sum())
        check(abs(total - 1.0) < 1e-6, f"class {ci} length prior 正規化")
    check(prior[1:, 0].argmax() + 1 == 14, "up 先驗峰值在 14")
    check(prior[1:, 1].argmax() + 1 == 6 or prior[1:, 1].argmax() + 1 == 7, "down 先驗峰值約 6-7")
    check(prior[1:, 2].argmax() + 1 == 33 or prior[1:, 2].argmax() + 1 == 34, "range 先驗峰值約 33-34")
    check(prior[1:, 0][20] < prior[1:, 0][13], "遠離分佈的長度 log 較低")
    p2 = SM.fit_length_prior(lens, sigma=2.0, max_len=100)
    check(p2.shape == (101, 3), "指定 max_len")
    check(all(abs(float(np.exp(p2[1:, ci]).sum()) - 1.0) < 1e-6 for ci in range(3)), "指定 max_len 後各類仍正規化")

    # IntervalClassifier 擬合/校準/儲存
    X = np.vstack(
        [
            rng.normal(0.0, 1.0, size=(80, 5)) + np.array([3, 0, 0, 0, 0]),
            rng.normal(0.0, 1.0, size=(80, 5)) + np.array([0, 3, 0, 0, 0]),
            rng.normal(0.0, 1.0, size=(80, 5)) + np.array([0, 0, 3, 0, 0]),
            rng.normal(0.0, 1.0, size=(80, 5)) + np.array([0, 0, 0, 3, 0]),
        ]
    )
    yy = np.repeat(np.arange(4), 80)
    cfg = {"segment_model": {"max_iter": 30, "learning_rate": 0.1, "min_samples_leaf": 5}}
    clf = SM.IntervalClassifier.fit(X, yy, cfg, seed=3)
    check(isinstance(clf, SM.IntervalClassifier), "IntervalClassifier.fit")
    proba = clf.predict_proba(X)
    check(proba.shape == (320, 4), "predict_proba 形狀")
    check(np.allclose(proba.sum(axis=1), 1.0), "predict_proba 列和為 1")
    check(float(np.mean(proba.argmax(axis=1) == yy)) > 0.95, "可分類合成資料")
    raw = clf.raw_proba(X)
    check(np.allclose(raw, proba), "未校準 raw 相同")
    dproba = clf.predict_dir_proba(X)
    check(dproba.shape == (320, 3) and np.allclose(dproba.sum(axis=1), 1.0), "方向條件機率正規化")
    clf.set_temperature(2.0)
    check(clf.temperature == 2.0 and clf.temperature_fitted, "set_temperature")
    check(not np.allclose(clf.predict_proba(X), raw), "溫度改變機率")
    prior_trim = prior[:40].copy()
    clf.length_prior = prior_trim
    clf.metadata = {"note": "test"}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "clf.pkl"
        clf.save(path)
        loaded = SM.IntervalClassifier.load(path)
        check(isinstance(loaded, SM.IntervalClassifier), "load 回原類型")
        check(loaded.temperature == 2.0 and loaded.temperature_fitted, "溫度保存")
        check(np.allclose(loaded.length_prior, prior_trim), "長度先驗保存")
        check(loaded.metadata == {"note": "test"}, "metadata 保存")
        check(np.allclose(loaded.predict_proba(X), clf.predict_proba(X), atol=1e-9), "預測一致")

    # Ensemble
    clf2 = SM.IntervalClassifier.fit(X, yy, cfg, seed=4)
    clf2.set_temperature(1.5)
    prior2 = SM.fit_length_prior(lens, sigma=2.0, max_len=40)
    ens = SM.EnsembleSegmentClassifier([clf, clf2])
    pe = ens.predict_proba(X)
    want = (clf.predict_proba(X) + clf2.predict_proba(X)) / 2.0
    check(np.allclose(pe, want, atol=1e-9), "ensemble soft voting")
    check(ens.length_prior.shape[1] == 3, "ensemble length_prior")
    check(np.allclose(np.exp(ens.length_prior[1:]).sum(axis=0), 1.0), "ensemble 平均後正規化 per class")
    de = ens.predict_dir_proba(X)
    check(np.allclose(de.sum(axis=1), 1.0), "ensemble 方向機率正規化")
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, c in enumerate([clf, clf2]):
            pp = Path(td) / f"c{i}.pkl"
            c.save(pp)
            paths.append(pp)
        ens2 = SM.load_ensemble(paths)
        check(np.allclose(ens2.predict_proba(X), ens.predict_proba(X), atol=1e-9), "load_ensemble 一致")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
