"""訓練骨架的自我檢查（純 Python 收集器，不是 pytest）。

跑法::

    $env:PATH = "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\Library\\bin;" + $env:PATH
    C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe -X utf8 tests\\test_train_arch.py

全部用「合成隨機小陣列」（N<=2, T<=24, hidden<=8），不載入 data/ 下任何標注，
也不設定 ``TRENDSEG_ALLOW_TRAIN``。最重要的檢查是數值梯度（check_gradients）：
解析梯度必須對得上中心差分，否則整份反向傳播就是錯的。
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from trendseg.model import (  # noqa: E402
    N_DIR,
    PARAM_KEYS,
    forward,
    init_params,
    load_params,
    loss_and_grads,
    param_norm,
    save_params,
    softmax,
)
from trendseg.train import (  # noqa: E402
    TRAIN_ENV_VAR,
    Adam,
    TrainConfig,
    batches,
    main,
    run_cv,
    train_loop,
)

CHECKS: list[tuple[str, callable]] = []

#: 數值梯度檢查的實際最大相對誤差（main() 會印出來）。
GRAD_WORST = {"value": float("nan")}


def check(name):
    """註冊一個檢查。"""

    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# --------------------------------------------------------------------------- #
# 合成資料
# --------------------------------------------------------------------------- #
def _make_ds(n=2, t=24, f=5, seed=0) -> dict:
    """造一個小資料集（形狀與 train_data.load_dataset 相同，內容純隨機）。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, t, f)).astype(np.float32)
    y_dir = rng.integers(0, N_DIR, size=(n, t)).astype(np.int64)
    y_bnd = rng.uniform(0.0, 1.0, size=(n, t - 1)).astype(np.float32)
    mask = np.ones((n, t), dtype=np.float32)
    return {
        "X": X,
        "y_dir": y_dir,
        "y_bnd": y_bnd,
        "mask": mask,
        "fund": np.asarray([f"F{i}" for i in range(n)], dtype=object),
        "meta": {"funds": [f"F{i}" for i in range(n)], "features": [f"f{i}" for i in range(f)]},
    }


def _small_problem(seed=7):
    """數值梯度用的固定問題（float64，讓中心差分乾淨）。"""
    rng = np.random.default_rng(seed)
    feats, hid, batch, length = 4, 6, 1, 12
    params = {
        key: value.astype(np.float64)
        for key, value in init_params(rng, feats, hidden=hid).items()
    }
    X = rng.standard_normal((batch, length, feats)).astype(np.float64)
    y_dir = rng.integers(0, N_DIR, size=(batch, length)).astype(np.int64)
    y_bnd = rng.uniform(0.15, 0.85, size=(batch, length - 1)).astype(np.float64)
    mask = np.ones((batch, length), dtype=np.float64)
    return params, X, y_dir, y_bnd, mask


# --------------------------------------------------------------------------- #
# 1. 參數 key 與 forward 形狀
# --------------------------------------------------------------------------- #
@check("init_params key 齊全、forward 形狀正確 (B=2,T=17,F=6)")
def check_shapes():
    rng = np.random.default_rng(0)
    params = init_params(rng, 6, hidden=8)
    assert set(params) == set(PARAM_KEYS), f"key 不符：{sorted(set(params) ^ set(PARAM_KEYS))}"
    for key in PARAM_KEYS:
        arr = params[key]
        assert isinstance(arr, np.ndarray), f"{key} 不是 ndarray"
        assert arr.dtype == np.float32, f"{key} dtype={arr.dtype}，應為 float32"
        assert np.all(np.isfinite(arr)), f"{key} 初始化出現非有限值"
    assert params["c1_w"].shape == (8, 6, 5), params["c1_w"].shape
    assert params["c2_w"].shape == (8, 8, 5), params["c2_w"].shape
    assert params["res_w"].shape == (6, 8), params["res_w"].shape
    assert params["dir_w"].shape == (8, 3), params["dir_w"].shape
    assert params["bnd_w"].shape == (16, 1), params["bnd_w"].shape

    X = np.random.default_rng(1).standard_normal((2, 17, 6)).astype(np.float32)
    dir_logits, bnd_logits = forward(params, X)
    assert dir_logits.shape == (2, 17, 3), dir_logits.shape
    assert bnd_logits.shape == (2, 16), bnd_logits.shape
    assert dir_logits.dtype == np.float32 and bnd_logits.dtype == np.float32


# --------------------------------------------------------------------------- #
# 2. T=1 邊界
# --------------------------------------------------------------------------- #
@check("T=1 時 bnd_logits 形狀 (B,0) 不炸")
def check_single_step():
    rng = np.random.default_rng(0)
    params = init_params(rng, 3, hidden=8)
    X = rng.standard_normal((2, 1, 3)).astype(np.float32)
    dir_logits, bnd_logits = forward(params, X)
    assert dir_logits.shape == (2, 1, 3), dir_logits.shape
    assert bnd_logits.shape == (2, 0), bnd_logits.shape

    loss, grads = loss_and_grads(
        params,
        X,
        np.zeros((2, 1), dtype=np.int64),
        np.zeros((2, 0), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
    )
    assert np.isfinite(loss), loss
    assert set(grads) == set(PARAM_KEYS)
    for key, grad in grads.items():
        assert grad.shape == params[key].shape, f"{key}: {grad.shape} != {params[key].shape}"
        assert np.all(np.isfinite(grad)), f"{key} 梯度非有限"


# --------------------------------------------------------------------------- #
# 3. 數值梯度（本任務最重要）
# --------------------------------------------------------------------------- #
@check("數值梯度：中心差分相對誤差 < 1e-3")
def check_gradients():
    params, X, y_dir, y_bnd, mask = _small_problem()
    eps = 1e-4
    loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask)
    assert np.isfinite(loss), f"loss 非有限：{loss}"
    assert set(grads) == set(PARAM_KEYS), "grads key 與 params 不一致"

    worst = 0.0
    worst_key = ""
    for key in PARAM_KEYS:
        flat = params[key].reshape(-1)
        n = flat.size
        picks = sorted({0, n // 2, n - 1}) if n > 2 else list(range(n))
        for j in picks:
            old = float(flat[j])
            flat[j] = old + eps
            loss_plus, _ = loss_and_grads(params, X, y_dir, y_bnd, mask)
            flat[j] = old - eps
            loss_minus, _ = loss_and_grads(params, X, y_dir, y_bnd, mask)
            flat[j] = old
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            analytic = float(grads[key].reshape(-1)[j])
            denom = max(1e-8, abs(numeric) + abs(analytic))
            rel = abs(numeric - analytic) / denom
            if rel > worst:
                worst, worst_key = rel, f"{key}[{j}]"
    GRAD_WORST["value"] = worst
    assert worst < 1e-3, f"最大相對誤差 {worst:.3e}（{worst_key}）超過 1e-3"


# --------------------------------------------------------------------------- #
# 4. mask=0 的日子不影響損失
# --------------------------------------------------------------------------- #
@check("mask=0 的日子改 y_dir 不影響 loss")
def check_mask_invariance():
    params, X, y_dir, _, _ = _small_problem(seed=11)
    mask = np.ones_like(y_dir, dtype=np.float64)
    mask[:, 3] = 0.0  # 第 3 天不算方向損失
    y_bnd = np.full((X.shape[0], X.shape[1] - 1), 0.4, dtype=np.float64)

    loss_a, _ = loss_and_grads(params, X, y_dir, y_bnd, mask)
    y_dir_b = y_dir.copy()
    y_dir_b[:, 3] = (y_dir_b[:, 3] + 1) % N_DIR  # 改掉被 mask 掉那天的標籤
    loss_b, _ = loss_and_grads(params, X, y_dir_b, y_bnd, mask)

    assert abs(loss_a - loss_b) <= 1e-12 * max(1.0, abs(loss_a)), (
        f"mask=0 的日子仍影響 loss：{loss_a!r} vs {loss_b!r}"
    )

    # 反向驗證：同樣改標籤但那天 mask=1，loss 必須變
    mask_c = np.ones_like(mask)
    loss_c, _ = loss_and_grads(params, X, y_dir_b, y_bnd, mask_c)
    loss_d, _ = loss_and_grads(params, X, y_dir, y_bnd, mask_c)
    assert abs(loss_c - loss_d) > 0.0, "mask=1 時改標籤竟然不影響 loss"


# --------------------------------------------------------------------------- #
# 5. class_weight
# --------------------------------------------------------------------------- #
@check("class_weight 改變 loss，且比例正確")
def check_class_weight():
    params, X, _, y_bnd, mask = _small_problem(seed=13)
    y_dir = np.zeros_like(mask, dtype=np.int64)  # 全部 class 0
    w1 = np.asarray([1.0, 1.0, 1.0])
    w2 = np.asarray([2.0, 1.0, 1.0])

    # 只看 CE（bnd_weight=0），把 class 0 權重加倍 → CE 剛好加倍
    ce_base, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, class_weight=w1, bnd_weight=0.0)
    ce_dbl, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, class_weight=w2, bnd_weight=0.0)
    assert ce_base > 0.0, ce_base
    assert abs(ce_dbl - 2.0 * ce_base) <= 1e-9 * abs(ce_dbl), (
        f"class 0 權重加倍後 CE 應加倍：{ce_base!r} → {ce_dbl!r}"
    )

    # 全 class 0 時，改 class 1/2 的權重不應影響 CE
    ce_other, _ = loss_and_grads(
        params, X, y_dir, y_bnd, mask, class_weight=np.asarray([1.0, 5.0, 9.0]), bnd_weight=0.0
    )
    assert abs(ce_other - ce_base) <= 1e-9 * max(1.0, abs(ce_base)), (
        f"無關類別權重竟影響 CE：{ce_base!r} vs {ce_other!r}"
    )

    # 邊界項不受 class_weight 影響：total - ce 在兩組權重下必須相同
    total1, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, class_weight=w1)
    total2, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, class_weight=w2)
    assert abs(total1 - ce_base) > 0.0, "邊界項似乎為 0，這個檢查就沒意義了"
    assert abs((total1 - ce_base) - (total2 - ce_dbl)) <= 1e-9 * max(1.0, abs(total1)), (
        "class_weight 竟然影響了邊界項"
    )
    assert abs(total2 - total1) > 0.0, "class_weight 改變時總 loss 完全沒變"


# --------------------------------------------------------------------------- #
# 6. train_loop 守門
# --------------------------------------------------------------------------- #
@check("train_loop(allow_training=False) raise RuntimeError")
def check_train_guard():
    ds = _make_ds()
    tcfg = TrainConfig(epochs=1, hidden=8)
    try:
        train_loop(ds, tcfg)
    except RuntimeError as exc:
        assert TRAIN_ENV_VAR in str(exc), f"錯誤訊息沒提到守門變數：{exc}"
    else:
        raise AssertionError("allow_training=False 竟然沒有 raise")


# --------------------------------------------------------------------------- #
# 7. main() 守門
# --------------------------------------------------------------------------- #
@check("main() 在沒有 TRENDSEG_ALLOW_TRAIN 時 return 2")
def check_main_guard():
    saved = os.environ.pop(TRAIN_ENV_VAR, None)
    try:
        code = main(["--dataset", "no_such_dataset.npz"])
        assert code == 2, f"main() 應回 2，實際 {code!r}"
    finally:
        os.environ.pop(TRAIN_ENV_VAR, None)  # 測試不留痕跡
        if saved is not None:  # pragma: no cover - 正常情況不會進來
            os.environ[TRAIN_ENV_VAR] = saved


# --------------------------------------------------------------------------- #
# 8. 煙霧測試
# --------------------------------------------------------------------------- #
@check("煙霧測試：N=2,T=24,F=5,hidden=8，Adam 3 步 loss 有限、參數有動、無 NaN")
def check_smoke():
    ds = _make_ds(n=2, t=24, f=5, seed=3)
    tcfg = TrainConfig(
        epochs=3,  # N=2、batch_size=2 → 每個 epoch 1 步，3 個 epoch 剛好 3 步
        lr=0.01,
        batch_size=2,
        weight_decay=0.0,
        patience=8,
        seed=1,
        hidden=8,
    )
    before = init_params(np.random.default_rng(1), 5, hidden=8)
    before_norm = param_norm(before)

    result = train_loop(ds, tcfg, allow_training=True, log=lambda *a, **k: None, max_steps=3)
    assert result["n_steps"] == 3, result["n_steps"]
    assert len(result["history"]) >= 1
    losses = [row["loss"] for row in result["history"]]
    assert all(np.isfinite(v) for v in losses), losses
    assert np.isfinite(result["best_loss"])

    after = result["params"]
    assert set(after) == set(PARAM_KEYS)
    for key, arr in after.items():
        assert np.all(np.isfinite(arr)), f"{key} 出現 NaN/Inf"
        assert arr.dtype == np.float32, f"{key} dtype={arr.dtype}"
    moved = abs(param_norm(after) - before_norm)
    assert moved > 1e-9, f"參數 norm 幾乎沒變（{before_norm!r} → {param_norm(after)!r}）"
    print(f"      煙霧 loss 序列：{[round(v, 6) for v in losses]}；norm 變化 {moved:.6f}")


# --------------------------------------------------------------------------- #
# 9. Adam 下降
# --------------------------------------------------------------------------- #
@check("Adam 對二次函數 10 步後 loss 下降")
def check_adam_quadratic():
    target = 1.0
    params = {"w": np.zeros(1, dtype=np.float32)}
    opt = Adam(params, lr=0.1)

    def loss_of():
        return float((params["w"][0] - target) ** 2)

    first = loss_of()
    for _ in range(10):
        grad = np.asarray([2.0 * (params["w"][0] - target)], dtype=np.float32)
        opt.step(params, {"w": grad})
    last = loss_of()
    assert np.isfinite(last)
    assert last < first, f"loss 沒有下降：{first!r} → {last!r}"
    print(f"      二次函數 loss：{first:.6f} → {last:.6e}（w={params['w'][0]:.6f}）")


# --------------------------------------------------------------------------- #
# 10. 參數存讀
# --------------------------------------------------------------------------- #
@check("save_params / load_params roundtrip")
def check_save_load():
    rng = np.random.default_rng(5)
    params = init_params(rng, 4, hidden=6)
    with tempfile.TemporaryDirectory() as tmp:
        path = save_params(params, Path(tmp) / "params")  # 故意不給 .npz
        assert path.exists() and path.suffix == ".npz", path
        loaded = load_params(path)
    assert set(loaded) == set(PARAM_KEYS)
    for key in PARAM_KEYS:
        assert loaded[key].dtype == np.float32
        assert np.array_equal(loaded[key], params[key]), f"{key} roundtrip 不一致"


# --------------------------------------------------------------------------- #
# 11. grads 完整性、全 mask=0 不炸
# --------------------------------------------------------------------------- #
@check("grads key/形狀一致、全 mask=0 時 loss=0 且梯度有限")
def check_grads_complete():
    params, X, y_dir, y_bnd, mask = _small_problem(seed=17)
    loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask)
    assert set(grads) == set(PARAM_KEYS)
    for key in PARAM_KEYS:
        assert grads[key].shape == params[key].shape, f"{key} 形狀不符"
        assert grads[key].dtype == params[key].dtype, f"{key} dtype 不符"
        assert np.all(np.isfinite(grads[key])), f"{key} 梯度非有限"

    zero_mask = np.zeros_like(mask)
    loss0, grads0 = loss_and_grads(params, X, y_dir, y_bnd, zero_mask)
    assert loss0 == 0.0, f"全 mask=0 時 loss 應為 0，實際 {loss0!r}"
    for key, grad in grads0.items():
        assert np.all(np.isfinite(grad)), f"{key} 在 mask=0 時梯度非有限"
        assert np.allclose(grad, 0.0), f"{key} 在 mask=0 時梯度應為 0"


# --------------------------------------------------------------------------- #
# 12. softmax 與 batches
# --------------------------------------------------------------------------- #
@check("softmax 正規化、batches 覆蓋全部樣本")
def check_softmax_batches():
    logits = np.asarray([[1000.0, 0.0, -1000.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    probs = softmax(logits)
    assert np.all(np.isfinite(probs)), probs
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6), probs.sum(axis=-1)
    assert abs(probs[0, 0] - 1.0) < 1e-6, "大數值 softmax 不穩定"

    rng = np.random.default_rng(0)
    idx = batches(10, 4, rng)
    assert sum(len(b) for b in idx) == 10
    assert sorted(np.concatenate(idx).tolist()) == list(range(10))
    assert [len(b) for b in idx] == [4, 4, 2], [len(b) for b in idx]


# --------------------------------------------------------------------------- #
# 13. cfg 串接：train_loop 把 cfg 傳進 batch_loss
# --------------------------------------------------------------------------- #
def _quiet(*_args, **_kwargs) -> None:
    """no-op log，避免訓練訊息洗版。"""


def _cfg_train_cfg() -> TrainConfig:
    """cfg 串接檢查用的固定超參數（N=6、batch_size=3 → 每個 epoch 剛好 2 步）。"""
    return TrainConfig(
        epochs=1,
        lr=0.01,
        batch_size=3,
        weight_decay=0.0,
        patience=8,
        seed=5,
        hidden=8,
    )


@check("cfg 串接：train_loop 的 bnd_weight 0.0 vs 1.0 會改變 epoch loss")
def check_cfg_bnd_weight_reaches_loss():
    ds = _make_ds(n=6, t=20, f=8, seed=21)
    tcfg = _cfg_train_cfg()

    losses = {}
    for bnd_weight in (0.0, 1.0):
        result = train_loop(
            ds,
            tcfg,
            allow_training=True,
            log=_quiet,
            max_steps=2,
            cfg={"model": {"bnd_weight": bnd_weight}},
        )
        assert result["n_steps"] == 2, f"bnd_weight={bnd_weight}：n_steps={result['n_steps']}"
        assert len(result["history"]) == 1, f"bnd_weight={bnd_weight}：{result['history']}"
        loss = float(result["history"][0]["loss"])
        assert np.isfinite(loss), f"bnd_weight={bnd_weight}：loss 非有限 {loss!r}"
        assert np.isfinite(result["best_loss"]), result["best_loss"]
        assert set(result["params"]) == set(PARAM_KEYS)
        for key, arr in result["params"].items():
            assert np.all(np.isfinite(arr)), f"bnd_weight={bnd_weight}：{key} 出現 NaN/Inf"
        losses[bnd_weight] = loss

    l0, l1 = losses[0.0], losses[1.0]
    rel = abs(l1 - l0) / max(1e-12, abs(l0))
    assert rel > 1e-3, f"bnd_weight 沒傳進 loss（0.0 → {l0!r}，1.0 → {l1!r}，相對差 {rel:.3e}）"
    print(f"      epoch loss：bnd_weight=0.0 → {l0:.6f}，1.0 → {l1:.6f}（相對差 {rel:.3e}）")


@check("cfg 串接：cfg=None 與 bnd_weight=0.3（模型預設值）loss 相同")
def check_cfg_default_bnd_weight():
    ds = _make_ds(n=6, t=20, f=8, seed=23)
    tcfg = _cfg_train_cfg()

    res_none = train_loop(ds, tcfg, allow_training=True, log=_quiet, max_steps=2)
    res_cfg = train_loop(
        ds,
        tcfg,
        allow_training=True,
        log=_quiet,
        max_steps=2,
        cfg={"model": {"bnd_weight": 0.3}},
    )
    assert res_none["n_steps"] == 2 and res_cfg["n_steps"] == 2
    l_none = float(res_none["history"][0]["loss"])
    l_cfg = float(res_cfg["history"][0]["loss"])
    assert np.isfinite(l_none) and np.isfinite(l_cfg), (l_none, l_cfg)
    assert abs(l_none - l_cfg) < 1e-9, (
        f"cfg=None 與 bnd_weight=0.3 應走同一條預設路徑：{l_none!r} vs {l_cfg!r}"
    )
    print(f"      預設路徑 loss：cfg=None → {l_none:.6f}，0.3 → {l_cfg:.6f}")


@check("cfg 串接：run_cv(k=2) 下傳 cfg，每折 best_loss 有限、params key 齊全")
def check_cfg_run_cv():
    ds = _make_ds(n=6, t=20, f=8, seed=29)  # 6 檔基金各 1 個樣本
    tcfg = _cfg_train_cfg()

    result = run_cv(
        ds,
        tcfg,
        k=2,
        allow_training=True,
        log=_quiet,
        cfg={"model": {"bnd_weight": 0.0}},
    )
    assert result["k"] == 2, result["k"]
    folds = result["folds"]
    assert len(folds) == 2, f"應回 2 折，實際 {len(folds)}"
    for pos, fold in enumerate(folds):
        assert np.isfinite(fold["best_loss"]), f"fold {pos}：best_loss={fold['best_loss']!r}"
        assert set(fold["params"]) == set(PARAM_KEYS), (
            f"fold {pos}：params key 不符 {sorted(set(fold['params']) ^ set(PARAM_KEYS))}"
        )
        for key, arr in fold["params"].items():
            assert np.all(np.isfinite(arr)), f"fold {pos}：{key} 出現 NaN/Inf"
        assert fold["n_train"] == 5 and fold["n_val"] == 1, (
            f"fold {pos}：n_train={fold['n_train']} n_val={fold['n_val']}"
        )
    print(
        f"      各折 best_loss：{[round(float(f['best_loss']), 6) for f in folds]}；"
        f"params keys={len(folds[0]['params'])}"
    )


# --------------------------------------------------------------------------- #
# 收集器
# --------------------------------------------------------------------------- #
def main_checks() -> int:
    total = len(CHECKS)
    passed = 0
    failures = []
    for name, fn in CHECKS:
        print(f"[{passed + len(failures) + 1}/{total}] {name} ... ", end="", flush=True)
        try:
            fn()
        except Exception:
            failures.append(name)
            print("FAIL")
            traceback.print_exc()
        else:
            passed += 1
            print("ok")

    print("-" * 68)
    if np.isfinite(GRAD_WORST["value"]):
        print(f"梯度檢查最大相對誤差：{GRAD_WORST['value']:.3e}")
    if failures:
        print(f"FAILED {passed}/{total}")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"ALL PASS {passed}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main_checks())
