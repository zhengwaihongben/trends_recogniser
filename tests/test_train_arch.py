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
    bnd_in_dim,
    forward,
    init_params,
    load_params,
    loss_and_grads,
    offset_targets,
    param_norm,
    save_params,
    soften_bnd_targets,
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
# 4b. bnd_mask：真邊界正例不得被方向忽略帶濾掉
# --------------------------------------------------------------------------- #
@check("bnd_mask：方向 mask 全關時，真邊界仍能計入邊界 loss")
def check_bnd_mask_keeps_positives():
    params, X, y_dir, _, _ = _small_problem(seed=57)
    batch, length = y_dir.shape
    mask = np.zeros((batch, length), dtype=np.float64)  # 舊 pair_mask 全關
    y_bnd = np.zeros((batch, length - 1), dtype=np.float64)
    y_bnd[:, 4] = 1.0  # 真邊界：第 4 與第 5 天之間（忽略帶內）

    def bnd_term(**kw):
        total, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, bnd_weight=0.5, **kw)
        base, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, bnd_weight=0.0, **kw)
        return total - base

    only_edge = np.zeros_like(y_bnd)
    only_edge[:, 4] = 1.0
    old = bnd_term()  # 舊行為：pair_mask 把這條正例濾掉 → 0
    new = bnd_term(bnd_mask=only_edge)
    assert abs(old) <= 1e-12, f"舊 pair_mask 路徑應該完全濾掉正例，實際 {old:.3e}"
    assert new > 1e-3, f"bnd_mask 沒把正例算進來：{new:.6f}"

    zeros = bnd_term(bnd_mask=np.zeros_like(y_bnd))
    assert abs(zeros) <= 1e-12, f"bnd_mask 全 0 時邊界項應為 0，實際 {zeros:.3e}"


@check("batch_loss：會把資料集的 bnd_mask 傳進 loss")
def check_batch_loss_passes_bnd_mask():
    from trendseg.train import batch_loss

    params, X, y_dir, _, _ = _small_problem(seed=59)
    batch, length = y_dir.shape
    ds = {
        "X": X,
        "y_dir": y_dir,
        "y_bnd": np.zeros((batch, length - 1)),
        "mask": np.ones((batch, length)),
        "bnd_mask": np.zeros((batch, length - 1)),
    }
    ds["y_bnd"][:, 4] = 1.0
    idx = np.arange(batch)
    loss_off, _ = batch_loss(params, ds, idx, cfg={"model": {"bnd_weight": 0.5}})
    ds["bnd_mask"][:, 4] = 1.0
    loss_on, _ = batch_loss(params, ds, idx, cfg={"model": {"bnd_weight": 0.5}})
    assert abs(loss_on - loss_off) > 1e-4, (
        f"batch_loss 沒接 bnd_mask：全 0 {loss_off:.6f} vs 打開 {loss_on:.6f}"
    )

    # 舊資料集（沒有 bnd_mask 鍵）仍可跑，走 pair_mask 回退
    del ds["bnd_mask"]
    loss_fallback, _ = batch_loss(params, ds, idx, cfg={"model": {"bnd_weight": 0.5}})
    assert np.isfinite(loss_fallback)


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
# 16~ 邊界頭四項可選升級（預設關閉時必須與舊行為完全相同）
# --------------------------------------------------------------------------- #
def _grad_problem(cfg=None, seed=31, off_w_scale=0.1):
    """固定的小問題：float64 參數、有明確金標邊界的 y_bnd。

    ``cfg`` 傳給 ``init_params``（讓 ``bnd_local_feats`` 決定 bnd_w 寬度）；
    ``off_w_scale>0`` 時把輔助頭權重換成非零隨機值，否則它的梯度永遠是 0，
    數值梯度檢查就變成空檢查。
    """
    rng = np.random.default_rng(seed)
    feats, hid, batch, length = 4, 6, 1, 12
    params = {
        key: value.astype(np.float64)
        for key, value in init_params(rng, feats, hidden=hid, cfg=cfg).items()
    }
    if off_w_scale:
        params["off_w"] = rng.standard_normal(params["off_w"].shape) * float(off_w_scale)
    X = rng.standard_normal((batch, length, feats)).astype(np.float64)
    y_dir = rng.integers(0, N_DIR, size=(batch, length)).astype(np.int64)
    y_bnd = np.zeros((batch, length - 1), dtype=np.float64)
    y_bnd[0, [2, 6, 9]] = 1.0
    mask = np.ones((batch, length), dtype=np.float64)
    return params, X, y_dir, y_bnd, mask


def _grad_worst(cfg, *, eps=1e-5, off_w_scale=0.1, seed=31):
    """回傳 ``(worst_rel, worst_key, loss)``；與 check_gradients 同一套取樣點。"""
    params, X, y_dir, y_bnd, mask = _grad_problem(
        cfg=cfg, seed=seed, off_w_scale=off_w_scale
    )
    loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=cfg)
    assert np.isfinite(loss), f"loss 非有限：{loss}"
    assert set(grads) == set(PARAM_KEYS), "grads key 與 params 不一致"
    worst, worst_key = 0.0, ""
    for key in PARAM_KEYS:
        flat = params[key].reshape(-1)
        n = flat.size
        picks = sorted({0, n // 2, n - 1}) if n > 2 else list(range(n))
        for j in picks:
            old = float(flat[j])
            flat[j] = old + eps
            loss_plus, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=cfg)
            flat[j] = old - eps
            loss_minus, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=cfg)
            flat[j] = old
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            analytic = float(grads[key].reshape(-1)[j])
            rel = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))
            if rel > worst:
                worst, worst_key = rel, f"{key}[{j}]"
    return worst, worst_key, loss


@check("bnd_target_sigma=0（含 cfg 缺鍵）與舊行為逐位相同")
def check_sigma_zero_noop():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=41)
    base, base_grads = loss_and_grads(params, X, y_dir, y_bnd, mask)
    for cfg in (
        {"model": {"bnd_target_sigma": 0.0}},
        {"model": {"bnd_target_sigma": 0.0, "bnd_loss": "bce", "bnd_local_feats": False,
                   "offset_aux_weight": 0.0, "offset_max": 10}},
        {"model": {}, "train": {"epochs": 1}},  # 新鍵全部缺席
    ):
        loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=cfg)
        assert abs(loss - base) < 1e-12, f"{cfg}：loss {loss!r} != {base!r}"
        for key in PARAM_KEYS:
            assert np.allclose(grads[key], base_grads[key], atol=1e-14), (
                f"{cfg}：{key} 梯度與舊路徑不同"
            )
    # sigma<=0 的軟標籤函式必須是原樣複本
    y = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    for sigma in (0.0, -0.75):
        out = soften_bnd_targets(y, sigma)
        assert out.shape == y.shape and np.array_equal(out, y), (sigma, out)
        assert out is not y, "應回複本，不是同一個物件"
    # 非法的 bnd_loss 要擋下來，而不是靜默退回 bce
    try:
        loss_and_grads(
            params, X, y_dir, y_bnd, mask, cfg={"model": {"bnd_loss": "focal"}}
        )
    except ValueError as exc:
        assert "bnd_loss" in str(exc), str(exc)
    else:
        raise AssertionError("bnd_loss='focal' 應該丟 ValueError")


@check("bnd_target_sigma>0：峰值 1.0、左右對稱、總和變大、無邊界樣本不動")
def check_sigma_soft_labels():
    y = np.zeros((2, 11), dtype=np.float64)
    y[0, 5] = 1.0
    soft = soften_bnd_targets(y, 0.75)
    assert soft[0, 5] == 1.0, "峰值必須正規化成 1.0"
    assert soft.sum() > y.sum(), f"軟標籤總和應 > 原標籤：{soft.sum()} vs {y.sum()}"
    assert soft[0].sum() > 0.0 and soft[1].sum() == 0.0, "沒有金標的那一列必須保持 0"
    for k in range(1, 11):
        left = soft[0, 5 - k] if 5 - k >= 0 else 0.0
        right = soft[0, 5 + k] if 5 + k < 11 else 0.0
        assert abs(left - right) < 1e-12, f"k={k} 不對稱：{left!r} vs {right!r}"
    wider = soften_bnd_targets(y, 1.0)
    assert wider.sum() > soft.sum(), (wider.sum(), soft.sum())
    assert np.all(wider >= y - 1e-12), "軟標籤不應小於原標籤"
    # 多個邊界：各峰值仍是 1.0（取 max 正規化）
    y2 = np.zeros((1, 9), dtype=np.float64)
    y2[0, 2] = 1.0
    y2[0, 6] = 1.0
    soft2 = soften_bnd_targets(y2, 0.75)
    assert soft2[0, 2] == 1.0 and soft2[0, 6] == 1.0, soft2
    assert np.all(soft2 <= 1.0 + 1e-12), soft2.max()
    print(f"      單峰軟標籤和 {soft.sum():.4f}；σ=1.0 時 {wider.sum():.4f}")


@check("bnd_target_sigma>0 真的改變邊界損失（且方向損失不變）")
def check_sigma_changes_loss():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=43)
    bce_only = {"model": {"bnd_weight": 0.3}}
    soft_only = {"model": {"bnd_weight": 0.3, "bnd_target_sigma": 0.75}}
    base, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=bce_only)
    soft, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=soft_only)
    assert np.isfinite(soft)
    assert base != soft, f"σ=0.75 竟然沒改變 loss（{base!r}）"
    # 方向頭的損失不該被 sigma 影響：bnd_weight=0 時兩者必須相同
    d0, _ = loss_and_grads(
        params, X, y_dir, y_bnd, mask, cfg={"model": {"bnd_weight": 0.0}}
    )
    d1, _ = loss_and_grads(
        params, X, y_dir, y_bnd, mask,
        cfg={"model": {"bnd_weight": 0.0, "bnd_target_sigma": 0.75}},
    )
    assert abs(d0 - d1) < 1e-12, (d0, d1)
    print(f"      bnd 項：bce {base - d0:.6f} → 軟標籤 {soft - d1:.6f}")


@check("tversky 梯度：中心差分相對誤差 < 1e-6")
def check_tversky_gradients():
    worst, worst_key, loss = _grad_worst(
        {"model": {"bnd_loss": "tversky", "tversky_alpha": 0.3, "tversky_beta": 0.7}}
    )
    print(f"      tversky 最大相對誤差 {worst:.3e}（{worst_key}）")
    assert worst < 1e-6, f"最大相對誤差 {worst:.3e}（{worst_key}）超過 1e-6"


@check("tversky：β>α 讓漏切（FN）更痛，loss 落在 [0, bnd_weight]")
def check_tversky_behaviour():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=47, off_w_scale=0.0)
    # bnd_b=-2 → sigmoid≈0.12，金標邊界幾乎全漏 → FN 主導
    params["bnd_b"] = np.asarray([-2.0])
    params["bnd_w"] = np.zeros_like(params["bnd_w"])
    fn_heavy = dict(params)
    hb = {"model": {"bnd_loss": "tversky", "bnd_weight": 1.0}}
    loss_beta = loss_and_grads(
        fn_heavy, X, y_dir, y_bnd, mask,
        cfg={**hb, "model": {**hb["model"], "tversky_alpha": 0.3, "tversky_beta": 0.7}},
    )[0]
    loss_alpha = loss_and_grads(
        fn_heavy, X, y_dir, y_bnd, mask,
        cfg={**hb, "model": {**hb["model"], "tversky_alpha": 0.7, "tversky_beta": 0.3}},
    )[0]
    dir_only = loss_and_grads(
        fn_heavy, X, y_dir, y_bnd, mask, cfg={"model": {"bnd_weight": 0.0}}
    )[0]
    tv_beta = loss_beta - dir_only
    tv_alpha = loss_alpha - dir_only
    assert 0.0 <= tv_beta <= 1.0 + 1e-9, f"tversky loss 超出 [0,1]：{tv_beta!r}"
    assert tv_beta > tv_alpha, (
        f"β=0.7 應該比 β=0.3 更痛（漏切懲罰更重）：{tv_beta!r} vs {tv_alpha!r}"
    )
    print(f"      漏切情境 tversky：β0.7={tv_beta:.4f} > β0.3={tv_alpha:.4f}")


@check("bnd_local_feats：bnd_w 維度 2H+2F、forward/loss 形狀正確")
def check_local_feats_shapes():
    rng = np.random.default_rng(0)
    feats, hid = 4, 6
    plain = init_params(rng, feats, hidden=hid)
    local_cfg = {"model": {"bnd_local_feats": True}}
    local = init_params(rng, feats, hidden=hid, cfg=local_cfg)
    assert plain["bnd_w"].shape == (2 * hid, 1), plain["bnd_w"].shape
    assert local["bnd_w"].shape == (2 * hid + 2 * feats, 1), local["bnd_w"].shape
    assert bnd_in_dim(hid, feats) == 2 * hid
    assert bnd_in_dim(hid, feats, local_cfg) == 2 * hid + 2 * feats
    assert set(local) == set(PARAM_KEYS)

    X = rng.standard_normal((2, 9, feats)).astype(np.float32)
    d_logits, b_logits = forward(local, X)
    assert d_logits.shape == (2, 9, N_DIR), d_logits.shape
    assert b_logits.shape == (2, 8), b_logits.shape
    # T=1 也不能炸
    assert forward(local, X[:, :1])[1].shape == (2, 0)
    # loss / grads 形狀
    y_dir = rng.integers(0, N_DIR, size=(2, 9)).astype(np.int64)
    y_bnd = np.zeros((2, 8), dtype=np.float32)
    y_bnd[:, 4] = 1.0
    loss, grads = loss_and_grads(
        local, X, y_dir, y_bnd, np.ones((2, 9), dtype=np.float32), cfg=local_cfg
    )
    assert np.isfinite(loss)
    for key in PARAM_KEYS:
        assert grads[key].shape == local[key].shape, key
    print(f"      bnd_w：預設 {plain['bnd_w'].shape} → local {local['bnd_w'].shape}")


@check("bnd_local_feats 梯度：中心差分相對誤差 < 1e-6")
def check_local_feats_gradients():
    cfg = {"model": {"bnd_local_feats": True}}
    worst, worst_key, loss = _grad_worst(cfg)
    print(f"      local feats 最大相對誤差 {worst:.3e}（{worst_key}）")
    assert worst < 1e-6, f"最大相對誤差 {worst:.3e}（{worst_key}）超過 1e-6"


@check("offset_targets：有號距離（前正後負）與越界遮罩正確")
def check_offset_targets_semantics():
    y = np.zeros((1, 9), dtype=np.float64)
    y[0, 4] = 1.0
    target, valid = offset_targets(y, 4)
    assert np.array_equal(target[0], [4, 3, 2, 1, 0, -1, -2, -3, -4]), target
    assert valid.all(), valid
    target2, valid2 = offset_targets(y, 2)
    assert np.array_equal(valid2[0], [False, False, True, True, True, True, True,
                                     False, False]), valid2
    assert np.all(target2[0][~valid2[0]] == 0.0), "無效 edge 的 target 必須是 0"
    # 沒有金標的樣本：全部無效
    none_t, none_v = offset_targets(np.zeros((1, 5)), 3)
    assert not none_v.any() and np.all(none_t == 0.0)
    # 兩個邊界：左右各取最近的
    y2 = np.zeros((1, 6), dtype=np.float64)
    y2[0, 1] = 1.0
    y2[0, 4] = 1.0
    t2, v2 = offset_targets(y2, 5)
    assert np.array_equal(t2[0], [1, 0, -1, 1, 0, -1]), t2
    assert v2.all()
    print(f"      單邊界 target={target[0].tolist()}")


@check("offset_aux 梯度：中心差分相對誤差 < 1e-6")
def check_offset_aux_gradients():
    worst, worst_key, loss = _grad_worst({"model": {"offset_aux_weight": 0.5}})
    print(f"      offset aux 最大相對誤差 {worst:.3e}（{worst_key}）")
    assert worst < 1e-6, f"最大相對誤差 {worst:.3e}（{worst_key}）超過 1e-6"


@check("offset_aux_weight=0：loss 不變、off_* 梯度為 0；>0 時 loss 變大")
def check_offset_aux_off_is_noop():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=53)
    base, base_grads = loss_and_grads(params, X, y_dir, y_bnd, mask)
    zero, zero_grads = loss_and_grads(
        params, X, y_dir, y_bnd, mask, cfg={"model": {"offset_aux_weight": 0.0}}
    )
    assert abs(base - zero) < 1e-12, (base, zero)
    assert np.all(zero_grads["off_w"] == 0.0), "offset 關閉時 off_w 梯度必須是 0"
    assert np.all(zero_grads["off_b"] == 0.0), "offset 關閉時 off_b 梯度必須是 0"
    on, on_grads = loss_and_grads(
        params, X, y_dir, y_bnd, mask, cfg={"model": {"offset_aux_weight": 0.5}}
    )
    assert on > base, f"開啟輔助頭後 loss 應變大：{base!r} → {on!r}"
    assert np.any(on_grads["off_w"] != 0.0), "開啟輔助頭後 off_w 必須有梯度"
    # offset_max 太小 → 全部 edge 被遮罩 → 輔助項為 0
    tiny, tiny_grads = loss_and_grads(
        params, X, y_dir, y_bnd, mask,
        cfg={"model": {"offset_aux_weight": 0.5, "offset_max": 0}},
    )
    assert abs(tiny - base) < 1e-12, (tiny, base)
    assert np.all(tiny_grads["off_w"] == 0.0), "offset_max=0 時 off_w 梯度必須是 0"
    print(f"      loss：關閉 {base:.6f} → 開啟 {on:.6f}")


@check("舊 npz 相容：沒有 off_w/off_b、沒有 meta_*，load_params 補 0 且能 forward")
def check_legacy_npz_compat():
    rng = np.random.default_rng(61)
    feats, hid = 5, 7
    params = init_params(rng, feats, hidden=hid)
    legacy = {key: value for key, value in params.items() if not key.startswith("off_")}
    assert "off_w" not in legacy and "off_b" not in legacy
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "legacy.npz"
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in legacy.items()})
        loaded = load_params(path)
    assert set(loaded) == set(PARAM_KEYS), sorted(set(loaded) ^ set(PARAM_KEYS))
    assert loaded["off_w"].shape == (2 * hid, 1), loaded["off_w"].shape
    assert loaded["off_b"].shape == (1,)
    assert np.all(loaded["off_w"] == 0.0), "舊檔補的輔助頭應全為 0"
    assert loaded["off_w"].dtype == np.float32
    for key in PARAM_KEYS:
        assert loaded[key].dtype == np.float32, key
    X = rng.standard_normal((2, 16, feats)).astype(np.float32)
    d_logits, b_logits = forward(loaded, X)
    assert d_logits.shape == (2, 16, N_DIR) and b_logits.shape == (2, 15)
    for key in ("bnd_w", "c1_w", "res_w"):
        assert np.array_equal(loaded[key], legacy[key]), f"{key} 舊值被改了"
    # 新檔存回來：帶 meta_*，但載入時被忽略
    with tempfile.TemporaryDirectory() as tmp:
        path = save_params(loaded, Path(tmp) / "roundtrip")
        with np.load(path) as data:
            names = set(data.files)
        assert "meta_bnd_in_dim" in names and "meta_bnd_local_feats" in names, names
        again = load_params(path)
    assert set(again) == set(PARAM_KEYS), sorted(set(again) ^ set(PARAM_KEYS))
    assert np.array_equal(again["bnd_w"], loaded["bnd_w"])
    print(f"      舊檔載入：{len(loaded)} 個 key、off_w{loaded['off_w'].shape} 補 0")


@check("train_loop 把新 cfg 傳到 init_params 與 loss（local feats + 軟標籤 + 輔助頭）")
def check_train_loop_new_cfg_plumbing():
    ds = _make_ds(n=6, t=20, f=8, seed=71)
    tcfg = _cfg_train_cfg()  # hidden=8
    cfg = {
        "model": {
            "bnd_local_feats": True,
            "bnd_target_sigma": 0.75,
            "offset_aux_weight": 0.1,
            "bnd_weight": 0.1,
        }
    }
    result = train_loop(ds, tcfg, allow_training=True, log=_quiet, max_steps=2, cfg=cfg)
    assert result["n_steps"] == 2, result["n_steps"]
    params = result["params"]
    assert set(params) == set(PARAM_KEYS)
    assert params["bnd_w"].shape == (2 * 8 + 2 * 8, 1), params["bnd_w"].shape
    assert params["off_w"].shape == (2 * 8, 1), params["off_w"].shape
    for key, arr in params.items():
        assert np.all(np.isfinite(arr)), f"{key} 出現 NaN/Inf"
        assert arr.dtype == np.float32, f"{key} dtype={arr.dtype}"
    # 同一組資料、關掉全部新選項 → bnd_w 回到 2H（預設行為沒被改）
    plain = train_loop(
        ds, tcfg, allow_training=True, log=_quiet, max_steps=2, cfg={"model": {}}
    )
    assert plain["params"]["bnd_w"].shape == (2 * 8, 1), plain["params"]["bnd_w"].shape
    print(
        f"      local bnd_w={params['bnd_w'].shape}，預設 bnd_w="
        f"{plain['params']['bnd_w'].shape}"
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
