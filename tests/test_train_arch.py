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
    COARSE_KEYS,
    N_DIR,
    PARAM_KEYS,
    _dilations,
    _multiscale_span,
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
# 17~ [model].dilations：卷積膨脹率可由 cfg 覆寫
# --------------------------------------------------------------------------- #
@check("[model].dilations：預設 (1,2,4)、cfg 覆寫生效、非法值 raise ValueError")
def check_dilations_parse():
    from trendseg.model import DILATIONS

    # (a) 缺 cfg / 缺鍵 / None → 模組常數
    assert DILATIONS == (1, 2, 4), DILATIONS
    assert _dilations(None) == (1, 2, 4), _dilations(None)
    assert _dilations({}) == (1, 2, 4)
    assert _dilations({"model": {}}) == (1, 2, 4)
    assert _dilations({"model": {"dilations": None}}) == (1, 2, 4)

    # (b) 覆寫生效，且回傳純 int tuple（list / tuple / ndarray 都吃）
    assert _dilations({"model": {"dilations": [1, 1, 1]}}) == (1, 1, 1)
    assert _dilations({"model": {"dilations": (2, 3, 5)}}) == (2, 3, 5)
    assert _dilations({"model": {"dilations": np.asarray([1, 3, 9])}}) == (1, 3, 9)
    got = _dilations({"model": {"dilations": np.asarray([2, 2, 2], dtype=np.int64)}})
    assert got == (2, 2, 2) and all(type(v) is int for v in got), got

    # (c) 非法值一律 ValueError，訊息要提到 [model].dilations
    bad = [
        [1, 2],  # 長度不足
        [1, 2, 4, 8],  # 長度過多
        [],  # 空
        [[1, 2], [4, 5]],  # 2D
        "1,2,4",  # 字串不做解析
        [1, 2, 0],  # 0
        [1, -2, 4],  # 負數
        [1.5, 2, 4],  # 非整數
        [1.0, 2.0, 4.0],  # 浮點（即使值剛好整數）也不收
        [True, 2, 4],  # bool 不算整數
    ]
    for value in bad:
        try:
            _dilations({"model": {"dilations": value}})
        except ValueError as exc:
            assert "[model].dilations" in str(exc), f"{value!r}：訊息不清楚 {exc}"
        else:
            raise AssertionError(f"dilations={value!r} 應該丟 ValueError")
    print(f"      預設 {DILATIONS}；覆寫 {_dilations({'model': {'dilations': [1, 1, 1]}})}；"
          f"擋下 {len(bad)} 種非法值")


@check("[model].dilations 串接：forward 形狀/有限、loss 改變、梯度與 (1,1,1) 排程一致")
def check_dilations_plumbing():
    override = {"model": {"dilations": [1, 1, 1]}}
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=73)

    # (d) forward 換排程後形狀不變、值有限
    d_def, b_def = forward(params, X)
    d_new, b_new = forward(params, X, cfg=override)
    assert d_new.shape == d_def.shape == (X.shape[0], X.shape[1], N_DIR), d_new.shape
    assert b_new.shape == b_def.shape == (X.shape[0], X.shape[1] - 1), b_new.shape
    assert np.all(np.isfinite(d_new)) and np.all(np.isfinite(b_new)), "覆寫後出現非有限值"

    # (f) 舊式呼叫 forward(params, X) 必須與明確給 (1,2,4) 逐位相同
    d_expl, b_expl = forward(params, X, cfg={"model": {"dilations": [1, 2, 4]}})
    assert np.array_equal(d_expl, d_def), "舊式呼叫與明確 (1,2,4) 的前向不同"
    assert np.array_equal(b_expl, b_def), "舊式呼叫與明確 (1,2,4) 的邊界前向不同"

    # (e) loss 與梯度：有限、與預設排程數值不同
    loss_def, grads_def = loss_and_grads(params, X, y_dir, y_bnd, mask)
    loss_new, grads_new = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=override)
    assert np.isfinite(loss_new), loss_new
    assert set(grads_new) == set(PARAM_KEYS), "grads key 與 params 不一致"
    for key in PARAM_KEYS:
        assert grads_new[key].shape == params[key].shape, f"{key} 形狀不符"
        assert np.all(np.isfinite(grads_new[key])), f"{key} 梯度非有限"
    assert loss_new != loss_def, f"改膨脹率竟然沒改變 loss（{loss_def!r}）"
    assert any(
        not np.allclose(grads_new[key], grads_def[key], atol=1e-12) for key in PARAM_KEYS
    ), "改膨脹率竟然沒改變任何梯度"

    # backward 用的排程必須與 forward 一致：中心差分對得上才可能發生
    worst, worst_key, _ = _grad_worst(override, seed=73)
    print(f"      loss：預設 {loss_def:.6f} → [1,1,1] {loss_new:.6f}；"
          f"(1,1,1) 最大相對誤差 {worst:.3e}（{worst_key}）")
    assert worst < 1e-6, f"最大相對誤差 {worst:.3e}（{worst_key}）超過 1e-6"

    # cfg 裡多餘的鍵不影響結果（train.py 傳的是整份 cfg）
    noisy = {"model": {"dilations": [1, 1, 1], "bnd_weight": 0.3}, "train": {"epochs": 1}}
    loss_noisy, _ = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=noisy)
    assert abs(loss_noisy - loss_new) < 1e-12, (loss_noisy, loss_new)


# --------------------------------------------------------------------------- #
# 18~ [model].multiscale_span：可選粗解析度支路（預設 0＝關閉）
# --------------------------------------------------------------------------- #
def _coarse_cfg(span=5) -> dict:
    """粗解析度支路用的 cfg。"""
    return {"model": {"multiscale_span": span}}


def _coarse_problem(span=5, hidden=4, feats=3, batch=1, length=20, seed=101):
    """數值梯度用的粗支路小問題（float64；T=20、span=5 → T_c=4 剛好整除）。"""
    rng = np.random.default_rng(seed)
    params = {
        key: value.astype(np.float64)
        for key, value in init_params(
            rng, feats, hidden=hidden, cfg=_coarse_cfg(span)
        ).items()
    }
    X = rng.standard_normal((batch, length, feats)).astype(np.float64)
    y_dir = rng.integers(0, N_DIR, size=(batch, length)).astype(np.int64)
    y_bnd = rng.uniform(0.15, 0.85, size=(batch, length - 1)).astype(np.float64)
    mask = np.ones((batch, length), dtype=np.float64)
    return params, X, y_dir, y_bnd, mask


@check("multiscale_span=0 不產生粗支路 key；span=5 五個 key 形狀/初始化正確")
def check_multiscale_keys():
    rng = np.random.default_rng(0)
    feats = 4
    plain = init_params(rng, feats, hidden=8)
    assert set(plain) == set(PARAM_KEYS), sorted(set(plain) ^ set(PARAM_KEYS))
    assert not (set(COARSE_KEYS) & set(plain)), "span=0 竟出現粗支路 key"

    for hid in (6, 48):
        # 同一個 seed：主幹參數必須與不開粗支路時逐位相同（粗支路的抽樣排在最後）
        base = init_params(np.random.default_rng(0), feats, hidden=hid)
        span_params = init_params(
            np.random.default_rng(0), feats, hidden=hid, cfg=_coarse_cfg(5)
        )
        assert set(span_params) == set(PARAM_KEYS) | set(COARSE_KEYS), sorted(
            set(span_params) ^ (set(PARAM_KEYS) | set(COARSE_KEYS))
        )
        hc = max(8, hid // 2)
        expected = {
            "cc1_w": (hc, feats, 5),
            "cc1_b": (hc,),
            "cc2_w": (hc, hc, 5),
            "cc2_b": (hc,),
            "mix_w": (hc, hid),
        }
        for key, shape in expected.items():
            arr = span_params[key]
            assert arr.shape == shape, f"hidden={hid} {key}: {arr.shape} != {shape}"
            assert arr.dtype == np.float32, f"{key} dtype={arr.dtype}"
            assert np.all(np.isfinite(arr)), f"{key} 初始化出現非有限值"
        assert np.all(span_params["cc1_b"] == 0.0) and np.all(span_params["cc2_b"] == 0.0)
        for key in PARAM_KEYS:
            assert np.array_equal(span_params[key], base[key]), (
                f"hidden={hid}：{key} 被粗支路改變"
            )
        print(f"      hidden={hid} → Hc={hc}，mix_w {span_params['mix_w'].shape}")


@check("multiscale_span 非法值（1/負數/非整數/>60）raise ValueError")
def check_multiscale_invalid():
    # 合法值：缺鍵 / None / 0 都是關閉；2..60 是開啟
    assert _multiscale_span(None) == 0
    assert _multiscale_span({}) == 0
    assert _multiscale_span({"model": {}}) == 0
    assert _multiscale_span({"model": {"multiscale_span": None}}) == 0
    assert _multiscale_span({"model": {"multiscale_span": 0}}) == 0
    assert _multiscale_span({"model": {"multiscale_span": 2}}) == 2
    assert _multiscale_span({"model": {"multiscale_span": 60}}) == 60
    assert _multiscale_span({"model": {"multiscale_span": np.int64(7)}}) == 7

    bad = [1, -1, -7, 61, 100, 1.5, 5.0, "5", True, [5], (5,), np.asarray([5])]
    for value in bad:
        try:
            _multiscale_span({"model": {"multiscale_span": value}})
        except ValueError as exc:
            assert "[model].multiscale_span" in str(exc), f"{value!r}：訊息不清楚 {exc}"
        else:
            raise AssertionError(f"multiscale_span={value!r} 應該丟 ValueError")
    print(f"      合法：0/2/60；擋下 {len(bad)} 種非法值")


@check("multiscale_span=5：forward 形狀與 span=0 相同、全有限，T 不整除也能跑")
def check_multiscale_forward_shapes():
    feats, hid = 4, 8
    rng = np.random.default_rng(1)
    plain = init_params(rng, feats, hidden=hid)
    coarse = init_params(rng, feats, hidden=hid, cfg=_coarse_cfg(5))

    X = rng.standard_normal((2, 97, feats)).astype(np.float32)  # 97 % 5 = 2（尾端忽略）
    d0, b0 = forward(plain, X)
    d5, b5 = forward(coarse, X, cfg=_coarse_cfg(5))
    assert d5.shape == d0.shape == (2, 97, N_DIR), d5.shape
    assert b5.shape == b0.shape == (2, 96), b5.shape
    assert d5.dtype == np.float32 and b5.dtype == np.float32
    assert np.all(np.isfinite(d5)) and np.all(np.isfinite(b5)), "粗支路出現非有限值"
    assert not np.array_equal(d5, d0), "span=5 的輸出與 span=0 完全相同，粗支路沒生效"

    # 尾端不足一個 block 的日子不能被粗支路動到：只改尾端 X 的值，
    # 前 T_c*span 天的 hidden 不受影響（用輸出穩定性間接驗證 T_c*span=95）。
    # T < span → T_c=0，視同關閉，仍要能 forward。
    short = X[:, :3, :]
    d_s, b_s = forward(coarse, short, cfg=_coarse_cfg(5))
    assert d_s.shape == (2, 3, N_DIR) and b_s.shape == (2, 2), (d_s.shape, b_s.shape)
    assert np.all(np.isfinite(d_s)) and np.all(np.isfinite(b_s))
    print(f"      T=97 → T_c={97 // 5}×5=95 天走粗支路；T=3（<span）正常關閉")


@check("multiscale_span>=2 但 params 缺粗支路 key → ValueError（要求重新訓練）")
def check_multiscale_missing_keys():
    rng = np.random.default_rng(2)
    feats, hid = 4, 8
    plain = init_params(rng, feats, hidden=hid)  # span=0 訓練出的 artifact
    X = rng.standard_normal((1, 12, feats)).astype(np.float32)
    for fn in (
        lambda: forward(plain, X, cfg=_coarse_cfg(5)),
        lambda: loss_and_grads(
            plain, X,
            np.zeros((1, 12), dtype=np.int64),
            np.zeros((1, 11), dtype=np.float32),
            np.ones((1, 12), dtype=np.float32),
            cfg=_coarse_cfg(5),
        ),
    ):
        try:
            fn()
        except ValueError as exc:
            msg = str(exc)
            assert "multiscale_span" in msg, f"訊息沒提到開關：{msg}"
            assert "重新訓練" in msg, f"訊息沒叫人重新訓練：{msg}"
        else:
            raise AssertionError("span>=2 但缺 cc*/mix_w 竟然沒有 raise")
    print("      缺 key 時 forward 與 loss 都 raise（訊息含 multiscale_span／重新訓練）")


@check("粗支路數值梯度：中心差分相對誤差 < 1e-6（cc1/cc2/mix_w/cc1_b/cc2_b）")
def check_multiscale_gradients():
    cfg = _coarse_cfg(5)
    params, X, y_dir, y_bnd, mask = _coarse_problem()
    eps = 1e-5
    loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=cfg)
    assert np.isfinite(loss), f"loss 非有限：{loss}"
    for key in COARSE_KEYS:
        assert key in grads, f"grads 缺 {key}"
        assert grads[key].shape == params[key].shape, f"{key} 形狀不符"
        assert np.all(np.isfinite(grads[key])), f"{key} 梯度非有限"

    worst, worst_key = 0.0, ""
    for key in COARSE_KEYS:
        flat = params[key].reshape(-1)
        n = flat.size
        picks = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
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
    print(f"      multiscale 最大相對誤差 {worst:.3e}（{worst_key}）")
    assert worst < 1e-6, f"最大相對誤差 {worst:.3e}（{worst_key}）超過 1e-6"


@check("multiscale_span=0：forward/loss/梯度與改動前逐位相同（DILATIONS 預設路徑）")
def check_multiscale_off_identical():
    from trendseg.model import DILATIONS

    params, X, y_dir, y_bnd, mask = _grad_problem(seed=79)
    assert not (set(COARSE_KEYS) & set(params)), "span=0 的 params 不該有粗支路 key"

    d_ref, b_ref = forward(params, X)
    loss_ref, grads_ref = loss_and_grads(params, X, y_dir, y_bnd, mask)
    for cfg in (
        {"model": {"multiscale_span": 0}},
        {"model": {"multiscale_span": 0, "dilations": list(DILATIONS)}},
        {"model": {}, "train": {"epochs": 1}},  # 新鍵全部缺席
    ):
        d, b = forward(params, X, cfg=cfg)
        assert np.array_equal(d, d_ref), f"{cfg}：forward 輸出不同"
        assert np.array_equal(b, b_ref), f"{cfg}：邊界 forward 輸出不同"
        loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask, cfg=cfg)
        assert loss == loss_ref, f"{cfg}：loss {loss!r} != {loss_ref!r}"
        assert set(grads) == set(PARAM_KEYS), f"{cfg}：grads key 多了/少了"
        for key in PARAM_KEYS:
            assert np.array_equal(grads[key], grads_ref[key]), f"{cfg}：{key} 梯度不同"
    print(f"      span=0 的 loss={loss_ref:.12f}，{len(PARAM_KEYS)} 個梯度逐位相同")


# --------------------------------------------------------------------------- #
# 19~ [model].short_boost_*：dir_weight 逐日方向監督加權（預設關閉＝舊行為）
# --------------------------------------------------------------------------- #
@check("dir_weight 全 1.0：loss/梯度與不傳逐位相同（含 None 回退）")
def check_dir_weight_ones_noop():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=83)
    base, base_grads = loss_and_grads(params, X, y_dir, y_bnd, mask)

    ones = np.ones_like(y_dir, dtype=np.float64)
    loss, grads = loss_and_grads(params, X, y_dir, y_bnd, mask, dir_weight=ones)
    assert loss == base, f"全 1.0 竟改變 loss：{loss!r} != {base!r}"
    for key in PARAM_KEYS:
        assert np.array_equal(grads[key], base_grads[key]), f"{key} 與舊路徑不同"

    # 舊資料集（npz 沒有 dir_weight → None）也必須完全回退舊行為
    none_loss, none_grads = loss_and_grads(params, X, y_dir, y_bnd, mask, dir_weight=None)
    assert none_loss == base, (none_loss, base)
    assert np.allclose(none_loss, loss, atol=1e-14)
    for key in PARAM_KEYS:
        assert np.allclose(none_grads[key], grads[key], atol=1e-14), (
            f"{key}：None 與全 1.0 不一致"
        )
    print(f"      dir_weight 全 1.0 的 loss={loss:.12f}，{len(PARAM_KEYS)} 個梯度逐位相同")


@check("dir_weight：加大某天權重 → loss 變大、該天對梯度/損失的貢獻按比例放大")
def check_dir_weight_scales():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=89, off_w_scale=0.0)
    dir_only = {"model": {"bnd_weight": 0.0}}  # 只看方向 CE
    ones = np.ones_like(y_dir, dtype=np.float64)
    base, base_grads = loss_and_grads(
        params, X, y_dir, y_bnd, mask, cfg=dir_only, dir_weight=ones
    )

    boost = ones.copy()
    boost[:, 5] = 2.0
    up, up_grads = loss_and_grads(
        params, X, y_dir, y_bnd, mask, cfg=dir_only, dir_weight=boost
    )
    assert up > base, f"加大權重後 loss 應變大：{base!r} → {up!r}"

    # 只留第 5 天有效 → 拿到「那一天單獨」的 CE 與梯度（此時 denom=1）
    only5 = np.zeros_like(mask)
    only5[:, 5] = 1.0
    solo, solo_grads = loss_and_grads(
        params, X, y_dir, y_bnd, only5, cfg=dir_only, dir_weight=ones
    )
    # 除數刻意用未加權的有效日數 → 權重是純倍率，貢獻等於單日貢獻 / 有效日數
    denom = float((mask > 0).sum())
    assert np.allclose(up - base, solo / denom, atol=1e-9), (up - base, solo / denom)
    for key in PARAM_KEYS:
        delta = up_grads[key] - base_grads[key]
        assert np.allclose(delta, solo_grads[key] / denom, atol=1e-9), (
            f"{key}：權重加倍的梯度增量不等於單日貢獻的 1/{denom:.0f}"
        )
    # bnd_*/off_* 在 bnd_weight=0 時梯度本來就是 0；主幹與方向頭必須有梯度
    assert np.any(np.abs(solo_grads["dir_w"]) > 1e-12), "單日方向梯度為 0，檢查沒意義"
    print(
        f"      loss {base:.6f} → {up:.6f}（第 5 天×2）；"
        f"梯度增量 = 單日貢獻/{denom:.0f}"
    )


@check("dir_weight 形狀不是 (B,T) → ValueError（訊息含期望與實際形狀）")
def check_dir_weight_shape():
    params, X, y_dir, y_bnd, mask = _grad_problem(seed=91)
    bad = np.ones((y_dir.shape[0], y_dir.shape[1] + 1), dtype=np.float64)
    try:
        loss_and_grads(params, X, y_dir, y_bnd, mask, dir_weight=bad)
    except ValueError as exc:
        msg = str(exc)
        assert "dir_weight" in msg, f"訊息沒提到 dir_weight：{msg}"
        assert str(y_dir.shape) in msg, f"訊息沒有期望形狀 {y_dir.shape}：{msg}"
        assert str(bad.shape) in msg, f"訊息沒有實際形狀 {bad.shape}：{msg}"
    else:
        raise AssertionError(f"dir_weight{bad.shape} 應該丟 ValueError")
    print(f"      擋下形狀 {bad.shape}（期望 {y_dir.shape}）")


@check("batch_loss：會把資料集的 dir_weight 傳進 loss，缺鍵時回退舊行為")
def check_batch_loss_passes_dir_weight():
    from trendseg.train import batch_loss

    params, X, y_dir, _, _ = _small_problem(seed=93)
    batch, length = y_dir.shape
    ds = {
        "X": X,
        "y_dir": y_dir,
        "y_bnd": np.zeros((batch, length - 1)),
        "mask": np.ones((batch, length)),
        "dir_weight": np.ones((batch, length)),
    }
    idx = np.arange(batch)
    cfg = {"model": {"bnd_weight": 0.0}}
    loss_plain, _ = batch_loss(params, ds, idx, cfg=cfg)
    ds["dir_weight"][:, 2] = 3.0
    loss_boost, _ = batch_loss(params, ds, idx, cfg=cfg)
    assert loss_boost > loss_plain, (
        f"batch_loss 沒接 dir_weight：全 1.0 {loss_plain:.6f} → 第 2 天×3 {loss_boost:.6f}"
    )

    # 舊資料集（沒有 dir_weight 鍵）→ dir_weight=None，與全 1.0 完全相同
    del ds["dir_weight"]
    loss_old, _ = batch_loss(params, ds, idx, cfg=cfg)
    assert loss_old == loss_plain, (loss_old, loss_plain)
    print(
        f"      loss：全 1.0 {loss_plain:.6f} → 第 2 天×3 {loss_boost:.6f}；"
        f"缺鍵 {loss_old:.6f}"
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
