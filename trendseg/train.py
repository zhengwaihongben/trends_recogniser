"""訓練骨架：手寫 Adam、迷你 batch 迴圈、留一基金交叉驗證。

**這個檔案預設不訓練。**
本階段只建立「能跑、梯度正確、可被測試」的訓練架構，還沒有任何真實資料進來。
為了讓「不小心就開跑」變得不可能，``main()`` 的第一件事就是檢查環境變數
``TRENDSEG_ALLOW_TRAIN``：沒有設成 ``"1"`` 一律印警告並 ``return 2``。
``train_loop()`` 另外有 ``allow_training=False`` 的硬性檢查，直接呼叫也會 raise。

設計約束
--------
* 訓練迴圈只吃呼叫端傳進來的 ``ds`` dict，**不**在裡面讀 data/ 任何檔案。
* ``trendseg.train_data``、``trendseg.eval`` 都放函式內 lazy import：這兩支由
  其他 lane 完成，import 期不能互相卡住。
* 模型是純 numpy（見 :mod:`trendseg.model`），沒有 torch。

``ds`` 的欄位（由 trendseg.train_data.load_dataset 產生）
--------------------------------------------------------
``X (N,W,F)``、``y_dir (N,W)``、``y_bnd (N,W-1)``、``mask (N,W)``、
``fund (N,)``、``meta`` dict。
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import (
    PARAM_KEYS,
    init_params,
    loss_and_grads,
    param_norm,
    save_params,
)

__all__ = [
    "TrainConfig",
    "Adam",
    "batches",
    "batch_loss",
    "train_loop",
    "run_cv",
    "evaluate_predictions",
    "main",
    "TRAIN_ENV_VAR",
]

#: 硬性守門：只有這個環境變數等於 "1" 才允許真的訓練。
TRAIN_ENV_VAR = "TRENDSEG_ALLOW_TRAIN"


def _cfg_get(cfg, *keys, default=None):
    """lazy 版本的 cfg_get（避免 import 期依賴 dataio）。"""
    from .dataio import cfg_get

    return cfg_get(cfg, *keys, default=default)


# --------------------------------------------------------------------------- #
# 設定
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    """訓練超參數；預設值與 config.toml 的 ``[train]`` / ``[model]`` 一致。"""

    epochs: int = 40
    lr: float = 0.001
    batch_size: int = 16
    weight_decay: float = 0.0001
    patience: int = 8
    seed: int = 0
    hidden: int = 48

    @classmethod
    def from_cfg(cls, cfg=None) -> "TrainConfig":
        """從 config.toml 內容建構；``cfg=None`` 時自己呼叫 ``load_config()``。"""
        if cfg is None:
            from .dataio import load_config

            cfg = load_config()
        tcfg = cls(
            epochs=int(_cfg_get(cfg, "train", "epochs", default=40)),
            lr=float(_cfg_get(cfg, "train", "lr", default=0.001)),
            batch_size=int(_cfg_get(cfg, "train", "batch_size", default=16)),
            weight_decay=float(_cfg_get(cfg, "train", "weight_decay", default=0.0001)),
            patience=int(_cfg_get(cfg, "train", "patience", default=8)),
            seed=int(_cfg_get(cfg, "train", "seed", default=0)),
            hidden=int(_cfg_get(cfg, "model", "hidden", default=48)),
        )
        if tcfg.epochs < 1:
            raise ValueError(f"[train].epochs 必須 >= 1，收到 {tcfg.epochs}")
        if tcfg.batch_size < 1:
            raise ValueError(f"[train].batch_size 必須 >= 1，收到 {tcfg.batch_size}")
        if tcfg.hidden < 1:
            raise ValueError(f"[model].hidden 必須 >= 1，收到 {tcfg.hidden}")
        if tcfg.patience < 1:
            raise ValueError(f"[train].patience 必須 >= 1，收到 {tcfg.patience}")
        return tcfg


# --------------------------------------------------------------------------- #
# 最佳化器
# --------------------------------------------------------------------------- #
class Adam:
    """手寫 Adam（含 decoupled 風格的 L2：直接把 wd*w 加進梯度）。

    state 用 dict 存，key 與 params 一一對應；``step()`` 原地更新 params。
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self.m = {key: np.zeros_like(arr) for key, arr in params.items()}
        self.v = {key: np.zeros_like(arr) for key, arr in params.items()}

    def step(self, params, grads) -> None:
        """用 ``grads`` 更新 ``params``（in-place）。"""
        self.t += 1
        bias1 = 1.0 - self.beta1**self.t
        bias2 = 1.0 - self.beta2**self.t
        for key, param in params.items():
            grad = np.asarray(grads[key], dtype=param.dtype)
            if self.weight_decay:
                grad = grad + self.weight_decay * param
            m = self.m[key]
            v = self.v[key]
            m *= self.beta1
            m += (1.0 - self.beta1) * grad
            v *= self.beta2
            v += (1.0 - self.beta2) * (grad * grad)
            m_hat = m / bias1
            v_hat = v / bias2
            param -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(param.dtype)


# --------------------------------------------------------------------------- #
# 批次
# --------------------------------------------------------------------------- #
def batches(n, batch_size, rng) -> list[np.ndarray]:
    """把 n 個樣本打散後切成 index 陣列；最後一批不丟（可能比較小）。"""
    if n <= 0:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size 必須 >= 1，收到 {batch_size}")
    perm = rng.permutation(int(n))
    return [perm[i : i + batch_size] for i in range(0, int(n), int(batch_size))]


def _ds_len(ds) -> int:
    """回傳資料集樣本數 N。"""
    X = np.asarray(ds["X"])
    if X.ndim != 3:
        raise ValueError(f"ds['X'] 必須是 (N,W,F)，收到 shape={X.shape}")
    return int(X.shape[0])


def _subset(ds, idx) -> dict:
    """依 index 取子集；非陣列（例如 meta）原樣傳下去。"""
    idx = np.asarray(idx, dtype=np.int64)
    n = _ds_len(ds)
    out: dict = {}
    for key, value in ds.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
            out[key] = value[idx]
        else:
            out[key] = value
    return out


def batch_loss(params, ds, idx, cfg=None) -> tuple[float, dict]:
    """單一 batch 的損失與梯度（只做切片，不讀檔）。"""
    idx = np.asarray(idx, dtype=np.int64)
    X = np.asarray(ds["X"])[idx]
    y_dir = np.asarray(ds["y_dir"])[idx]
    y_bnd = np.asarray(ds["y_bnd"])[idx]
    mask = np.asarray(ds["mask"])[idx]
    bnd_mask = np.asarray(ds["bnd_mask"])[idx] if "bnd_mask" in ds else None
    # 舊 npz 沒有 dir_weight → None（= 舊行為，全 1.0）
    dir_weight = np.asarray(ds["dir_weight"])[idx] if "dir_weight" in ds else None
    return loss_and_grads(
        params,
        X,
        y_dir,
        y_bnd,
        mask,
        cfg=cfg,
        bnd_mask=bnd_mask,
        dir_weight=dir_weight,
    )


# --------------------------------------------------------------------------- #
# 訓練迴圈
# --------------------------------------------------------------------------- #
def _eval_loss(params, ds, cfg=None, batch_size=64) -> float:
    """在 ``ds`` 上算平均 loss（不更新參數、不採用梯度）。

    早停／best epoch 應該看 dev（驗證）loss，不是訓練 loss（review #9）。
    這裡用 ``loss_and_grads`` 的前向結果、把梯度丟掉：模型只提供「loss＋grad」
    一個入口，重寫一份純前向 loss 會多一份可能與訓練不一致的數學。
    """
    n = _ds_len(ds)
    if n == 0:
        return float("nan")
    total = 0.0
    n_batches = 0
    for start in range(0, n, max(1, int(batch_size))):
        idx = np.arange(start, min(start + int(batch_size), n), dtype=np.int64)
        loss, _grads = batch_loss(params, ds, idx, cfg=cfg)
        total += float(loss)
        n_batches += 1
    return total / max(1, n_batches)


def train_loop(
    ds,
    tcfg,
    *,
    allow_training=False,
    log=print,
    max_steps=None,
    cfg=None,
    val_ds=None,
) -> dict:
    """跑訓練（或拒絕跑）。

    Args:
        ds: 已載入的資料集 dict（本函式不碰檔案系統）。
        tcfg: :class:`TrainConfig`。
        allow_training: 必須明確給 True 才會訓練；否則 raise，這是第二道守門。
        log: 記錄函式（預設 print；測試傳 no-op）。
        max_steps: 最多幾個 optimizer step（None=不做限制）。
        cfg: 設定 dict；往下傳給 loss，讓 ``[model].bnd_weight``／
            ``[model].class_weight`` 真的生效（``None`` → 用模型內建預設）；
            同時傳給 ``init_params``，讓 ``[model].bnd_local_feats`` 決定
            ``bnd_w`` 的寬度。其餘 ``[model].bnd_target_sigma``、
            ``[model].bnd_loss``（tversky 與 α/β）、``[model].offset_aux_weight``
            也都由 loss 讀取。
        val_ds: 驗證（dev）集；給了就**每個 epoch 額外算一次它的平均 loss**，
            並用 val loss 決定 ``best_params`` / patience（review #9）。
            ``None`` = 舊行為（看訓練 loss）。

    Returns:
        ``{"history": [{"epoch","loss","val_loss","steps"}, ...], "params": dict,
        "best_loss": float, "best_val_loss": float | None, "n_steps": int,
        "stop_reason": str}``
        ``best_loss`` 是訓練 loss（停止時那一版參數的），``best_val_loss`` 是
        被選中的參數在 ``val_ds`` 上的 loss（沒有 ``val_ds`` 時是 ``None``）。

    Raises:
        RuntimeError: ``allow_training`` 不為 True。
    """
    if not allow_training:
        raise RuntimeError("拒絕執行：架構模式，需 TRENDSEG_ALLOW_TRAIN=1")

    n = _ds_len(ds)
    feats = int(np.asarray(ds["X"]).shape[-1])
    if n == 0:
        raise ValueError("資料集為空，無法訓練")
    if val_ds is not None and _ds_len(val_ds) == 0:
        raise ValueError("驗證集為空，無法早停（請傳 None 或非空的 val_ds）")

    rng = np.random.default_rng(int(tcfg.seed))
    params = init_params(rng, feats, hidden=tcfg.hidden, cfg=cfg)
    optimizer = Adam(
        params,
        lr=tcfg.lr,
        weight_decay=tcfg.weight_decay,
    )

    best_params = {key: value.copy() for key, value in params.items()}
    best_loss = float("inf")
    best_val_loss: float | None = None
    best_monitor = float("inf")  # 目前最好的「選參標準」（val loss 或訓練 loss）
    bad_epochs = 0
    steps = 0
    history: list[dict] = []
    stop_reason = "epochs"

    for epoch in range(1, int(tcfg.epochs) + 1):
        total = 0.0
        n_batches = 0
        for idx in batches(n, tcfg.batch_size, rng):
            loss, grads = batch_loss(params, ds, idx, cfg=cfg)
            if not np.isfinite(loss):
                raise RuntimeError(f"損失非有限值（epoch {epoch}，loss={loss}）")
            optimizer.step(params, grads)
            total += loss
            n_batches += 1
            steps += 1
            if max_steps is not None and steps >= int(max_steps):
                break

        epoch_loss = total / max(1, n_batches)
        val_loss = None
        if val_ds is not None:
            val_loss = _eval_loss(params, val_ds, cfg=cfg)
            if not np.isfinite(val_loss):
                raise RuntimeError(f"驗證損失非有限值（epoch {epoch}，val_loss={val_loss}）")
        history.append(
            {
                "epoch": epoch,
                "loss": float(epoch_loss),
                "val_loss": None if val_loss is None else float(val_loss),
                "steps": steps,
            }
        )
        shown = f"loss {epoch_loss:.6f}"
        if val_loss is not None:
            shown += f"  val {val_loss:.6f}"
        log(
            f"epoch {epoch:3d}/{tcfg.epochs}  {shown}  "
            f"norm {param_norm(params):.4f}"
        )

        # 選參標準：有 val_ds 就看 val loss（dev 選參），否則維持舊的訓練 loss。
        monitor = float(val_loss) if val_loss is not None else float(epoch_loss)
        if monitor < best_monitor:
            best_monitor = monitor
            best_loss = float(epoch_loss)
            if val_loss is not None:
                best_val_loss = float(val_loss)
            best_params = {key: value.copy() for key, value in params.items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(tcfg.patience):
                stop_reason = "early_stop"
                log(f"early stop：連續 {bad_epochs} 個 epoch 沒有改善")
                break

        if max_steps is not None and steps >= int(max_steps):
            stop_reason = "max_steps"
            break

    return {
        "history": history,
        "params": best_params,
        "best_loss": float(best_loss),
        "best_val_loss": best_val_loss,
        "n_steps": steps,
        "stop_reason": stop_reason,
    }


def run_cv(ds, tcfg, k=None, *, allow_training=True, log=print, cfg=None) -> dict:
    """留一基金交叉驗證（LOFO）。

    每折用留出基金當驗證集：早停／選參看 val loss（review #9），並把該折的
    ``val_loss`` 一起回傳；指標本身仍由 eval lane 的 ``evaluate_all`` 接上。

    Args:
        ds: 完整資料集。
        tcfg: :class:`TrainConfig`。
        k: 幾折；``None`` 表示每個基金各留一折（交給 ``lofo_folds``）。
        allow_training: 往下傳給 :func:`train_loop`；``main()`` 才是真正的入口守門。
        log: 記錄函式。
        cfg: 設定 dict；往下傳給 :func:`train_loop`，讓損失係數生效。

    Returns:
        ``{"k": k, "folds": [{"fold","val_fund","best_loss","val_loss","history",
        "params","n_train","n_val"}, ...]}``
    """
    from .train_data import lofo_folds  # lazy：這個模組由另一 lane 提供

    fund = np.asarray(ds["fund"])
    folds = lofo_folds(fund, k=k)
    results = []
    for i, fold in enumerate(folds):
        train_ds = _subset(ds, fold["train_idx"])
        val_ds = _subset(ds, fold["val_idx"])
        fold_log = (lambda msg, _i=i: log(f"[fold {_i + 1}] {msg}"))
        res = train_loop(
            train_ds,
            tcfg,
            allow_training=allow_training,
            log=fold_log,
            cfg=cfg,
            val_ds=val_ds,
        )
        results.append(
            {
                "fold": i,
                "val_fund": fold.get("val_fund"),
                "best_loss": res["best_loss"],
                "val_loss": res["best_val_loss"],
                "history": res["history"],
                "params": res["params"],
                "n_train": _ds_len(train_ds),
                "n_val": _ds_len(val_ds),
            }
        )
        log(
            f"[fold {i + 1}/{len(folds)}] val_fund={fold.get('val_fund')} "
            f"best_loss={res['best_loss']:.6f} "
            f"val_loss={res['best_val_loss']:.6f}"
        )
    return {"k": k, "folds": results}


# --------------------------------------------------------------------------- #
# 評估（可選；eval lane 尚未完成時優雅降級）
# --------------------------------------------------------------------------- #
def evaluate_predictions(pred_by_window, windows=None, cfg=None, log=print):
    """把已解碼的分段交給 ``trendseg.eval.evaluate_all``（lazy import + 降級）。

    ``train.py`` **不**自己產生預測：預測由 decode lane 的
    ``decode.decode_segments(...)`` 從本檔存出的參數算出，再以
    ``{label 檔 stem: pred_segments}`` 的形式送進來。這樣訓練骨架不會偷渡
    一套假的評估流程。

    Args:
        pred_by_window: ``{stem: pred_segments}``，與 ``evaluate_all`` 的介面一致。
        windows: 要評估的窗口（``None`` → 由 eval 端列舉 data/labelled）。
        cfg: 設定 dict。
        log: 記錄函式。

    Returns:
        ``evaluate_all`` 的 dict；``trendseg.eval`` 不存在或介面不符時回 ``None``
        並印警告。本函式永遠不讓呼叫端因評估而失敗。
    """
    try:
        from .eval import evaluate_all
    except ImportError as exc:  # 另一 lane 還沒交付
        log(f"警告：無法匯入 trendseg.eval（{exc}）；跳過評估。")
        return None

    if not pred_by_window:
        log("警告：沒有可評估的預測（pred_by_window 為空）；跳過評估。")
        return None

    try:
        return evaluate_all(pred_by_window, windows=windows, cfg=cfg)
    except (TypeError, ValueError, KeyError) as exc:
        log(f"警告：trendseg.eval 介面與預期不符（{exc}）；跳過評估。")
        return None


# --------------------------------------------------------------------------- #
# 命令列入口
# --------------------------------------------------------------------------- #
def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m trendseg.train",
        description="趨勢分段模型訓練（骨架；需 TRENDSEG_ALLOW_TRAIN=1 才會真的跑）",
    )
    parser.add_argument("--dataset", required=True, help="train_data.load_dataset 可讀的資料集路徑")
    parser.add_argument("--cv", action="store_true", help="跑留一基金交叉驗證")
    parser.add_argument("--k", type=int, default=None, help="CV 折數（預設：每檔基金各留一折）")
    parser.add_argument("--out", default="runs/train", help="參數與紀錄輸出目錄")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """入口；第一件事就是 env 守門。

    Returns:
        0 成功；2 未設定 ``TRENDSEG_ALLOW_TRAIN=1``（架構模式，拒絕訓練）。
    """
    if os.environ.get(TRAIN_ENV_VAR) != "1":
        print("=" * 68)
        print("警告：目前是「架構模式」，沒有真的訓練，也沒有讀取任何標注資料。")
        print(f"  要真的訓練請先設定環境變數：{TRAIN_ENV_VAR}=1")
        print("  例：$env:TRENDSEG_ALLOW_TRAIN = \"1\"; python -m trendseg.train --dataset ...")
        print("=" * 68)
        return 2

    args = _parse_args(argv)

    from .dataio import load_config
    from .train_data import load_dataset  # lazy：另一 lane 的模組

    cfg = load_config()
    tcfg = TrainConfig.from_cfg(cfg)
    ds = load_dataset(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"資料集：N={_ds_len(ds)}  W={np.asarray(ds['X']).shape[1]}  F={np.asarray(ds['X']).shape[2]}")
    print(f"超參數：{tcfg}")

    if args.cv:
        result = run_cv(ds, tcfg, k=args.k)
        for fold in result["folds"]:
            path = save_params(fold["params"], out_dir / f"fold{fold['fold'] + 1}_params.npz")
            print(f"fold {fold['fold'] + 1}（val={fold['val_fund']}）→ {path}")
        print("評估（邊界 P/R/F1、方向一致率）由 eval/decode lane 另行接上；本骨架不產生指標。")
        return 0

    result = train_loop(ds, tcfg, allow_training=True)
    path = save_params(result["params"], out_dir / "params.npz")
    print(f"最佳訓練 loss={result['best_loss']:.6f}（{result['stop_reason']}）→ {path}")
    print("評估（邊界 P/R/F1、方向一致率）由 eval/decode lane 另行接上；本骨架不產生指標。")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
