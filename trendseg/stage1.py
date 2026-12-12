"""Stage 1「特徵模型」：把逐日特徵表餵給 sklearn 的梯度提升樹，輸出逐日機率。

與 Stage 0 baseline 的差別只有一個：這裡**有學習**。不加神經網路、不加第三方
套件（只用已安裝的 scikit-learn），也不改動 `train_data` / `decode` / `eval` /
`baseline` 的任何語意。

兩個模型，兩個問題
------------------
方向模型（3 類，``0=up 1=down 2=range``）
    吃「單日 8 維特徵」，回答「這一天是哪一種趨勢」。
邊界模型（二元）
    吃「相鄰兩天的配對特徵」，回答「``t`` 與 ``t+1`` 之間是不是切點」。
    配對特徵是 ``[x_t, x_{t+1}, x_{t+1}-x_t, |x_{t+1}-x_t|]``（32 維）：
    差值給「變化量」，絕對值給「變化幅度」，模型不必自己從兩個 8 維向量
    反推差值。

不跨窗、不看未來
----------------
`direction_rows()` 只用同一個樣本（同一個 W 天切片）內的資料；`boundary_rows()`
的每一列也只由相鄰兩天組成，**窗尾最後一點不產生樣本**（沒有 ``t+1``）。
特徵本身（`train_data.FEATURE_NAMES`）全部只往左看，因此攤平不會引入未來資訊。

不做標準化
----------
`build_dataset()` 的 ``X`` 已經逐窗標準化過（每個 250 天切片用自己的均值／
標準差），這裡**不再重算**：重算會把「逐日樣本」的尺度洗掉，模型看到的分布
反而跟訓練時不一致。

機率欄序契約
------------
`predict_window_probs()` 的輸出欄序固定是 ``0=up, 1=down, 2=range``，與
`decode.decode_segments()` / `eval.LABEL_ORDER` 一致。sklearn 的
``predict_proba`` 欄序跟著 ``classes_`` 走（訓練集少了某一類就會位移），
這裡用 ``classes_`` 把欄位重新映射回固定順序，呼叫端不必知道這件事。
"""

from __future__ import annotations

import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from .dataio import cfg_get
from .fileio import atomic_write_bytes, backup_with_stamp
from .train_data import FEATURE_NAMES

__all__ = [
    "LABEL_ORDER",
    "N_FEATURES",
    "N_DIR_CLASSES",
    "PAIR_DIM",
    "DEFAULT_MODEL_PATH",
    "MODEL_VERSION",
    "direction_rows",
    "boundary_rows",
    "subset_dataset",
    "train_stage1",
    "predict_window_probs",
    "save_model",
    "load_model",
]

#: 機率欄序與逐日標籤順序（必須與 `decode` / `eval` 一致）。
LABEL_ORDER = ("up", "down", "range")
N_DIR_CLASSES = 3

N_FEATURES = len(FEATURE_NAMES)
#: 配對特徵維度：x_t(8) + x_{t+1}(8) + 差值(8) + 絕對差(8)。
PAIR_DIM = 4 * N_FEATURES

#: 專案根目錄（`stage1.py` 在 ``trendseg/`` 底下）。
_REPO_ROOT = Path(__file__).resolve().parent.parent

#: 模型檔的預設位置（相對專案根目錄；`save_model()` 會自動建目錄）。
DEFAULT_MODEL_PATH = "artifacts/stage1_model.pkl"

#: 模型檔格式版本；`load_model()` 只認這個值。
MODEL_VERSION = 1

#: `save_model()` 沒被指定 window/stride 時採用的數字（與 config 預設一致）。
_FALLBACK_WINDOW = 250
_FALLBACK_STRIDE = 20

#: `train_stage1()` 的預設超參數（可由 config 的 ``[stage1]`` 覆寫）。
_DEFAULT_PARAMS = {
    "max_iter": 120,
    "learning_rate": 0.1,
    "max_depth": 6,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
}


# --------------------------------------------------------------------------- #
# 攤平：逐日樣本
# --------------------------------------------------------------------------- #
def direction_rows(ds: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 ``(N, W, F)`` 的資料集攤平成逐日方向樣本。

    只保留 ``mask == 1`` 且 ``y_dir >= 0`` 的位置：遮罩外的日子（短段、邊界
    前後忽略帶、未標注）不進訓練，否則模型會學到「雜訊也是標籤」。

    攤平**不跨窗**：每一列都來自某一個窗口的某一天，``X`` 的列序是
    ``(窗口, 天)`` 的字典序，不會把兩個窗口的天黏成一個樣本。

    Parameters
    ----------
    ds
        `train_data.build_dataset()` 的回傳值（至少要有 ``X`` / ``y_dir`` /
        ``mask``）。

    Returns
    -------
    tuple
        ``(X, y, mask)``：``X`` ``(M, F)`` float32、``y`` ``(M,)`` int64
        （0/1/2）、``mask`` ``(M,)`` float32（全為 1.0；保留是為了讓呼叫端能
        直接拿去做樣本加權）。``M == 0`` 時回空陣列（形狀仍是 ``(0, F)``）。
    """
    X = np.asarray(ds["X"], dtype=np.float32)
    y = np.asarray(ds["y_dir"], dtype=np.int64)
    mask = np.asarray(ds["mask"], dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"ds['X'] 應為 (N, W, F)，實際 {X.shape}")
    if X.shape[2] != N_FEATURES:
        raise ValueError(
            f"ds['X'] 的特徵數 {X.shape[2]} 與 FEATURE_NAMES({N_FEATURES}) 不一致"
        )
    if y.shape != X.shape[:2] or mask.shape != X.shape[:2]:
        raise ValueError(
            f"y_dir {y.shape} / mask {mask.shape} 與 X 的前兩維 {X.shape[:2]} 不一致"
        )

    keep = (mask > 0.5) & (y >= 0)
    return (
        np.ascontiguousarray(X[keep], dtype=np.float32),
        np.ascontiguousarray(y[keep], dtype=np.int64),
        np.ascontiguousarray(mask[keep], dtype=np.float32),
    )


# --------------------------------------------------------------------------- #
# 攤平：相鄰日配對（邊界）
# --------------------------------------------------------------------------- #
def boundary_rows(ds: dict) -> tuple[np.ndarray, np.ndarray]:
    """把資料集攤平成「相鄰兩天」的邊界樣本。

    第 ``t`` 個樣本（``0 <= t <= W-2``）代表「第 ``t`` 天與第 ``t+1`` 天之間」，
    特徵是 ``[x_t(8), x_{t+1}(8), x_{t+1}-x_t(8), |x_{t+1}-x_t|(8)]``，共
    ``PAIR_DIM == 32`` 維；標籤取 ``y_bnd``（1＝切點、0＝不是）。

    只保留 ``y_bnd >= 0`` 的位置（``train_data.boundary_target()`` 只在兩天
    都有標籤時才給 0/1，未標注是 -1）；**窗尾最後一點不產生樣本**，所以每個
    窗口最多貢獻 ``W-1`` 列。配對嚴格限制在同一窗內：跨窗的兩天不會被配成
    一列。

    Parameters
    ----------
    ds
        `train_data.build_dataset()` 的回傳值（需要 ``X`` / ``y_bnd``）。

    Returns
    -------
    tuple
        ``(X, y)``：``X`` ``(M2, 32)`` float32、``y`` ``(M2,)`` int64（0/1）。
        ``W < 2`` 或沒有可用位置時回 ``(0, 32)`` / ``(0,)``。
    """
    X = np.asarray(ds["X"], dtype=np.float32)
    if X.ndim != 3 or X.shape[2] != N_FEATURES:
        raise ValueError(f"ds['X'] 應為 (N, W, {N_FEATURES})，實際 {X.shape}")
    y_bnd = np.asarray(ds["y_bnd"], dtype=np.float32)
    n, w, _f = X.shape
    if w < 2:
        return np.zeros((0, PAIR_DIM), dtype=np.float32), np.zeros(0, dtype=np.int64)
    if y_bnd.shape != (n, w - 1):
        raise ValueError(f"ds['y_bnd'] 應為 {(n, w - 1)}，實際 {y_bnd.shape}")

    x_t = X[:, :-1, :]                       # (N, W-1, F) 位置 t
    x_n = X[:, 1:, :]                        # (N, W-1, F) 位置 t+1
    delta = x_n - x_t
    feats = np.concatenate([x_t, x_n, delta, np.abs(delta)], axis=2)

    keep = y_bnd >= 0
    return (
        np.ascontiguousarray(feats[keep], dtype=np.float32),
        np.ascontiguousarray(y_bnd[keep], dtype=np.int64),
    )


# --------------------------------------------------------------------------- #
# 切分輔助
# --------------------------------------------------------------------------- #
def subset_dataset(ds: dict, funds) -> dict:
    """只留指定標的的樣本，回傳新的 ds（不動原物件）。

    用途是「只用 train 標的 fit」：`train_stage1()` 不知道切分，由呼叫端把
    ds 裁成 train 標的再傳進去。``meta`` 會一併更新 ``funds``。

    Parameters
    ----------
    ds
        `train_data.build_dataset()` 的回傳值。
    funds
        要保留的標的代碼（可迭代；比對時去空白、轉大寫）。

    Returns
    -------
    dict
        與輸入同結構的 shallow copy；逐樣本陣列（``X`` / ``y_dir`` / ``y_bnd``
        / ``mask`` / ``fund`` / ``window_key`` / ``start_pos``）已篩選。
    """
    wanted = {str(f).strip().upper() for f in funds}
    codes = np.asarray(ds["fund"]).astype(str)
    keep = np.isin(np.char.upper(np.char.strip(codes)), sorted(wanted))

    out = dict(ds)
    for key in ("X", "y_dir", "y_bnd", "mask", "fund", "window_key", "start_pos"):
        if key in ds:
            out[key] = np.asarray(ds[key])[keep]
    meta = dict(ds.get("meta") or {})
    meta["funds"] = sorted(set(np.asarray(out["fund"]).astype(str).tolist()))
    out["meta"] = meta
    return out


# --------------------------------------------------------------------------- #
# 單類退化模型
# --------------------------------------------------------------------------- #
class _ConstantProba:
    """訓練集只有一個類別時的退化模型：永遠回傳同一組機率。

    sklearn 的分類器要求至少兩個類別；某個切分若完全沒有邊界（或只有一種
    方向），與其讓整個流程炸掉，不如回一個「沒有資訊」的常數預測，並在
    `train_stage1()` 的回傳值裡留下標記。介面只實作 ``classes_`` /
    ``predict_proba``，剛好是 `predict_window_probs()` 需要的兩個屬性。
    """

    def __init__(self, classes, probs):
        self.classes_ = np.asarray(classes, dtype=np.int64)
        self._probs = np.asarray(probs, dtype=np.float64).reshape(1, -1)

    def predict_proba(self, x) -> np.ndarray:
        """回傳 ``(n_samples, len(classes_))`` 的常數機率。"""
        n = np.asarray(x).shape[0]
        return np.repeat(self._probs, n, axis=0)


def _fit_classifier(X, y, params):
    """fit 一個 HGB 分類器；樣本為空或只有單一類別時退回常數模型。

    類別數不寫死：模型自己從 ``y`` 學 ``classes_``，
    `predict_window_probs()` 再依 ``classes_`` 把欄位映射回固定順序。
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    y = np.asarray(y, dtype=np.int64).ravel()
    if y.size == 0:
        return _ConstantProba([0], [1.0])
    present = np.unique(y)
    if present.size < 2:
        return _ConstantProba(present, [1.0])

    model = HistGradientBoostingClassifier(
        max_iter=int(params["max_iter"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        l2_regularization=float(params["l2_regularization"]),
        class_weight="balanced",
        random_state=0,
    )
    model.fit(X, y)
    return model


# --------------------------------------------------------------------------- #
# 訓練
# --------------------------------------------------------------------------- #
def _param(cfg: dict | None, key: str):
    """讀 ``[stage1].<key>``；缺鍵／壞值一律回預設（不在這裡拋錯）。"""
    default = _DEFAULT_PARAMS[key]
    try:
        value = cfg_get(cfg, "stage1", key, default=default)
    except (TypeError, ValueError):
        return default
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        return default


def train_stage1(ds: dict, cfg: dict | None = None) -> dict:
    """在給定的資料集上 fit 方向模型與邊界模型（純 sklearn）。

    **呼叫端負責切分**：傳進來的 ``ds`` 必須只含 train 標的（用
    `subset_dataset()` 篩），否則 dev/test 的特徵會漏進模型。

    ``ds["X"]`` 已經逐窗標準化，這裡不再重算。超參數預設值見
    `_DEFAULT_PARAMS`，可由 ``config.toml`` 的 ``[stage1]`` 覆寫；實際用的值
    會原樣放進回傳值的 ``params``，方便寫進結果 JSON。

    Parameters
    ----------
    ds
        `train_data.build_dataset()` 的回傳值（可先 `subset_dataset()`）。
    cfg
        config dict；``None`` 代表全部走預設值。

    Returns
    -------
    dict
        ``{"direction": 模型, "boundary": 模型, "features": [特徵名...],
        "params": {...}, "n_rows": {...}, "degenerate": {...}}``。
        ``degenerate`` 記錄哪個模型因為「只有單一類別」而退回常數預測。
    """
    params = {key: _param(cfg, key) for key in _DEFAULT_PARAMS}

    x_dir, y_dir, _mask = direction_rows(ds)
    direction = _fit_classifier(x_dir, y_dir, params)

    x_bnd, y_bnd = boundary_rows(ds)
    boundary = _fit_classifier(x_bnd, y_bnd, params)

    return {
        "direction": direction,
        "boundary": boundary,
        "features": list(FEATURE_NAMES),
        "params": dict(params),
        "n_rows": {"direction": int(x_dir.shape[0]), "boundary": int(x_bnd.shape[0])},
        "degenerate": {
            "direction": int(len(getattr(direction, "classes_", []))) < 2,
            "boundary": int(len(getattr(boundary, "classes_", []))) < 2,
        },
    }


# --------------------------------------------------------------------------- #
# 推論
# --------------------------------------------------------------------------- #
def _pair_features(x: np.ndarray) -> np.ndarray:
    """``(T, F)`` 逐日特徵 → ``(T-1, 4F)`` 相鄰日配對特徵（與訓練同式）。"""
    a = np.asarray(x, dtype=np.float32)
    x_t, x_n = a[:-1], a[1:]
    delta = x_n - x_t
    return np.concatenate([x_t, x_n, delta, np.abs(delta)], axis=1)


def predict_window_probs(models: dict, x_win) -> tuple[np.ndarray, np.ndarray]:
    """對一個窗口（或一個切片）產生逐日方向機率與逐日邊界機率。

    Parameters
    ----------
    models
        `train_stage1()` 的回傳值（只需 ``direction`` / ``boundary`` 兩個模型）。
    x_win
        ``(W, F)`` 的逐日特徵，**必須已經用該窗（該切片）自己的統計量標準化**
        過（`build_dataset()` 產出的形式）。F 必須等於 `FEATURE_NAMES` 的長度。

    Returns
    -------
    tuple
        ``(dir_probs, bnd_probs)``：

        * ``dir_probs`` ``(W, 3)`` float64，欄序固定 ``0=up 1=down 2=range``，
          每列加總為 1；
        * ``bnd_probs`` ``(W-1,)`` float64，位置 ``t`` 代表「第 t 天與第 t+1 天
          之間」是切點的機率；``W < 2`` 時是空陣列。

        ``W == 0`` 時回 ``((0, 3), (0,))``。
    """
    x = np.asarray(x_win, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise ValueError(f"x_win 應為 (W, {N_FEATURES})，實際 {x.shape}")
    n_days = int(x.shape[0])

    dir_probs = np.zeros((n_days, N_DIR_CLASSES), dtype=np.float64)
    degenerate = models.get("degenerate") or {}
    dir_degenerate = bool(degenerate.get("direction"))
    if n_days and dir_degenerate:
        # review #10d：訓練集只有單一類別時，常數分類器會回 p=1.0 給那一類。
        # 那等於「模型很確定」，但其實它什麼都沒學到——改成均勻 1/3 並警告。
        dir_probs[:] = 1.0 / N_DIR_CLASSES
        warnings.warn(
            "stage1 方向模型是退化模型（訓練集只有單一類別），"
            "方向機率一律回均勻 1/3；請補更多標注再重訓",
            RuntimeWarning,
            stacklevel=2,
        )
    elif n_days:
        model = models["direction"]
        proba = np.asarray(model.predict_proba(x), dtype=np.float64)
        for col, cls in enumerate(np.asarray(model.classes_).ravel()):
            code = int(cls)
            if 0 <= code < N_DIR_CLASSES:
                dir_probs[:, code] = proba[:, col]

    bnd_probs = np.zeros(max(n_days - 1, 0), dtype=np.float64)
    if n_days >= 2:
        model_b = models["boundary"]
        pair = _pair_features(x)
        proba_b = np.asarray(model_b.predict_proba(pair), dtype=np.float64)
        classes = np.asarray(model_b.classes_).ravel()
        hit = np.flatnonzero(classes == 1)
        if hit.size:
            bnd_probs = proba_b[:, int(hit[0])]
        # 訓練集沒有「切點」這個類別 → classes_ == [0]，機率留在 0.0（不切）。

    return dir_probs, bnd_probs


# --------------------------------------------------------------------------- #
# 模型存檔 / 讀檔
# --------------------------------------------------------------------------- #
#: 模型檔反序列化白名單（review #16）。
#:
#: ``pickle.load`` 等於執行檔內的任意程式碼；模型檔可能來自別的機器／被替換。
#: 這裡只放「存 dict + numpy dtype/array + sklearn HGB/LabelEncoder」真正需要的
#: 類別（用 pickletools 掃過 ``artifacts/stage1_model.pkl`` 得到，沒有真的
#: unpickle 任何東西）。名單外一律 ValueError。
_SAFE_PICKLE_BUILTINS = frozenset(
    {
        "builtins.dict",
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.str",
        "builtins.int",
        "builtins.float",
        "builtins.bool",
        "builtins.bytes",
        "builtins.bytearray",
        "builtins.complex",
        "builtins.slice",
        "builtins.range",
        "builtins.object",
        "builtins.NoneType",
        "copyreg._reconstructor",
        "copyreg.__newobj__",
        # NumPy 1.x 的舊模組路徑（pickle 會把 numpy.core 寫進檔）
        "numpy.core.multiarray._reconstruct",
        "numpy.core.multiarray.scalar",
        "numpy.core.numeric._frombuffer",
        "numpy.ndarray",
        "numpy.dtype",
        # NumPy 2.x 的新路徑
        "numpy._core.multiarray._reconstruct",
        "numpy._core.multiarray.scalar",
        "numpy._core.numeric._frombuffer",
        # 隨機生成器（HGB 的 random_state）
        "numpy.random._pickle.__bit_generator_ctor",
        "numpy.random._pickle.__generator_ctor",
        "numpy.random._pcg64.PCG64",
        "numpy.random.bit_generator.SeedSequence",
        "numpy.random.bit_generator.__pyx_unpickle_SeedSequence",
        # sklearn HGB 的分類器與其內部組件
        "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting."
        "HistGradientBoostingClassifier",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        "sklearn.preprocessing._label.LabelEncoder",
        # sklearn 的 loss / link 物件（HGB 訓練後會把 loss 一起 pickle）
        "sklearn._loss._loss.CyHalfBinomialLoss",
        "sklearn._loss._loss.CyHalfMultinomialLoss",
        "sklearn._loss._loss.__pyx_unpickle_CyHalfMultinomialLoss",
        "sklearn._loss.link.Interval",
        "sklearn._loss.link.LogitLink",
        "sklearn._loss.link.MultinomialLogit",
        "sklearn._loss.loss.HalfBinomialLoss",
        "sklearn._loss.loss.HalfMultinomialLoss",
    }
)

#: 允許的「類別家族」前綴：Cython 產生的 ``__pyx_unpickle_*`` 會隨版本增減，
#: 逐一列舉會讓升級 sklearn 就讀不回舊模型。只放本模型真的會用到的子模組。
_SAFE_PICKLE_PREFIXES = (
    "numpy.dtype.",
    "numpy.random._",
    "sklearn._loss.link.",
    "sklearn._loss.loss.",
    "sklearn._loss._loss.",
)


class _UnsafeModelFile(ValueError):
    """模型檔裡有白名單以外的類別（可能是惡意 pickle）。"""


class _RestrictedUnpickler(pickle.Unpickler):
    """只允許白名單類別的 ``Unpickler``；其餘 raise :class:`_UnsafeModelFile`。"""

    def find_class(self, module: str, name: str):  # noqa: D102 - 說明見類別 docstring
        full = f"{module}.{name}"
        if full in _SAFE_PICKLE_BUILTINS or full.startswith(_SAFE_PICKLE_PREFIXES):
            return super().find_class(module, name)
        raise _UnsafeModelFile(
            f"模型檔含有不允許的類別：{full}（為了安全，只接受白名單內的 "
            "numpy / sklearn 類別；請確認模型檔來源或重新訓練）"
        )


def _model_path(path) -> Path:
    """把模型路徑解析成絕對路徑（相對路徑一律以專案根目錄為基準）。"""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return p


def save_model(
    models: dict,
    path=DEFAULT_MODEL_PATH,
    *,
    window=None,
    stride=None,
    train_instruments=None,
    n_train_samples=None,
) -> Path:
    """把 `train_stage1()` 的兩個模型 pickle 成一個檔案。

    存檔格式（標準庫 ``pickle``，不引入 joblib 以外的新套件）::

        {"version": 1,
         "direction": <模型>, "boundary": <模型>,
         "meta": {"features": [...], "window": int, "stride": int,
                  "trained_at": ISO 字串, "train_instruments": [...],
                  "n_train_samples": int}}

    Parameters
    ----------
    models
        `train_stage1()` 的回傳值（至少要有 ``direction`` / ``boundary``）。
    path
        輸出路徑；相對路徑以專案根目錄解析。預設 `DEFAULT_MODEL_PATH`。
        上層目錄不存在會自動建立。
    window, stride
        訓練切片參數；不給就取 ``models["meta"]``，再沒有就用 config 的預設值
        （250 / 20）。推論時要照同一組切片走，所以這個數字必須存下來。
    train_instruments
        訓練用的標的代碼；不給就取 ``models["meta"]["funds"]``。
    n_train_samples
        訓練樣本數（窗口數）；不給就試 ``models["n_rows"]["direction"]``。

    Returns
    -------
    pathlib.Path
        實際寫入的絕對路徑。
    """
    if not isinstance(models, dict):
        raise ValueError(f"models 應為 dict，實際 {type(models).__name__}")
    for key in ("direction", "boundary"):
        if key not in models:
            raise ValueError(f"models 缺少 {key!r}（需先跑 train_stage1()）")

    meta_src = dict(models.get("meta") or {})
    window = _FALLBACK_WINDOW if window is None else window
    stride = _FALLBACK_STRIDE if stride is None else stride
    if models.get("meta"):
        window = meta_src.get("window", window)
        stride = meta_src.get("stride", stride)
    if train_instruments is None:
        train_instruments = meta_src.get("funds") or []
    if n_train_samples is None:
        n_train_samples = (models.get("n_rows") or {}).get("direction", 0)

    payload = {
        "version": MODEL_VERSION,
        "direction": models["direction"],
        "boundary": models["boundary"],
        "meta": {
            "features": list(models.get("features") or FEATURE_NAMES),
            "window": int(window),
            "stride": int(stride),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "train_instruments": [str(f) for f in (train_instruments or [])],
            "n_train_samples": int(n_train_samples or 0),
        },
    }

    out_path = _model_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # review #13：先備份舊模型（重訓一小時才有一份，不能寫壞就沒了），再原子
    # 寫入——中途斷電／磁碟滿不會留下半個 pickle 把整個 stage1 弄壞。
    backup_with_stamp(out_path, suffix=".bak", keep=3)
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    return atomic_write_bytes(out_path, data)


def load_model(path=DEFAULT_MODEL_PATH) -> dict:
    """讀回 `save_model()` 寫的模型檔，並驗證格式與版本。

    Parameters
    ----------
    path
        模型檔路徑；相對路徑以專案根目錄解析。

    Returns
    -------
    dict
        與 `save_model()` 寫入時同結構的 dict（``version`` / ``direction`` /
        ``boundary`` / ``meta``），可直接餵給 `predict_window_probs()`。

    Raises
    ------
    FileNotFoundError
        檔案不存在（訊息會指出解析後的絕對路徑）。
    ValueError
        檔案不是合法 pickle、不是 dict、缺欄位，或 ``version`` 不是
        `MODEL_VERSION`。
    """
    model_path = _model_path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"找不到模型檔：{model_path}"
            "（請先跑 scripts\\run_stage1.py 產生，或用 --model 指定路徑）"
        )

    try:
        with open(model_path, "rb") as fh:
            # review #16：不直接用 pickle.load —— 那等於執行檔內任意程式碼。
            # 走白名單 Unpickler，名單外的類別直接 ValueError。
            blob = _RestrictedUnpickler(fh).load()
    except _UnsafeModelFile as exc:
        raise ValueError(f"模型檔被拒絕：{model_path}：{exc}") from exc
    except Exception as exc:  # noqa: BLE001 - 壞檔一律轉成清楚的 ValueError
        raise ValueError(
            f"模型檔無法讀取（不是合法的 pickle）：{model_path}：{type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(blob, dict):
        raise ValueError(
            f"模型檔格式錯誤：{model_path} 的內容是 {type(blob).__name__}，應為 dict"
        )
    if "version" not in blob:
        raise ValueError(f"模型檔格式錯誤：{model_path} 缺少 'version' 欄位")
    version = blob.get("version")
    if not isinstance(version, int) or version != MODEL_VERSION:
        raise ValueError(
            f"模型版本不支援：{model_path} 是 version={version!r}，"
            f"本程式只認 version={MODEL_VERSION}（請重新訓練或換模型檔）"
        )

    for key in ("direction", "boundary"):
        model = blob.get(key)
        if model is None:
            raise ValueError(f"模型檔格式錯誤：{model_path} 缺少 {key!r} 模型")
        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError(
                f"模型檔格式錯誤：{model_path} 的 {key!r} 沒有 predict_proba()，"
                "不是訓練好的分類器"
            )

    meta = blob.get("meta")
    if not isinstance(meta, dict):
        raise ValueError(f"模型檔格式錯誤：{model_path} 缺少 'meta' dict")
    feats = meta.get("features")
    if not isinstance(feats, (list, tuple)) or len(feats) != N_FEATURES:
        raise ValueError(
            f"模型檔格式錯誤：{model_path} 的特徵清單應為 {N_FEATURES} 個，"
            f"實際 {None if feats is None else len(feats)} 個"
        )

    return blob
