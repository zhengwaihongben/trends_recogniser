# -*- coding: utf-8 -*-
"""實驗 provenance：讓 `docs/*.json` 與 `artifacts/` 能回答「這批數字怎麼來的」。

只做四件事，全部無副作用：

- ``git_head()``：目前 checkout 的 commit（讀不到就 ``None``）。
- ``dataset_fingerprint(ds)``：``build_dataset()`` 回傳的樣本內容 hash（X + fund + window_key）。
- ``config_fingerprint(cfg)``：config 內容 hash（排序後的 JSON）。
- ``collect()``：把三者包成 ``{"git_head", "dataset_sha256", "config_sha256", "manifest"}``。

``manifest`` 指向 ``docs/train_manifest.json`` 的 sha256（若存在）；那是
`scripts/build_train_manifest.py` 產生、決定 train/dev/test 的檔案。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

__all__ = [
    "git_head",
    "sha256_hex",
    "dataset_fingerprint",
    "split_overlap",
    "config_fingerprint",
    "collect",
]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head(root) -> str | None:
    """回傳 ``git rev-parse HEAD``；非 repo／沒有 git／失敗都回 ``None``。"""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    head = done.stdout.strip()
    return head if done.returncode == 0 and head else None


#: 一起進 fingerprint 的監督陣列（改了標注／遮罩／權重，hash 就必須變）。
_FINGERPRINT_ARRAYS = (
    "X",
    "y_dir",
    "y_bnd",
    "bnd_mask",
    "mask",
    "dir_weight",
    "start_pos",
    "fund",
    "window_key",
)
#: 一起進 fingerprint 的 ``meta`` 純量（動切窗／標準化參數，hash 就必須變）。
_FINGERPRINT_META = ("window", "stride", "zscore_mode", "causal")


def _update_array(h, key: str, value) -> None:
    """把一個陣列（或純量）的 bytes／repr 餵進 hash；``None`` 直接跳過。"""
    if value is None:
        return
    h.update(f"\x00{key}:".encode("utf-8"))
    try:
        arr = np.asarray(value) if not isinstance(value, np.ndarray) else value
    except Exception:  # noqa: BLE001 - 非陣列就退回 repr
        h.update(repr(value).encode("utf-8"))
        return
    if arr.dtype.kind in ("U", "S", "O"):
        h.update("|".join(str(v) for v in arr.reshape(-1)).encode("utf-8"))
    else:
        h.update(np.ascontiguousarray(arr).tobytes())


def dataset_fingerprint(ds: dict) -> str:
    """樣本內容 hash：``X`` + 所有監督陣列 + 切窗／標準化 meta。

    只 hash ``X`` 不夠——「改 y_dir／y_bnd／mask，hash 不變」讓 provenance
    證明不了任何事（review #8）。現在把 ``y_dir`` / ``y_bnd`` / ``bnd_mask`` /
    ``mask`` / ``dir_weight`` / ``start_pos``（存在才 hash，``None`` 跳過）
    與 ``meta`` 的 ``window`` / ``stride`` / ``zscore_mode`` / ``causal`` 一起算進來。
    """
    h = hashlib.sha256()
    for key in _FINGERPRINT_ARRAYS:
        _update_array(h, key, ds.get(key))
    meta = ds.get("meta") or {}
    if isinstance(meta, dict):
        for key in _FINGERPRINT_META:
            if key in meta and meta[key] is not None:
                h.update(f"\x00meta.{key}:".encode("utf-8"))
                h.update(str(meta[key]).encode("utf-8"))
    return h.hexdigest()


def split_overlap(train_ds: dict | None, test_ds: dict | None) -> list[str] | None:
    """``train_ds`` 與 ``test_ds`` 的 ``window_key`` 實際交集（排序後）。

    舊版 provenance 把這件事寫死成 ``[]``，於是「test 沒被訓練過」根本無法
    證明（review #8）。兩邊任一邊缺資料時回 ``None``（＝未知，不是空集合）。
    """
    if train_ds is None or test_ds is None:
        return None
    a = train_ds.get("window_key")
    b = test_ds.get("window_key")
    if a is None or b is None:
        return None
    return sorted({str(v) for v in np.asarray(a).reshape(-1)} & {str(v) for v in np.asarray(b).reshape(-1)})


def config_fingerprint(cfg: dict) -> str:
    """config 內容 hash（排序 key，容許 tuple/list 混用）。"""
    try:
        text = json.dumps(cfg, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = repr(cfg)
    return sha256_hex(text.encode("utf-8"))


def collect(
    root,
    ds: dict | None = None,
    cfg: dict | None = None,
    *,
    train_ds: dict | None = None,
    test_ds: dict | None = None,
    split_overlap_value: list[str] | None = None,
) -> dict:
    """一次收齊 provenance；缺的欄位給 ``None``，呼叫端不用 try/except。

    Args:
        root: 專案根目錄（找 ``docs/train_manifest.json`` 用）。
        ds: 全量資料集（不給 ``train_ds`` 時就拿它算 fingerprint）。
        cfg: config dict。
        train_ds: 實際拿去訓練的子集；給了就用**它**算 ``dataset_sha256``
            （review #8：舊版記的是全量 ``ds``，證明不了訓練看過什麼）。
            給了才會多出 ``n_windows`` / ``split_overlap`` 兩個欄位。
        test_ds: test 子集；給了就實際算 train/test 的 ``window_key`` 交集。
        split_overlap_value: 外部已算好的交集（優先使用）。

    Returns:
        dict；``dataset_sha256`` 對應「真正訓練用的那份資料」。
    """
    root = Path(root)
    manifest = root / "docs" / "train_manifest.json"
    target = train_ds if train_ds is not None else ds
    info = {
        "git_head": git_head(root),
        "dataset_sha256": dataset_fingerprint(target) if target is not None else None,
        "config_sha256": config_fingerprint(cfg) if cfg is not None else None,
        "manifest_sha256": (
            sha256_hex(manifest.read_bytes()) if manifest.exists() else None
        ),
        "manifest_path": "docs/train_manifest.json" if manifest.exists() else None,
    }
    if train_ds is not None:
        x = train_ds.get("X")
        info["n_windows"] = int(np.asarray(x).shape[0]) if x is not None else 0
        overlap = split_overlap_value
        if overlap is None and test_ds is not None:
            overlap = split_overlap(train_ds, test_ds)
        info["split_overlap"] = overlap
    return info
