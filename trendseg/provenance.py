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

__all__ = [
    "git_head",
    "sha256_hex",
    "dataset_fingerprint",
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


def dataset_fingerprint(ds: dict) -> str:
    """樣本內容 hash：``X`` 的 bytes + 每列的 fund / window_key。

    這樣 flip 任一窗口、改標注、動切窗參數，hash 都會變。
    """
    h = hashlib.sha256()
    x = ds.get("X")
    if x is not None:
        h.update(memoryview(x).cast("B"))
    for key in ("fund", "window_key"):
        arr = ds.get(key)
        if arr is not None:
            h.update("|".join(str(v) for v in arr).encode("utf-8"))
    return h.hexdigest()


def config_fingerprint(cfg: dict) -> str:
    """config 內容 hash（排序 key，容許 tuple/list 混用）。"""
    try:
        text = json.dumps(cfg, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = repr(cfg)
    return sha256_hex(text.encode("utf-8"))


def collect(root, ds: dict | None = None, cfg: dict | None = None) -> dict:
    """一次收齊 provenance；缺的欄位給 ``None``，呼叫端不用 try/except。"""
    root = Path(root)
    manifest = root / "docs" / "train_manifest.json"
    return {
        "git_head": git_head(root),
        "dataset_sha256": dataset_fingerprint(ds) if ds is not None else None,
        "config_sha256": config_fingerprint(cfg) if cfg is not None else None,
        "manifest_sha256": (
            sha256_hex(manifest.read_bytes()) if manifest.exists() else None
        ),
        "manifest_path": "docs/train_manifest.json" if manifest.exists() else None,
    }
