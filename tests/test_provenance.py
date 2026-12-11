r"""`trendseg.provenance` 的單元測試（純 Python 收集器，不需要 pytest）。

跑法：
    C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_provenance.py

只依賴 numpy / 標準庫，不碰 data/、不寫 docs/。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from trendseg import provenance

CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


@check("sha256_hex 已知向量")
def t_sha():
    assert provenance.sha256_hex(b"") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


@check("dataset_fingerprint：同資料同 hash、改一個樣本就變")
def t_dataset_hash():
    ds = {
        "X": np.zeros((2, 3, 1), dtype=np.float32),
        "fund": np.asarray(["F0", "F1"]),
        "window_key": np.asarray(["F0_w0", "F1_w1"]),
    }
    h1 = provenance.dataset_fingerprint(ds)
    h2 = provenance.dataset_fingerprint(dict(ds))
    assert h1 == h2, "同一份資料 hash 不穩定"
    ds2 = dict(ds)
    ds2["X"] = ds["X"].copy()
    ds2["X"][0, 0, 0] = 1.0
    assert provenance.dataset_fingerprint(ds2) != h1, "改樣本值 hash 沒變"
    ds3 = dict(ds)
    ds3["fund"] = np.asarray(["F0", "F2"])
    assert provenance.dataset_fingerprint(ds3) != h1, "改基金 hash 沒變"


@check("config_fingerprint：key 順序無關、值有關")
def t_config_hash():
    a = {"train": {"epochs": 80, "lr": 0.001}, "decode": {"min_len": 5}}
    b = {"decode": {"min_len": 5}, "train": {"lr": 0.001, "epochs": 80}}
    c = {"train": {"epochs": 40, "lr": 0.001}, "decode": {"min_len": 5}}
    assert provenance.config_fingerprint(a) == provenance.config_fingerprint(b)
    assert provenance.config_fingerprint(a) != provenance.config_fingerprint(c)


@check("collect：缺 manifest 時欄位存在且為 None")
def t_collect():
    info = provenance.collect(REPO_ROOT / "__no_such_dir__", ds=None, cfg=None)
    assert set(info) == {
        "git_head",
        "dataset_sha256",
        "config_sha256",
        "manifest_sha256",
        "manifest_path",
    }
    assert info["dataset_sha256"] is None
    assert info["config_sha256"] is None
    assert info["manifest_path"] is None


@check("collect：repo 根目錄拿到 git head 與 manifest")
def t_collect_repo():
    info = provenance.collect(REPO_ROOT, ds=None, cfg={"a": 1})
    assert info["git_head"], "REPO_ROOT 應該是 git repo"
    assert len(info["git_head"]) == 40
    assert info["config_sha256"]
    assert info["manifest_path"] == "docs/train_manifest.json"
    assert info["manifest_sha256"]


def main() -> int:
    passed = failed = 0
    for name, fn in CHECKS:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"[ok]   {name}")
    total = passed + failed
    if failed:
        print(f"FAILED {passed}/{total}")
        return 1
    print(f"ALL PASS {passed}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
