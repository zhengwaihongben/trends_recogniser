r"""`trendseg.fitseg` 的單元測試（純 Python 收集器，不需要 pytest）。

跑法：
    cd C:\Users\user\Desktop\Finance\codes\trends_recogniser
    C:\Users\user\anaconda3\envs\machine_learning\python.exe -X utf8 tests\test_fitseg.py

只依賴 numpy / pandas，不碰資料檔、不改 config.toml。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from trendseg.fitseg import DEFAULTS, decode_fit, decode_fused, fit_positions, fit_segments, fuse_positions

CHECKS = []


def check(name):
    """把一個測試函式收進 `CHECKS`（本專案的純腳本收集器風格）。"""

    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def _idx(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _assert_legal(segs, idx, min_len: int = 5) -> None:
    assert segs, "分段不得為空"
    assert pd.Timestamp(segs[0][0]) == pd.Timestamp(idx[0])
    assert pd.Timestamp(segs[-1][1]) == pd.Timestamp(idx[-1])
    for (s1, e1, l1), (s2, _e2, l2) in zip(segs, segs[1:]):
        assert pd.Timestamp(s2) > pd.Timestamp(e1), "段之間不可重疊"
        nxt = int(idx.searchsorted(pd.Timestamp(s2)))
        cur = int(idx.searchsorted(pd.Timestamp(e1)))
        assert nxt == cur + 1, "段之間不可有空隙"
        assert l1 != l2, "相鄰段標籤必須不同"
    for s, e, lab in segs:
        span = int(idx.searchsorted(pd.Timestamp(e), side="right")) - int(idx.searchsorted(pd.Timestamp(s)))
        assert span > 0
        if lab in ("up", "down"):
            assert span >= min_len, f"{lab} 段長 {span} < min_len {min_len}"


@check("fit: 單調上升序列 → 一段 up")
def test_single_up():
    idx = _idx(60)
    y = np.linspace(0.0, 0.2, 60)
    segs = decode_fit(y, idx)
    assert len(segs) == 1, segs
    assert segs[0][2] == "up"
    _assert_legal(segs, idx)


@check("fit: 先漲後跌 → 2 段、切點落在轉折附近")
def test_up_then_down():
    idx = _idx(120)
    y = np.concatenate([np.linspace(0.0, 0.3, 60), np.linspace(0.3, 0.0, 60)])
    segs = decode_fit(y, idx, {"penalty": 0.01})
    assert len(segs) == 2, segs
    assert segs[0][2] == "up" and segs[1][2] == "down"
    pos = int(idx.searchsorted(pd.Timestamp(segs[1][0])))
    assert abs(pos - 60) <= 3, pos
    _assert_legal(segs, idx)


@check("fit: 水平線 → 全部 range")
def test_flat():
    idx = _idx(40)
    segs = decode_fit(np.zeros(40), idx)
    assert len(segs) == 1 and segs[0][2] == "range", segs


@check("fit: 任意序列的輸出都合法（鋪滿、無縫、相鄰不同、min_len）")
def test_generic_legal():
    rng = np.random.default_rng(7)
    for n in (30, 60, 137, 250):
        y = np.cumsum(rng.normal(0.0, 0.01, n))
        segs = decode_fit(y, _idx(n))
        _assert_legal(segs, _idx(n))


@check("fit: penalty 越大段數越少（單調）")
def test_penalty_monotone():
    rng = np.random.default_rng(11)
    y = np.cumsum(rng.normal(0.0, 0.01, 300))
    idx = _idx(300)
    counts = [len(fit_positions(y, {"penalty": p})) for p in (0.0005, 0.002, 0.01, 0.05)]
    assert counts == sorted(counts, reverse=True), counts


@check("fit: T=0 回 []、T<min_len 回一段")
def test_edge_lengths():
    assert decode_fit(np.zeros(0), pd.DatetimeIndex([])) == []
    idx = _idx(3)
    segs = decode_fit(np.array([0.0, 0.01, 0.02]), idx)
    assert len(segs) == 1 and segs[0][2] == "up", segs


@check("fit: values 與 index 長度不一致 → ValueError")
def test_length_mismatch():
    try:
        decode_fit(np.zeros(10), _idx(9))
    except ValueError:
        return
    raise AssertionError("長度不一致應該丟 ValueError")


@check("fuse_positions: 近點吸收、遠點加入")
def test_fuse_positions():
    assert fuse_positions([10], [11, 20], 40, min_gap=2) == [10, 20]
    assert fuse_positions([10], [11, 12], 40, min_gap=2) == [10]
    assert fuse_positions([10], [13], 40, min_gap=2) == [10, 13]
    assert fuse_positions([], [0, 5, 40], 40, min_gap=2) == [5]


@check("decode_fused: 保留 CNN 切點、補上擬合切點、輸出合法")
def test_decode_fused():
    idx = _idx(120)
    y = np.concatenate([np.linspace(0.0, 0.3, 60), np.linspace(0.3, 0.0, 60)])
    cnn = [(idx[0], idx[59], "up"), (idx[60], idx[119], "down")]
    segs = decode_fused(y, idx, cnn, {"penalty": 0.01})
    _assert_legal(segs, idx)
    positions = {int(idx.searchsorted(pd.Timestamp(s))) for s, _e, _l in segs}
    assert 60 in positions, positions
    # 空 CNN 時退回純擬合
    only_fit = decode_fused(y, idx, [], {"penalty": 0.01})
    assert len(only_fit) == 2


@check("預設參數可被 cfg 覆寫、未知鍵被忽略")
def test_cfg_override():
    y = np.linspace(0.0, 0.1, 50)
    idx = _idx(50)
    assert DEFAULTS["min_len"] == 5
    strict = decode_fit(y, idx, {"min_len": 20, "penalty": 0.0, "nonsense": 1})
    _assert_legal(strict, idx, min_len=20)


def main() -> int:
    passed = 0
    failed = []
    total = len(CHECKS)
    for name, fn in CHECKS:
        try:
            fn()
        except Exception:  # noqa: BLE001 - 收集器要把每個失敗都印出來
            failed.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"[ok]   {name}")
    if failed:
        print(f"FAILED {passed}/{total}")
        return 1
    print(f"ALL PASS {passed}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
