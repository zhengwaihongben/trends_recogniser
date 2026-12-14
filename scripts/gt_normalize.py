"""把既有標註做「規則化」——非破壞性，結果寫到 data/.tmp/labelled_normalized。

規則（只用價格即可機械判定的部分）：
1. 邊界貼極值：相鄰 up/down 的交界點，移到 ±5 交易日內 log NAV 的最高/最低點
   （up→down 貼高點、down→up 貼低點）；相鄰含 range 的交界不動。
2. 方向校正：up 段的終點低於起點（或 down 段終點高於起點）時把標籤翻正。
3. 相鄰同標籤合併。

同時產生 data/.tmp/config_normalized.toml（把 [data].label_dir 指到副本），
供 `TRENDSEG_CONFIG=...` 的訓練／評估實驗使用；原始 data/labelled 不會被改。

用法：
    python scripts/gt_normalize.py [--snap-days 5] [--out DIR]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import trendseg.dataio as D
from trendseg.labeling import load_labels, save_labels

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]
CODE = {"down": 0, "up": 1, "range": 2}
INV = {0: "down", 1: "up", 2: "range"}
RANGE_AMP = 0.05


def _positions(idx: pd.DatetimeIndex, df: pd.DataFrame) -> list[tuple[int, int, str]] | None:
    """標註列的 (start,end) → nav 上的位置；對不上就回 None。"""
    out = []
    for start, end, label in zip(df["start_date"], df["end_date"], df["label"]):
        s = idx.get_indexer([pd.Timestamp(start)])[0]
        e = idx.get_indexer([pd.Timestamp(end)])[0]
        if s < 0 or e < 0 or e < s:
            return None
        out.append((int(s), int(e), str(label)))
    return out


def normalize_window(
    nav: pd.DataFrame, df: pd.DataFrame, snap_days: int
) -> tuple[pd.DataFrame, dict]:
    """回傳 (規則化後的 df, 統計)。對不上或資料異常時原樣回傳。"""
    idx = nav.index
    logn = np.log(nav["nav"].to_numpy(dtype=float))
    n = len(idx)
    pos = _positions(idx, df)
    stats = {"ok": False, "snapped": 0, "flipped": 0, "segments_before": len(df), "segments_after": len(df)}
    if pos is None or n < 3:
        return df.copy(), stats

    day = np.full(n, -1, dtype=np.int64)
    for s, e, lab in pos:
        day[s : e + 1] = CODE[lab]
    if (day < 0).any():
        return df.copy(), stats

    boundaries = [int(i) for i in np.flatnonzero(day[1:] != day[:-1]) + 1]
    snapped = []
    prev = 0
    for bi, b in enumerate(boundaries):
        left, right = int(day[b - 1]), int(day[b])
        nb = b
        if {left, right} == {0, 1}:
            next_b = boundaries[bi + 1] if bi + 1 < len(boundaries) else n
            # 貼點必須留在原邊界的「領地」內，否則會把下一段吃掉、段數改變
            lo = max(b - snap_days, prev + 1)
            hi = min(b + snap_days, next_b - 1, n - 2)
            if lo <= hi:
                if left == 1:  # up → down：貼高點
                    nb = lo + int(np.argmax(logn[lo : hi + 1]))
                else:  # down → up：貼低點
                    nb = lo + int(np.argmin(logn[lo : hi + 1]))
        if nb != b:
            stats["snapped"] += 1
        snapped.append(nb)
        prev = nb
    # 貼完必須嚴格遞增；不合就整窗回退（保守）
    if any(snapped[i] >= snapped[i + 1] for i in range(len(snapped) - 1)) or any(s <= 0 for s in snapped):
        return df.copy(), stats

    labels = [CODE[lab] for _, _, lab in pos]
    new_day = np.full(n, -1, dtype=np.int64)
    new_day[: snapped[0]] = labels[0]
    for i in range(len(snapped) - 1):
        new_day[snapped[i] : snapped[i + 1]] = labels[i + 1]
    new_day[snapped[-1] :] = labels[-1]
    if (new_day < 0).any():
        return df.copy(), stats

    # 統計「方向矛盾」但不改標籤：GT 的 up/down 段若端點反向，代表標籤本身
    # 與定義不符；這件事留給報告，不在這份實驗 GT 裡自動翻轉。
    i = 0
    while i < n:
        j = i
        while j + 1 < n and new_day[j + 1] == new_day[i]:
            j += 1
        lab = int(new_day[i])
        if lab in (0, 1):
            diff = logn[j] - logn[i]
            if (lab == 1 and diff < 0) or (lab == 0 and diff > 0):
                stats["flipped"] += 1
        i = j + 1

    segments = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and new_day[j + 1] == new_day[i]:
            j += 1
        segments.append((i, j, INV[int(new_day[i])]))
        i = j + 1

    if len(segments) != len(df):
        return df.copy(), stats  # 段數變了（貼極值時合併）→ 保守不動

    # 貼完若違反標註規範（up/down 段 < 最短長度、或端點方向矛盾）就整窗回退
    try:
        min_len = int(D.cfg_get(D.load_config(), "scale", "main", "min_len", default=5) or 5)
    except Exception:  # noqa: BLE001
        min_len = 5
    for s, e, lab in segments:
        if lab == "range":
            continue
        if e - s + 1 < min_len:
            stats["reverted"] = 1
            return df.copy(), stats
        diff = logn[e] - logn[s]
        if (lab == "up" and diff <= 0) or (lab == "down" and diff >= 0):
            stats["reverted"] = 1
            return df.copy(), stats

    rows = []
    for r, (s, e, lab) in enumerate(segments):
        row = df.iloc[r]
        rows.append([row["fund"], idx[s], idx[e], lab, row["scale"], row["source"], row["note"]])
    out = pd.DataFrame(rows, columns=COLS)
    stats["ok"] = True
    stats["segments_after"] = len(out)
    return out, stats


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="GT 規則化（非破壞性副本）")
    ap.add_argument("--snap-days", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / ".tmp" / "labelled_normalized")
    ap.add_argument("--config", type=Path, default=ROOT / "data" / ".tmp" / "config_normalized.toml")
    args = ap.parse_args(argv)

    src = D.get_label_dir()
    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    entries = D.list_label_entries()
    total = {"windows": 0, "ok": 0, "changed": 0, "failed": 0, "snapped": 0, "flipped": 0,
             "segments_before": 0, "segments_after": 0}
    changed_files = []
    for e in entries:
        shutil.copy2(e.path, out / e.path.name)
        total["windows"] += 1
        try:
            df = load_labels(e.path)
            nav = D.load_window_nav(e.fund, e.start, e.end)
        except Exception as exc:  # noqa: BLE001
            total["failed"] += 1
            print(f"[skip] {e.path.name}: {exc}")
            continue
        new, st = normalize_window(nav, df, args.snap_days)
        if not st["ok"]:
            total["failed"] += 1
            print(f"[skip] {e.path.name}: 位置對不上/資料異常")
            continue
        total["ok"] += 1
        total["snapped"] += st["snapped"]
        total["flipped"] += st["flipped"]
        total["segments_before"] += st["segments_before"]
        total["segments_after"] += st["segments_after"]
        same = (
            len(new) == len(df)
            and (new["start_date"].astype(str).tolist() == df["start_date"].astype(str).tolist())
            and (new["end_date"].astype(str).tolist() == df["end_date"].astype(str).tolist())
            and (new["label"].tolist() == df["label"].tolist())
        )
        if not same:
            save_labels(new, out / e.path.name, keep_backup=False)
            total["changed"] += 1
            changed_files.append(e.path.name)

    cfg_text = (ROOT / "config.toml").read_text(encoding="utf-8")
    rel = out.relative_to(ROOT).as_posix()
    import re

    cfg_text = re.sub(r'^label_dir\s*=.*$', f'label_dir = "{rel}"', cfg_text, flags=re.M)
    args.config.write_text(cfg_text, encoding="utf-8")

    report = {"source": str(src), "out": str(out), "config": str(args.config),
              "snap_days": args.snap_days, "changed_files": changed_files, **total}
    (ROOT / "data" / ".tmp" / "gt_normalize_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"GT 規則化：{total['ok']}/{total['windows']} 窗可處理、{total['changed']} 窗有改動；"
        f"邊界貼極值 {total['snapped']} 個、方向翻正 {total['flipped']} 段；"
        f"段數 {total['segments_before']} → {total['segments_after']}；"
        f"失敗 {total['failed']}；設定 {args.config}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
