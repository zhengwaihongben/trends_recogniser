"""GT 可疑段的掃描、清單、逐段複核（不修改任何標註）。

兩種模式（`mode=`）：

- ``conflict``：**端點方向矛盾**——up 段終點卻低於起點（或 down 反之）。
  這是標籤與定義直接衝突，一定是錯。實測目前語料 **0 段**（舊文件寫的 696 段
  是誤記，見 `docs/gt_conflicts.md`）。
- ``leak``：**段內越界**——up 段內部的最高點比段終點高（down 反之），代表邊界
  沒切在轉折點上、段裡偷渡了下一段的走勢。門檻用 `min_overshoot`（log 空間，
  預設 0.10＝10%）。實測 >10% 有 793 段，是現在最大的 GT 噪聲來源。

預設**只列清單**，改不改由人工在標注器裡決定；`gt_fix_endpoints.py` 才是會寫檔的
自動修正（dry-run 預設）。

主要入口：

- `find_conflicts(df, nav, ...)` / `find_leaks(df, nav, ..., min_overshoot)`：單窗。
- `scan_conflicts(cfg, mode=..., min_overshoot=...)`：掃全部窗口，回傳 JSON payload。
- `materialize_raw(conflict, out_dir)`：把該窗口的 NAV 寫成 labeler 可吃的 3 欄 CSV，
  讓「複核」能直接開標注器（`--source auto` 會載入 data/labelled 的既有標註）。
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import dataio as D
from .labeling import load_labels

MODES = ("conflict", "leak")
LEAK_MIN_OVERSHOOT = 0.10

_WINDOW_RE = re.compile(r"_(?P<s>\d{8})_(?P<e>\d{8})\.csv$")


def window_dates(file_name: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """從標註檔名 `<code>_<YYYYMMDD>_<YYYYMMDD>.csv` 取出窗口起迄。"""
    m = _WINDOW_RE.search(Path(file_name).name)
    if not m:
        return None
    return pd.Timestamp(m.group("s")), pd.Timestamp(m.group("e"))


def _log_nav(nav: pd.DataFrame) -> pd.Series:
    vals = nav["nav"].to_numpy(dtype=float)
    return pd.Series(
        [math.log(v) if v and v > 0 else float("nan") for v in vals], index=nav.index
    )


def _segments(df: pd.DataFrame, idx):
    """逐列產出 (label, start_pos, end_pos)；對不上 NAV 的列直接略過。"""
    for row in df.itertuples(index=False):
        label = str(getattr(row, "label", ""))
        if label not in ("up", "down"):
            continue
        start = pd.Timestamp(getattr(row, "start_date"))
        end = pd.Timestamp(getattr(row, "end_date"))
        s = idx.get_indexer([start])[0]
        e = idx.get_indexer([end])[0]
        if s < 0 or e < 0 or e <= s:
            continue
        yield label, int(s), int(e), start, end


def find_conflicts(
    df: pd.DataFrame,
    nav: pd.DataFrame,
    *,
    fund: str = "",
    file: str = "",
    window_start=None,
    window_end=None,
) -> list[dict]:
    """回傳單一窗口內的端點矛盾段（依 |位移| 由大到小）。"""
    idx = nav.index
    logn = _log_nav(nav)
    out: list[dict] = []
    for label, s, e, start, end in _segments(df, idx):
        a, b = float(logn.iloc[s]), float(logn.iloc[e])
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        delta = b - a
        if (label == "up" and delta >= 0) or (label == "down" and delta <= 0):
            continue
        out.append(_record("conflict", label, s, e, start, end, delta, abs(delta),
                           fund, file, window_start, window_end, idx))
    out.sort(key=lambda c: c["severity"], reverse=True)
    return out


def find_leaks(
    df: pd.DataFrame,
    nav: pd.DataFrame,
    *,
    fund: str = "",
    file: str = "",
    window_start=None,
    window_end=None,
    min_overshoot: float = LEAK_MIN_OVERSHOOT,
) -> list[dict]:
    """段內越界：up 段的內部最高點比終點高（down 反之）超過門檻。"""
    idx = nav.index
    logn = _log_nav(nav)
    out: list[dict] = []
    for label, s, e, start, end in _segments(df, idx):
        seg = logn.iloc[s : e + 1].to_numpy(dtype=float)
        if pd.isna(seg).any():
            continue
        if label == "up":
            # 段界應在高點：段內高於終點多少 = 越界
            overshoot = float(seg.max()) - float(logn.iloc[e])
        else:
            # 段界應在低點：段內低於終點多少 = 越界
            overshoot = float(logn.iloc[e]) - float(seg.min())
        if overshoot <= float(min_overshoot):
            continue
        delta = float(logn.iloc[e]) - float(logn.iloc[s])
        out.append(
            _record("leak", label, s, e, start, end, delta, overshoot,
                    fund, file, window_start, window_end, idx)
        )
    out.sort(key=lambda c: c["severity"], reverse=True)
    return out


def _record(kind, label, s, e, start, end, delta, severity, fund, file,
            window_start, window_end, idx) -> dict:
    return {
        "kind": kind,
        "fund": fund,
        "file": file,
        "window_start": (pd.Timestamp(window_start) if window_start is not None else idx[0]).date().isoformat(),
        "window_end": (pd.Timestamp(window_end) if window_end is not None else idx[-1]).date().isoformat(),
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "label": label,
        "delta": round(delta, 6),
        "days": int(e - s + 1),
        "severity": round(severity, 6),
        "overshoot": round(severity, 6) if kind == "leak" else None,
    }


def scan_conflicts(
    cfg: dict | None = None,
    *,
    label_dir=None,
    mode: str = "conflict",
    min_overshoot: float = LEAK_MIN_OVERSHOOT,
) -> dict:
    """掃全部標註窗口，回傳 payload；讀不到 NAV 的窗口記在 `skipped` 但不中斷。"""
    if mode not in MODES:
        raise ValueError(f"mode 必須是 {MODES}，收到 {mode!r}")
    cfg = D.load_config() if cfg is None else cfg
    entries = D.list_label_entries(cfg, label_dir=label_dir)
    hits: list[dict] = []
    skipped: list[dict] = []
    for entry in entries:
        try:
            df = load_labels(entry.path)
            nav = D.load_window_nav(entry.fund, entry.start, entry.end, cfg=cfg)
        except Exception as exc:  # noqa: BLE001 - 單窗失敗不該帶走整批
            skipped.append({"file": entry.path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        finder = find_conflicts if mode == "conflict" else find_leaks
        kwargs = {} if mode == "conflict" else {"min_overshoot": min_overshoot}
        hits.extend(
            finder(
                df,
                nav,
                fund=entry.fund,
                file=entry.path.name,
                window_start=entry.start,
                window_end=entry.end,
                **kwargs,
            )
        )
    by_window: dict[str, int] = {}
    for c in hits:
        by_window[c["file"]] = by_window.get(c["file"], 0) + 1
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label_dir": str(D.get_label_dir(cfg)),
        "mode": mode,
        "min_overshoot": float(min_overshoot),
        "windows_scanned": len(entries),
        "total": len(hits),
        "windows_with_conflicts": len(by_window),
        "conflicts": hits,
        "skipped": skipped,
    }


def save_conflicts(payload: dict, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def load_conflicts(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def conflict_note(c: dict, index: int, total: int) -> str:
    """標注器上方那行提示。"""
    if c.get("kind") == "leak":
        tag = f"段內越界 {c['severity']:.2%}"
    else:
        tag = f"端點反向、位移 {c['delta']:+.2%}"
    return (
        f"複核 {index}/{total}：{c['fund']} {c['label']} "
        f"{c['start']}~{c['end']}（{tag}、{c['days']} 日）"
    )


def materialize_raw(c: dict, out_dir, cfg: dict | None = None) -> Path:
    """把矛盾段所在窗口寫成 labeler 可讀的 Date,NAV,DailyReturn CSV。"""
    cfg = D.load_config() if cfg is None else cfg
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nav = D.load_window_nav(c["fund"], c["window_start"], c["window_end"], cfg=cfg)
    if "nav" not in nav.columns:
        raise ValueError("NAV 資料缺少 nav 欄")
    frame = pd.DataFrame({"Date": nav.index.strftime("%Y-%m-%d"), "NAV": nav["nav"].to_numpy()})
    prev = frame["NAV"].shift(1)
    frame["DailyReturn"] = ((frame["NAV"] / prev - 1.0) * 100.0).round(6)
    path = out / c["file"]
    frame.to_csv(path, index=False, encoding="utf-8")
    return path


def review_cmd(c: dict, index: int, total: int, conflicts_path, cfg: dict | None = None) -> list[str]:
    """組出「開標注器複核第 index 筆」的完整命令（materialize raw + banner）。"""
    import annotate_common as common

    raw = materialize_raw(c, Path("data") / ".tmp" / "review_raw", cfg=cfg)
    return common.python_cmd(
        common.LABELER,
        "--raw",
        str(raw),
        "--label-dir",
        str(D.get_label_dir(cfg)),
        "--source",
        "auto",
        "--conflicts",
        str(Path(conflicts_path)),
        "--conflict-index",
        str(index),
    )
