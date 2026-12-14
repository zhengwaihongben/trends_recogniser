#!/usr/bin/env python
"""GT 上限抽樣：盲標一批窗口，再算「人工 vs 人工」的段界 F1（天花板）。

動機：`docs/gt_p1_audit.md` 的 660 段漏切說明「語意級」上限存在，但上限在哪裡沒有
數字。本工具抽 N 窗，把 NAV 另存成盲標檔（不含任何既有標注），由使用者用
`tools/labeler.py --raw … --source blank --label-dir data/gt_ceiling/labels` 重新
標一次，再跟 `data/labelled/` 的真 GT 比較。

安全設計：盲標標注一律寫到 `data/gt_ceiling/labels/`（--label-dir 覆寫），**永遠
不會碰到 `data/labelled/` 的真 GT**，因此不需要備份/還原步驟。

用法：
    python scripts/gt_ceiling.py sample        # 抽 30 窗 → data/gt_ceiling/inbox + manifest
    python scripts/gt_ceiling.py list          # 看每窗的盲標進度
    python scripts/gt_ceiling.py launch        # 逐窗開 labeler，標完一窗再開下一窗
    python scripts/gt_ceiling.py score         # 算 F1 天花板 → docs/gt_ceiling_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trendseg import assets, dataio  # noqa: E402
from trendseg.labeling import load_labels  # noqa: E402

CEILING_DIR = ROOT / "data" / "gt_ceiling"
INBOX_DIR = CEILING_DIR / "inbox"
LABELS_DIR = CEILING_DIR / "labels"
MANIFEST = CEILING_DIR / "manifest.json"
AI_LABELS_DIR = CEILING_DIR / "ai_labels"
RESULTS = ROOT / "docs" / "gt_ceiling_results.json"
LABELER = ROOT / "tools" / "labeler.py"

N_PER_CLASS = 10
MIN_DAYS = 60
SEED = "gt-ceiling-2026-12"


def _stable_key(entry) -> str:
    raw = f"{SEED}|{entry.fund}|{entry.start}|{entry.end}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _label_path(entry) -> Path:
    return Path(entry.path)


def cmd_sample(args) -> int:
    cfg = dataio.load_config()
    entries = dataio.list_label_entries(cfg)
    excluded: set[tuple[str, str, str]] = set()
    if getattr(args, "exclude", None):
        prev = json.loads(Path(args.exclude).read_text(encoding="utf-8"))
        for w in prev["windows"]:
            excluded.add((w["fund"], str(w["start"]), str(w["end"])))
    buckets: dict[str, list[tuple[str, object]]] = {"index": [], "stock": [], "fund": []}
    skipped = 0
    for e in entries:
        if (e.fund, str(e.start), str(e.end)) in excluded:
            continue
        try:
            nav = dataio.load_window_nav(e.fund, e.start, e.end, cfg)
        except Exception:  # noqa: BLE001
            skipped += 1
            continue
        if len(nav) < MIN_DAYS:
            skipped += 1
            continue
        try:
            cls = assets.asset_class(e.fund, cfg)
        except Exception:  # noqa: BLE001
            cls = "fund"
        cls = cls if cls in buckets else "fund"
        if getattr(args, "asset", None) and cls != args.asset:
            continue
        buckets[cls].append((_stable_key(e), e))

    n_per_class = int(getattr(args, "n", N_PER_CLASS))
    picked = []
    for cls, items in buckets.items():
        items.sort(key=lambda kv: kv[0])
        n = min(n_per_class, len(items))
        picked.extend((cls, e) for _, e in items[:n])
    picked.sort(key=lambda ce: (ce[0], ce[1].fund, str(ce[1].start)))

    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    labels_dir = Path(getattr(args, "labels_dir", None) or LABELS_DIR).resolve()
    labels_dir.mkdir(parents=True, exist_ok=True)
    inbox = Path(getattr(args, "inbox_dir", None) or INBOX_DIR).resolve()
    inbox.mkdir(parents=True, exist_ok=True)
    manifest = []
    for cls, e in picked:
        nav = dataio.load_window_nav(e.fund, e.start, e.end, cfg)
        name = f"{e.fund}_{e.start.strftime('%Y%m%d')}_{e.end.strftime('%Y%m%d')}.csv"
        blind = inbox / name
        out = nav[["nav"]].copy()
        out.index.name = "Date"
        out.reset_index().to_csv(blind, index=False, encoding="utf-8-sig")
        gt = load_labels(_label_path(e))
        manifest.append(
            {
                "fund": e.fund,
                "asset": cls,
                "start": str(e.start),
                "end": str(e.end),
                "days": len(nav),
                "gt_segments": int(len(gt)),
                "gt_label_file": str(Path(e.path).relative_to(ROOT)),
                "blind_nav_file": str(blind.relative_to(ROOT)),
                "label_dir": str(labels_dir.relative_to(ROOT)),
            }
        )
    out_manifest = Path(getattr(args, "out_manifest", None) or MANIFEST)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(
        json.dumps({"seed": SEED, "windows": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    counts = {c: sum(1 for w in manifest if w["asset"] == c) for c in buckets}
    print(f"抽樣 {len(manifest)} 窗（{counts}），跳過 {skipped} 窗（<{MIN_DAYS} 日或讀不到）")
    print(f"盲標檔：{inbox.relative_to(ROOT)}；標注輸出：{labels_dir.relative_to(ROOT)}")
    return 0


def _load_manifest(path=None) -> dict:
    p = Path(path) if path else MANIFEST
    if not p.exists():
        raise SystemExit(f"找不到 {p}，先跑 sample")
    return json.loads(p.read_text(encoding="utf-8"))


def _done(window: dict, labels_dir: Path = LABELS_DIR) -> bool:
    blind = Path(window["blind_nav_file"])
    return (Path(labels_dir) / blind.name).exists()


def _filter(windows, asset: str | None):
    return [w for w in windows if not asset or w["asset"] == asset]


def cmd_list(args) -> int:
    data = _load_manifest(getattr(args, "manifest", None))
    windows = _filter(data["windows"], getattr(args, "asset", None))
    labels_dir = Path(getattr(args, "labels_dir", None) or LABELS_DIR)
    done = 0
    for w in windows:
        mark = "✓" if _done(w, labels_dir) else "·"
        done += _done(w, labels_dir)
        print(
            f"{mark} {w['asset']:<5} {w['fund']:<10} {w['start']}→{w['end']} "
            f"{w['days']:>4}日 GT {w['gt_segments']:>2}段"
        )
    print(f"進度：{done}/{len(windows)}")
    return 0


def cmd_launch(args) -> int:
    data = _load_manifest(getattr(args, "manifest", None))
    windows = _filter(data["windows"], getattr(args, "asset", None))
    labels_dir = Path(getattr(args, "labels_dir", None) or LABELS_DIR)
    labels_dir.mkdir(parents=True, exist_ok=True)
    pending = [w for w in windows if not _done(w, labels_dir)]
    if not pending:
        print("全部窗已標完，跑 score")
        return 0
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    lib = Path(sys.executable).parents[1] / "Library" / "bin"
    if lib.exists():
        env["PATH"] = str(lib) + os.pathsep + env.get("PATH", "")
    for i, w in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {w['asset']} {w['fund']} {w['start']}→{w['end']}")
        rc = subprocess.call(
            [
                sys.executable,
                "-X",
                "utf8",
                str(LABELER),
                "--raw",
                str(ROOT / w["blind_nav_file"]),
                "--source",
                "blank",
                "--label-dir",
                str(labels_dir),
            ],
            cwd=str(ROOT),
            env=env,
        )
        if rc != 0:
            print(f"labeler 回傳 {rc}，中止", file=sys.stderr)
            return rc
        if not _done(w, labels_dir):
            print("這一窗沒存檔（Ctrl+E 才算完成），中止。", file=sys.stderr)
            return 1
    print("全部完成，跑 score")
    return 0


def _segments_from_labels(df, index: pd.DatetimeIndex) -> list[tuple[int, int, str]]:
    """7 欄標注 → [(start_pos, end_pos_inclusive, label)]，只取 main scale。"""
    pos = {ts.normalize(): i for i, ts in enumerate(index)}
    segs = []
    for row in df.itertuples(index=False):
        scale = str(getattr(row, "scale", "main")).strip().lower()
        if scale not in ("main", ""):
            continue
        a = pd.Timestamp(row.start_date).normalize()
        b = pd.Timestamp(row.end_date).normalize()
        if a not in pos or b not in pos:
            continue
        segs.append((pos[a], pos[b], str(row.label).strip().lower()))
    segs.sort()
    return segs


def _boundaries(segs: list[tuple[int, int, str]]) -> list[int]:
    return [s for s, _e, _l in segs[1:]] if segs else []


def _match(gt: list[int], pred: list[int], tol: int) -> int:
    """單調配對：兩組已排序的切點，最多相差 tol 個交易日，最大化配對數。"""
    n, m = len(gt), len(pred)
    if n == 0 or m == 0:
        return 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best = max(dp[i + 1][j], dp[i][j + 1])
            if abs(gt[i] - pred[j]) <= tol:
                best = max(best, 1 + dp[i + 1][j + 1])
            dp[i][j] = best
    return dp[0][0]


def _day_labels(segs: list[tuple[int, int, str]], n: int) -> list[str]:
    arr = ["unknown"] * n
    for s, e, lab in segs:
        for i in range(max(0, s), min(n, e + 1)):
            arr[i] = lab
    return arr


def _score_window(window: dict, tol_list, labels_dir: Path = LABELS_DIR) -> dict:
    cfg = dataio.load_config()
    fund, start, end = window["fund"], window["start"], window["end"]
    nav = dataio.load_window_nav(fund, start, end, cfg)
    index = pd.DatetimeIndex(pd.to_datetime(nav.index))
    gt_df = load_labels(ROOT / window["gt_label_file"])
    blind_name = Path(window["blind_nav_file"]).name
    user_path = labels_dir / blind_name
    user_df = load_labels(user_path)
    gt_segs = _segments_from_labels(gt_df, index)
    user_segs = _segments_from_labels(user_df, index)
    gt_b, user_b = _boundaries(gt_segs), _boundaries(user_segs)
    out = {
        "fund": fund,
        "asset": window["asset"],
        "start": start,
        "end": end,
        "days": len(index),
        "gt_segments": len(gt_segs),
        "user_segments": len(user_segs),
        "count_ratio": (len(user_segs) / len(gt_segs)) if gt_segs else None,
        "boundaries": {},
    }
    for tol in tol_list:
        k = _match(gt_b, user_b, tol)
        p = k / len(user_b) if user_b else 0.0
        r = k / len(gt_b) if gt_b else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        out["boundaries"][str(tol)] = {"matched": k, "precision": p, "recall": r, "f1": f1}
    if gt_b and user_b:
        out["boundary_mae"] = sum(
            abs(gt_b[min(range(len(gt_b)), key=lambda i: abs(gt_b[i] - u))] - u) for u in user_b
        ) / len(user_b)
    g = _day_labels(gt_segs, len(index))
    u = _day_labels(user_segs, len(index))
    both = [(a, b) for a, b in zip(g, u) if a != "unknown" and b != "unknown"]
    out["day_agreement"] = (sum(1 for a, b in both if a == b) / len(both)) if both else None
    return out


def cmd_score(args) -> int:
    data = _load_manifest(getattr(args, "manifest", None))
    windows = data["windows"]
    labels_dir = Path(args.labels_dir)
    out_path = Path(args.out)
    done = [w for w in windows if _done(w, labels_dir)]
    missing = len(windows) - len(done)
    if missing:
        print(f"還有 {missing} 窗沒標完（跑 launch），只計已完成的 {len(done)} 窗")
    tol_list = [0, 1, 2, 3, 5]
    rows = [_score_window(w, tol_list, labels_dir) for w in done]
    if not rows:
        print("沒有可計分的窗", file=sys.stderr)
        return 1

    def macro(tol):
        vals = [r["boundaries"][str(tol)]["f1"] for r in rows]
        return sum(vals) / len(vals) if vals else 0.0

    summary = {
        "n_windows": len(rows),
        "by_asset": {},
        "boundary_f1_macro": {str(t): round(macro(t), 4) for t in tol_list},
        "median_day_agreement": (
            float(pd.Series([r["day_agreement"] for r in rows if r["day_agreement"] is not None]).median())
        ),
        "mean_count_ratio": float(
            pd.Series([r["count_ratio"] for r in rows if r["count_ratio"] is not None]).mean()
        ),
        "windows": rows,
    }
    for cls in ("index", "stock", "fund"):
        sub = [r for r in rows if r["asset"] == cls]
        if sub:
            summary["by_asset"][cls] = {
                "n": len(sub),
                "boundary_f1_macro": {
                    str(t): round(sum(r["boundaries"][str(t)]["f1"] for r in sub) / len(sub), 4)
                    for t in tol_list
                },
                "mean_count_ratio": float(
                    pd.Series([r["count_ratio"] for r in sub if r["count_ratio"] is not None]).mean()
                ),
            }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, ensure_ascii=False, indent=2))
    print(f"逐窗明細寫入 {out_path.relative_to(ROOT) if out_path.is_absolute() and ROOT in out_path.parents else out_path}")
    return 0


def _pair_metrics(window: dict, dir_a: Path, dir_b: Path, tol_list) -> dict | None:
    name = Path(window["blind_nav_file"]).name
    pa, pb = Path(dir_a) / name, Path(dir_b) / name
    if not pa.exists() or not pb.exists():
        return None
    cfg = dataio.load_config()
    nav = dataio.load_window_nav(window["fund"], window["start"], window["end"], cfg)
    index = pd.DatetimeIndex(pd.to_datetime(nav.index))
    segs_a = _segments_from_labels(load_labels(pa), index)
    segs_b = _segments_from_labels(load_labels(pb), index)
    ba, bb = _boundaries(segs_a), _boundaries(segs_b)
    out = {"fund": window["fund"], "asset": window["asset"], "a_segments": len(segs_a), "b_segments": len(segs_b)}
    for tol in tol_list:
        k = _match(ba, bb, tol)
        p = k / len(bb) if bb else 0.0
        r = k / len(ba) if ba else 0.0
        out[f"f1@{tol}"] = 2 * p * r / (p + r) if (p + r) else 0.0
    la, lb = _day_labels(segs_a, len(index)), _day_labels(segs_b, len(index))
    both = [(x, y) for x, y in zip(la, lb) if x != "unknown" and y != "unknown"]
    out["day_agreement"] = sum(1 for x, y in both if x == y) / len(both) if both else None
    return out


def cmd_compare(args) -> int:
    data = _load_manifest(getattr(args, "manifest", None))
    dir_a, dir_b = Path(args.a), Path(args.b)
    tol_list = [0, 1, 2, 3, 5]
    rows = [r for r in (_pair_metrics(w, dir_a, dir_b, tol_list) for w in data["windows"]) if r]
    if not rows:
        print("兩個目錄沒有共同的窗", file=sys.stderr)
        return 1
    summary = {
        "a": str(dir_a),
        "b": str(dir_b),
        "n_windows": len(rows),
        "boundary_f1_macro": {
            str(t): round(float(pd.Series([r[f"f1@{t}"] for r in rows]).mean()), 4) for t in tol_list
        },
        "median_day_agreement": float(pd.Series([r["day_agreement"] for r in rows]).median()),
        "windows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, ensure_ascii=False, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"寫入 {out_path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GT 上限抽樣（盲標 → 段界 F1 天花板）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="抽 N 窗並寫盲標檔")
    p_sample = sub.choices["sample"]
    p_sample.add_argument("--n", type=int, default=N_PER_CLASS, help="每類抽幾窗（預設 10）")
    p_sample.add_argument("--asset", choices=["index", "stock", "fund"], help="只抽某類資產")
    p_sample.add_argument("--exclude", default="", help="排除某個 manifest 已有的 (fund,start,end)")
    p_sample.add_argument("--out-manifest", default=str(MANIFEST), help="manifest 輸出路徑")
    p_sample.add_argument("--inbox-dir", default=str(INBOX_DIR), help="盲標檔輸出目錄")
    p_sample.add_argument("--labels-dir", default=str(LABELS_DIR), help="記錄在 manifest 的標注目錄")
    p_list = sub.add_parser("list", help="列出進度")
    p_list.add_argument("--asset", choices=["index", "stock", "fund"], help="只看某類資產")
    p_list.add_argument("--manifest", default=str(MANIFEST), help="manifest 路徑")
    p_list.add_argument("--labels-dir", default=str(LABELS_DIR), help="標注目錄")
    p_launch = sub.add_parser("launch", help="逐窗開 labeler 盲標")
    p_launch.add_argument("--asset", choices=["index", "stock", "fund"], help="只開某類資產")
    p_launch.add_argument("--manifest", default=str(MANIFEST), help="manifest 路徑")
    p_launch.add_argument("--labels-dir", default=str(LABELS_DIR), help="標注輸出目錄")
    p_score = sub.add_parser("score", help="算天花板（預設 vs GT）並寫 JSON")
    p_score.add_argument("--manifest", default=str(MANIFEST), help="manifest 路徑")
    p_score.add_argument("--labels-dir", default=str(LABELS_DIR), help="要比對的標注目錄（預設使用者盲標）")
    p_score.add_argument("--out", default=str(RESULTS), help="輸出 JSON 路徑")
    p_cmp = sub.add_parser("compare", help="任兩個標注目錄的段界一致性（例如 你 vs AI）")
    p_cmp.add_argument("--manifest", default=str(MANIFEST), help="manifest 路徑")
    p_cmp.add_argument("--a", default=str(LABELS_DIR), help="目錄 A")
    p_cmp.add_argument("--b", default=str(AI_LABELS_DIR), help="目錄 B")
    p_cmp.add_argument("--out", default="", help="輸出 JSON 路徑（可省略）")
    args = ap.parse_args(argv)
    return {
        "sample": cmd_sample,
        "list": cmd_list,
        "launch": cmd_launch,
        "score": cmd_score,
        "compare": cmd_compare,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

