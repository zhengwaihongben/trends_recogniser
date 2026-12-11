#!/usr/bin/env python
"""A 級漏切修正計畫：把「單調段裡藏著的反向走勢」拆出來（預設 dry-run）。

對象：`scripts/gt_p1_audit.py` 分級為 A（反向位移 ≥5%、且反向至少 5 個交易日）的
`up`/`down` 段。做法：在反向段前後切兩刀，把一段拆成 2–3 段：

  [i .. a] 原本方向  |  [a+1 .. b] 反向  |  [b+1 .. j] 原本方向

- 每一刀都放在交易日上，前後段不共用端點（`validate()` 的 tiling 規則）。
- 每段用淨位移重新分類：≥+2% → `up`、≤-2% → `down`、其餘 → `range`；
  相鄰同標籤自動合併（避免 flip_flop）。
- `up`/`down` 段必須 ≥5 個交易日；湊不出合法切法就跳過（列進 plan 的 `skipped`）。
- 寫檔前用 `validate()` 重新驗證整檔，有任何 error 就不寫（整檔原子）。

用法::

    python -X utf8 scripts/gt_leak_plan.py                 # dry-run，產 docs/gt_leak_plan.json
    python -X utf8 scripts/gt_leak_plan.py --apply         # 真的寫檔（.leakbak 備份）
    python -X utf8 scripts/gt_leak_plan.py --apply --restore
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import trendseg.dataio as D  # noqa: E402
from trendseg.labeling import load_labels, validate  # noqa: E402

COLS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]
REVERSAL_MIN_DAYS = 5
REVERSAL_MIN_MOVE = 0.02
SEVERITY_A = 0.05
MIN_PIECE = 5
MOVE_TOL = 0.02


# --------------------------------------------------------------------------- #
# 幾何
# --------------------------------------------------------------------------- #
def _logv(nav: pd.DataFrame) -> np.ndarray | None:
    if "nav" not in nav.columns:
        return None
    values = pd.to_numeric(nav["nav"], errors="coerce").to_numpy(dtype=float)
    return np.log(np.where(values > 0, values, 1.0))


def _nav_series(nav: pd.DataFrame) -> pd.Series | None:
    if "nav" not in nav.columns:
        return None
    v = pd.to_numeric(nav["nav"], errors="coerce").to_numpy(dtype=float)
    return pd.Series(v, index=nav.index)


def _leak(seg: np.ndarray, label: str) -> tuple[float, int, int] | None:
    """回 `(worst, a, b)`；a/b 是 seg 內的相對位移。"""
    worst, at = 0.0, None
    for a in range(len(seg) - REVERSAL_MIN_DAYS):
        for b in range(a + REVERSAL_MIN_DAYS, len(seg)):
            move = seg[b] - seg[a]
            if label == "up" and move < -REVERSAL_MIN_MOVE and -move > worst:
                worst, at = -move, (a, b)
            elif label == "down" and move > REVERSAL_MIN_MOVE and move > worst:
                worst, at = move, (a, b)
    if at is None or worst < SEVERITY_A:
        return None
    return worst, at[0], at[1]


def _label_of(logv: np.ndarray, s: int, e: int) -> tuple[str, float]:
    move = float(logv[e] - logv[s])
    if move >= MOVE_TOL:
        return "up", move
    if move <= -MOVE_TOL:
        return "down", move
    return "range", move


def _merge_same(
    pieces: list[tuple[int, int, str, float]], logv: np.ndarray
) -> list[tuple[int, int, str, float]]:
    """合併相鄰同標籤；合併後**重新分类**（合併段淨位移可能換方向），直到穩定。"""
    spans: list[list[int]] = []
    for s, e, _label, _move in pieces:
        spans.append([s, e])
        while len(spans) >= 2:
            lb0, _ = _label_of(logv, spans[-2][0], spans[-2][1])
            lb1, _ = _label_of(logv, spans[-1][0], spans[-1][1])
            if lb0 != lb1:
                break
            spans[-2][1] = spans[-1][1]
            spans.pop()
    return [(s, e, *_label_of(logv, s, e)) for s, e in spans]


def _try(mode: str, i: int, j: int, a: int, b: int, logv: np.ndarray) -> dict | None:
    """嘗試一種切法；回 `{mode, pieces, span_ok}`，不合法回 None 並附 reason。"""
    if mode == "three":
        windows = [(i, a), (a + 1, b), (b + 1, j)]
    elif mode == "two_left":
        windows = [(i, b), (b + 1, j)]
    else:  # two_right
        windows = [(i, a), (a + 1, j)]
    windows = [(s, e) for s, e in windows if s <= e]
    pieces = []
    for s, e in windows:
        label, move = _label_of(logv, s, e)
        pieces.append((s, e, label, move))
    pieces = _merge_same(pieces, logv)
    if len(pieces) < 2:
        return {"skip": "合併後仍是單段"}
    for s, e, label, _move in pieces:
        span = e - s + 1
        if label in ("up", "down") and span < MIN_PIECE:
            return {"skip": f"{label} 段只有 {span} 日（<{MIN_PIECE}）"}
    return {"mode": mode, "pieces": pieces}


def _fix_candidate(i: int, j: int, a: int, b: int, logv: np.ndarray) -> tuple[dict | None, str]:
    reasons = []
    for mode in ("three", "two_left", "two_right"):
        got = _try(mode, i, j, a, b, logv)
        if got is None:
            continue
        if "skip" in got:
            reasons.append(f"{mode}: {got['skip']}")
            continue
        return got, ""
    return None, "；".join(reasons) or "無合法切法"


# --------------------------------------------------------------------------- #
# 讀寫
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    text = path.read_bytes().decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise ValueError(f"{path} 空檔")
    return [c.strip() for c in rows[0]], rows[1:]


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(header)
    w.writerows(rows)
    path.write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))


def plan_file(entry, cfg) -> dict:
    df = load_labels(entry.path)
    nav = D.load_window_nav(entry.fund, entry.start, entry.end, cfg)
    logv = _logv(nav)
    idx = nav.index
    header, rows = read_csv(entry.path)
    col = {c: header.index(c) for c in COLS}

    edits, skipped = [], []
    for pos, rec in enumerate(df.itertuples(index=False)):
        label = str(getattr(rec, "label", ""))
        if label not in ("up", "down"):
            continue
        try:
            i = int(idx.searchsorted(pd.Timestamp(getattr(rec, "start_date")), side="left"))
            j = int(idx.searchsorted(pd.Timestamp(getattr(rec, "end_date")), side="right")) - 1
        except Exception:  # noqa: BLE001 - 壞列交給 validate
            continue
        if not (0 <= i < j < len(logv)):
            continue
        leak = _leak(logv[i : j + 1], label)
        if leak is None:
            continue
        _worst, ra, rb = leak
        got, reason = _fix_candidate(i, j, i + ra, i + rb, logv)
        original = {
            "row": pos + 2,
            "label": label,
            "start": str(pd.Timestamp(idx[i]).date()),
            "end": str(pd.Timestamp(idx[j]).date()),
            "internal_days": int(j - i + 1),
            "reversal_pct": round(_worst * 100.0, 2),
            "reversal_days": int(rb - ra),
        }
        if got is None:
            skipped.append({**original, "reason": reason})
            continue
        edits.append(
            {
                "pos": pos,
                **original,
                "mode": got["mode"],
                "pieces": [
                    {
                        "start": str(pd.Timestamp(idx[s]).date()),
                        "end": str(pd.Timestamp(idx[e]).date()),
                        "label": lb,
                        "span": int(e - s + 1),
                        "move_pct": round(_m * 100.0, 2),
                    }
                    for s, e, lb, _m in got["pieces"]
                ],
            }
        )
    return {
        "path": str(entry.path),
        "fund": entry.fund,
        "window": f"{entry.start}_{entry.end}",
        "rows": rows,
        "header": header,
        "col": col,
        "edits": edits,
        "skipped": skipped,
        "logv": logv,
        "nav": _nav_series(nav),
        "idx": idx,
    }


def _new_rows(f: dict) -> list[list[str]]:
    rows = [list(r) for r in f["rows"]]
    col = f["col"]
    for edit in sorted(f["edits"], key=lambda e: -e["pos"]):
        pos = edit["pos"]
        old = rows[pos]
        pieces = []
        for p in edit["pieces"]:
            piece = list(old)
            piece[col["start_date"]] = p["start"]
            piece[col["end_date"]] = p["end"]
            piece[col["label"]] = p["label"]
            pieces.append(piece)
        rows[pos : pos + 1] = pieces
    return _merge_adjacent(rows, col, f.get("logv"), f.get("idx"))


def _merge_adjacent(rows: list[list[str]], col: dict, logv, idx) -> list[list[str]]:
    """同 scale、同標籤的相鄰列合併；`range` 只在合併後位移 ≤5% 時才併。

    up/up、down/down 直接合併（把切分造成的新 flip_flop 收掉）；range/range 合併會
    放大 `range_wide`，所以先看合併後位移。
    """
    out: list[list[str]] = []
    for r in rows:
        if out and out[-1][col["scale"]].strip() == r[col["scale"]].strip():
            label = out[-1][col["label"]].strip()
            if label == r[col["label"]].strip() and label in ("up", "down"):
                out[-1][col["end_date"]] = r[col["end_date"]]
                continue
            if label == r[col["label"]].strip() == "range" and logv is not None:
                s = int(idx.searchsorted(pd.Timestamp(out[-1][col["start_date"]]), side="left"))
                e = int(idx.searchsorted(pd.Timestamp(r[col["end_date"]]), side="right")) - 1
                if 0 <= s < e < len(logv) and abs(float(logv[e] - logv[s])) <= 0.05:
                    out[-1][col["end_date"]] = r[col["end_date"]]
                    continue
        out.append(list(r))
    return out


def apply_one(f: dict, dry: bool) -> dict:
    if not f["edits"]:
        return {**{k: f[k] for k in ("path", "fund", "window")}, "applied": 0, "written": False}
    rows = _new_rows(f)

    # 整檔重驗：任何 error 就不寫
    csv_text = "fund,start_date,end_date,label,scale,source,note\n" + "\n".join(
        ",".join(r) for r in rows
    )
    import tempfile

    tmp = REPO_ROOT / "data" / ".tmp" / "_leak_plan_check.csv"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(b"\xef\xbb\xbf" + csv_text.encode("utf-8"))
    try:
        df_new = load_labels(tmp)
        issues = validate(df_new, f["idx"], D.load_config(), nav=f.get("nav"))
    finally:
        tmp.unlink(missing_ok=True)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        return {
            "path": f["path"],
            "fund": f["fund"],
            "window": f["window"],
            "applied": 0,
            "written": False,
            "error": f"{len(errors)} 個 validate error，未寫檔",
            "first_error": errors[0].msg,
        }

    written = False
    if not dry:
        path = Path(f["path"])
        bak = path.with_suffix(path.suffix + ".leakbak")
        if not bak.exists():
            shutil.copy2(path, bak)
        write_csv(path, f["header"], rows)
        written = True
    return {
        "path": f["path"],
        "fund": f["fund"],
        "window": f["window"],
        "applied": len(f["edits"]),
        "written": written,
        "before_rows": len(f["rows"]),
        "after_rows": len(rows),
        "edits": f["edits"],
        "skipped": f["skipped"],
    }


def restore() -> int:
    n = 0
    for bak in sorted((REPO_ROOT / "data" / "labelled").rglob("*.csv.leakbak")):
        target = Path(str(bak)[: -len(".leakbak")])
        if target.exists():
            shutil.copy2(bak, target)
            n += 1
    print(f"已還原 {n} 檔（.leakbak → 原檔）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="A 級漏切拆分計畫（預設 dry-run）")
    ap.add_argument("--apply", action="store_true", help="真的寫檔")
    ap.add_argument("--restore", action="store_true", help="用 .leakbak 還原")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "gt_leak_plan.json"))
    args = ap.parse_args()
    if args.restore:
        return restore()

    cfg = D.load_config()
    entries = D.list_label_entries(cfg)
    files = []
    n_cand = n_planned = n_skip = 0
    for entry in entries:
        try:
            f = plan_file(entry, cfg)
        except FileNotFoundError:
            continue
        if not f["edits"] and not f["skipped"]:
            continue
        n_cand += len(f["edits"]) + len(f["skipped"])
        n_planned += len(f["edits"])
        n_skip += len(f["skipped"])
        files.append(f)

    results = [apply_one(f, dry=not args.apply) for f in files]
    payload = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "rule": "A 級漏切（反向 ≥5% 且 ≥5 交易日）→ 拆 2–3 段，每段 ≥5 交易日、相鄰同標籤合併",
        "thresholds": {"severity_a_move": SEVERITY_A, "min_piece_days": MIN_PIECE},
        "totals": {
            "files": len(files),
            "candidates": n_cand,
            "planned": n_planned,
            "skipped": n_skip,
            "written": sum(1 for r in results if r.get("written")),
            "errors": [r for r in results if r.get("error")],
        },
        "files": [
            {k: r[k] for k in ("path", "fund", "window", "applied", "written")} | {
                "before_rows": r.get("before_rows"),
                "after_rows": r.get("after_rows"),
                "edits": r.get("edits", []),
                "skipped": r.get("skipped", []),
            }
            for r in results
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    modes = Counter(e["mode"] for r in results for e in r.get("edits", []))
    print(
        f"{'已套用' if args.apply else 'DRY-RUN'}：候選 {n_cand}｜可修 {n_planned}｜跳過 {n_skip}"
        f"｜寫檔 {payload['totals']['written']} 檔"
    )
    print(f"切法分佈：{dict(modes)}")
    for r in [r for r in results if r.get("error")][:5]:
        print(f"  [error] {Path(r['path']).name}: {r['first_error']}")
    print(f"計畫 → {out.relative_to(REPO_ROOT)}")
    return 1 if payload["totals"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
