"""標注資料結構、驗證與逐日展開。

本模組是 `labeling_spec.md` 的程式實作，是所有工具共用的契約：
  - CSV schema 的唯一格式
  - 驗證規則（error / warn）
  - 段標注 → 逐日標籤 的展開（訓練前處理）

段標注 CSV 欄位：fund,start_date,end_date,label,scale,source,note
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .dataio import cfg_get
from .fileio import atomic_write_csv, backup_with_stamp

__all__ = [
    "COLUMNS",
    "LABELS",
    "SCALES",
    "SOURCES",
    "Issue",
    "load_labels",
    "save_labels",
    "validate",
    "to_daily",
    "next_trading_day",
    "boundaries",
]

COLUMNS = ["fund", "start_date", "end_date", "label", "scale", "source", "note"]
LABELS = ("up", "down", "range")
SCALES = ("main", "sub")
SOURCES = ("model", "model_ok", "human", "human_edited", "deleted")

# 最短段只約束 up / down；range 是「沒方向」的殘餘段，長度不設限（1 日也合法）。
_DEFAULT_MIN_LEN = {"main": 10, "sub": 5}  # up/down 硬下限：< 此值 → error too_short
_DEFAULT_WARN_LEN = {"main": 20, "sub": 20}  # up/down 建議長度：< 此值 → warn short_advice


@dataclass(frozen=True)
class Issue:
    level: str  # "error" | "warn"
    code: str
    msg: str
    row: int | None = None

    @property
    def is_error(self) -> bool:
        return self.level == "error"

    def __str__(self) -> str:
        tail = f" (row {self.row})" if self.row is not None else ""
        return f"[{self.level}] {self.code}: {self.msg}{tail}"


# --------------------------------------------------------------------------- #
# 讀寫
# --------------------------------------------------------------------------- #
def load_labels(path: Path | str) -> pd.DataFrame:
    """讀取標注 CSV（日期轉 datetime，依 start_date 排序，索引重置）。"""
    p = Path(path)
    df = pd.read_csv(p, encoding="utf-8-sig", dtype=str)
    df.columns = [str(c).strip() for c in df.columns]

    for col in ("fund", "start_date", "end_date", "label", "scale"):
        if col not in df.columns:
            raise ValueError(f"{p} 缺少必要欄位 {col}（實際欄位：{list(df.columns)}）")
    for col in ("source", "note"):
        if col not in df.columns:
            df[col] = ""

    df = df[COLUMNS].copy()
    for col in ("fund", "label", "scale", "source", "note"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce").dt.normalize()
    df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce").dt.normalize()
    return df.sort_values(["start_date", "end_date"], na_position="last").reset_index(drop=True)


def save_labels(df: pd.DataFrame, path: Path | str, *, keep_backup: bool = True) -> None:
    """寫出標注 CSV（UTF-8 with BOM），原子寫入。

    先寫同目錄暫存檔再 ``os.replace``，中斷不會留下半個 CSV。``keep_backup``
    為真時，覆寫前把舊檔複製成 ``<name>.<UTC stamp>.bak``（保留最近 10 份）。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = ""
    for col in ("start_date", "end_date"):
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out[COLUMNS].fillna("")
    if keep_backup and p.exists():
        backup_with_stamp(p, suffix=".bak")
    atomic_write_csv(out, p)


# --------------------------------------------------------------------------- #
# 工具函式
# --------------------------------------------------------------------------- #
def next_trading_day(index: pd.DatetimeIndex, ts) -> pd.Timestamp | None:
    """回傳嚴格晚於 ts 的第一個交易日；沒有則回傳 None。"""
    if ts is None or pd.isna(ts):
        return None
    pos = int(np.searchsorted(index.values, np.datetime64(pd.Timestamp(ts), "ns"), side="right"))
    if pos >= len(index):
        return None
    return pd.Timestamp(index[pos])


def boundaries(df: pd.DataFrame, scale: str | None = None) -> list[pd.Timestamp]:
    """回傳所有段的起始日期。"""
    sub = df if scale is None else df[df["scale"] == scale]
    return [pd.Timestamp(ts) for ts in sub["start_date"].tolist() if not pd.isna(ts)]


def _min_len(cfg: dict, scale: str) -> int:
    return int(cfg_get(cfg, "scale", scale, "min_len", default=_DEFAULT_MIN_LEN.get(scale, 1)))


def _warn_len(cfg: dict, scale: str) -> int:
    """up/down 的建議長度（只給提示，不擋存檔）。"""
    return int(cfg_get(cfg, "scale", scale, "warn_len", default=_DEFAULT_WARN_LEN.get(scale, 20)))


def _span(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> int:
    if start > end:
        return 0
    return int((index <= end).sum() - (index < start).sum())


# --------------------------------------------------------------------------- #
# 驗證
# --------------------------------------------------------------------------- #
def validate(
    df: pd.DataFrame,
    nav_index: pd.DatetimeIndex,
    cfg: dict | None = None,
    nav: pd.Series | None = None,
) -> list[Issue]:
    """驗證一批標注是否符合 `labeling_spec.md` 第 4 節。

    Parameters
    ----------
    df         `load_labels` 的回傳值（單一基金）。
    nav_index  該基金淨值的交易日索引（遞增）。
    cfg        `config.toml` 載入後的 dict，可為 None。
    nav        可選，該基金的 NAV Series（index=交易日）。提供時會做端點一致性檢查。
    """
    cfg = cfg or {}
    issues: list[Issue] = []
    range_tol = float(cfg_get(cfg, "labeling", "range_tol_log", default=0.05))
    max_per_year = int(cfg_get(cfg, "labeling", "max_segments_per_year", default=12))

    idx = pd.DatetimeIndex(nav_index)
    n_days = len(idx)
    valid_days = set(idx)

    if len(df) == 0:
        return [Issue("error", "empty", "沒有任何標注列")]

    # ---- 逐列檢查 -------------------------------------------------------- #
    for row, rec in df.iterrows():
        label = str(rec.get("label", "")).strip()
        scale = str(rec.get("scale", "")).strip()
        source = str(rec.get("source", "")).strip()
        start, end = rec.get("start_date"), rec.get("end_date")

        if label not in LABELS:
            issues.append(Issue("error", "bad_enum", f"label={label!r} 不合法", row))
        if scale not in SCALES:
            issues.append(Issue("error", "bad_enum", f"scale={scale!r} 不合法", row))
        if source and source not in SOURCES:
            issues.append(Issue("error", "bad_enum", f"source={source!r} 不合法", row))

        if pd.isna(start) or pd.isna(end):
            issues.append(Issue("error", "bad_date", "日期無法解析", row))
            continue
        start, end = pd.Timestamp(start), pd.Timestamp(end)

        if start > end:
            issues.append(Issue("error", "reversed", f"{start.date()} > {end.date()}", row))
            continue

        for name, ts in (("start_date", start), ("end_date", end)):
            if ts not in valid_days:
                issues.append(
                    Issue("error", "bad_date", f"{name}={ts.date()} 不是該基金的交易日", row)
                )

        span = _span(idx, start, end)
        # 長度規則只套在 up / down：機器學習只吃「升」「跌」兩種走勢，
        # range 是沒有方向的殘餘段，1 日也合法，完全不檢查長度。
        if span and scale in SCALES and label in ("up", "down"):
            min_len = _min_len(cfg, scale)
            warn_len = _warn_len(cfg, scale)
            if span < min_len:
                issues.append(
                    Issue(
                        "error",
                        "too_short",
                        f"{start.date()}~{end.date()} 僅 {span} 日（< {min_len}）",
                        row,
                    )
                )
            elif span < warn_len:
                issues.append(
                    Issue(
                        "warn",
                        "short_advice",
                        f"{start.date()}~{end.date()} 僅 {span} 日（建議 ≥ {warn_len}）",
                        row,
                    )
                )

        if nav is not None and span:
            v0 = nav.get(start)
            v1 = nav.get(end)
            if v0 is not None and v1 is not None and not (pd.isna(v0) or pd.isna(v1)):
                move = float(np.log(float(v1) / float(v0)))
                if label == "up" and move <= 0:
                    issues.append(
                        Issue(
                            "error",
                            "label_endpoint",
                            f"標 up 但結束淨值低於起始（位移 {move:+.4f}）",
                            row,
                        )
                    )
                elif label == "down" and move >= 0:
                    issues.append(
                        Issue(
                            "error",
                            "label_endpoint",
                            f"標 down 但結束淨值高於起始（位移 {move:+.4f}）",
                            row,
                        )
                    )
                elif label == "range" and abs(move) > range_tol:
                    issues.append(
                        Issue("warn", "range_wide", f"標 range 但位移 {move:+.4f} > {range_tol}", row)
                    )

    # ---- 連續性（tiling） ------------------------------------------------- #
    for scale in SCALES:
        rows = df[df["scale"] == scale].sort_values("start_date")
        rows = rows.dropna(subset=["start_date", "end_date"])
        if len(rows) == 0:
            continue
        recs = list(rows.iterrows())

        for (prev_row, prev), (cur_row, cur) in zip(recs, recs[1:]):
            prev_end = pd.Timestamp(prev["end_date"])
            cur_start = pd.Timestamp(cur["start_date"])
            expected = next_trading_day(idx, prev_end)
            if expected is None or cur_start < expected:
                issues.append(
                    Issue(
                        "error",
                        "overlap",
                        f"{scale}: {cur_start.date()} 與前段（結束 {prev_end.date()}）重疊",
                        cur_row,
                    )
                )
            elif cur_start > expected:
                issues.append(
                    Issue(
                        "error",
                        "gap",
                        f"{scale}: {prev_end.date()} 與 {cur_start.date()} 之間有缺口（應接 {expected.date()}）",
                        cur_row,
                    )
                )

        if scale == "main":
            first_start = pd.Timestamp(recs[0][1]["start_date"])
            last_end = pd.Timestamp(recs[-1][1]["end_date"])
            if first_start != idx[0]:
                issues.append(
                    Issue("error", "incomplete", f"main 未從 {idx[0].date()} 開始（實際 {first_start.date()}）")
                )
            if last_end != idx[-1]:
                issues.append(
                    Issue("error", "incomplete", f"main 未到 {idx[-1].date()} 結束（實際 {last_end.date()}）")
                )

            # 統計性警告
            n_main = len(recs)
            years = max(n_days / 250.0, 1e-9)
            if n_main / years > max_per_year:
                issues.append(
                    Issue(
                        "warn",
                        "too_many",
                        f"{n_main} 段 / {years:.2f} 年 超過 {max_per_year} 段/年",
                    )
                )
            for row, rec in recs:
                span = _span(idx, pd.Timestamp(rec["start_date"]), pd.Timestamp(rec["end_date"]))
                if span > 0.5 * n_days:
                    issues.append(
                        Issue("warn", "segment_long", f"單段 {span}/{n_days} 日超過一半", row)
                    )

        prev_label = None
        for row, rec in recs:
            label = str(rec["label"]).strip()
            if prev_label is not None and label == prev_label:
                issues.append(
                    Issue("warn", "flip_flop", f"與前段同為 {label}，應考慮合併", row)
                )
            prev_label = label

    return issues


# --------------------------------------------------------------------------- #
# 逐日展開
# --------------------------------------------------------------------------- #
def to_daily(
    nav_index: pd.DatetimeIndex,
    df: pd.DataFrame,
    scale: str = "main",
) -> pd.Series:
    """把段標注展開成逐日標籤（object Series，未覆蓋處為 NaN）。"""
    idx = pd.DatetimeIndex(nav_index)
    out = pd.Series(pd.NA, index=idx, dtype="object")
    sub = df[df["scale"] == scale] if "scale" in df.columns else df
    for _, rec in sub.iterrows():
        start, end, label = rec.get("start_date"), rec.get("end_date"), rec.get("label")
        if pd.isna(start) or pd.isna(end) or not label:
            continue
        mask = (idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))
        out.loc[mask] = str(label)
    return out
