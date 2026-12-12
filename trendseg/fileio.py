# -*- coding: utf-8 -*-
"""原子寫入與帶時間戳備份。

所有會覆寫既有檔案的地方都應改用這裡的函式：先寫同目錄的暫存檔、flush+fsync、
再 ``os.replace``。中斷時目標檔仍是最後一次成功寫入的內容，不會留下半個檔。
"""
from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "atomic_write_bytes",
    "atomic_write_text",
    "atomic_write_csv",
    "backup_with_stamp",
    "utc_stamp",
]


def utc_stamp() -> str:
    """``20261212T195500Z`` 形式的 UTC 時間戳，用於備份檔名。"""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """把 ``data`` 原子寫到 ``path``：同目錄暫存 → fsync → ``os.replace``。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_csv(df, path: Path | str, **to_csv_kwargs) -> Path:
    """``DataFrame.to_csv`` 的原子版（預設 UTF-8 with BOM）。"""
    import io

    kwargs = {"index": False, "encoding": "utf-8-sig", **to_csv_kwargs}
    buf = io.StringIO()
    df.to_csv(buf, **kwargs)
    # to_csv 的 encoding 參數只對路徑生效；這裡自己編碼
    return atomic_write_bytes(path, buf.getvalue().encode("utf-8-sig"))


def backup_with_stamp(path: Path | str, *, suffix: str = ".bak", keep: int = 10) -> Path | None:
    """把現有檔複製成 ``<name>.<UTC stamp><suffix>``，保留最近 ``keep`` 份。

    檔案不存在時回 ``None``（不視為錯誤）。回傳新備份的路徑。
    """
    p = Path(path)
    if not p.exists():
        return None
    dest = p.with_name(f"{p.name}.{utc_stamp()}{suffix}")
    shutil.copy2(p, dest)
    if keep and keep > 0:
        olds = sorted(
            (q for q in p.parent.glob(f"{p.name}.*{suffix}") if q.exists()),
            key=lambda q: q.stat().st_mtime,
        )
        for q in olds[:-keep]:
            try:
                q.unlink()
            except OSError:
                pass
    return dest
