"""環境前置處理：修正 conda env 的 BLAS DLL 搜尋路徑。

背景
----
本機 conda env `machine_learning` 的 numpy 2.5.4 **沒有自帶 `numpy.libs`**，
BLAS 改由 `<env>\\Library\\bin\\libblas.dll` 延遲載入。若沒有 `conda activate`
就用絕對路徑 `python.exe` 執行，任何 `np.dot` / `@`（包含 matplotlib 內部）
會讓行程直接消失、沒有任何 Python traceback，exit code `0xC06D007F`。

在任何 numpy 匯入之前呼叫 `bootstrap_env_dlls()` 即可恢復正常。
`trendseg/__init__.py` 與 `tools/labeler.py` 都已自動呼叫，是幂等的。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["bootstrap_env_dlls"]


def bootstrap_env_dlls() -> bool:
    """把 `<sys.base_prefix>\\Library\\bin` 加入 DLL 搜尋路徑。

    Returns:
        True 表示找到並加入了該目錄；False 表示非 Windows 或目錄不存在。
    """
    if os.name != "nt":
        return False

    lib_dir = Path(sys.base_prefix) / "Library" / "bin"
    if not lib_dir.is_dir():
        return False

    dotted = str(lib_dir)
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep) if current else []
    if dotted not in parts:
        os.environ["PATH"] = dotted + os.pathsep + current

    add = getattr(os, "add_dll_directory", None)
    if add is not None:
        try:
            add(dotted)
        except OSError:
            pass
    return True
