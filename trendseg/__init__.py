"""trendseg — 基金淨值趨勢分段專案。

模組：
    dataio    讀取基金淨值 CSV、列舉可用基金、載入 config.toml
    labeling  標注 schema、驗證、逐日展開
    prelabel  預標器（HMM + 變點偵測 + 規則集成）
"""

from ._env import bootstrap_env_dlls

# 必須早於任何 numpy / pandas 匯入，否則 np.dot 會讓行程無聲消失
# （詳見 trendseg/_env.py 的說明）。
bootstrap_env_dlls()

from .dataio import (  # noqa: E402
    load_config,
    list_funds,
    load_nav,
    load_window_nav,
    DEFAULT_OUTPUT_DIR,
)
from .labeling import (
    Issue,
    COLUMNS,
    LABELS,
    SCALES,
    SOURCES,
    load_labels,
    save_labels,
    validate,
    to_daily,
    next_trading_day,
)
from .prelabel import prelabel

__all__ = [
    "load_config",
    "list_funds",
    "load_nav",
    "DEFAULT_OUTPUT_DIR",
    "Issue",
    "COLUMNS",
    "LABELS",
    "SCALES",
    "SOURCES",
    "load_labels",
    "save_labels",
    "validate",
    "to_daily",
    "next_trading_day",
    "prelabel",
    "bootstrap_env_dlls",
]
