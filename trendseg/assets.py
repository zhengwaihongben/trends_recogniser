"""資產類別判定：指數 / 個股 / 基金。

為什麼要有這一層
----------------
`data/labelled` 裡的標的混了三種東西：陸股指數（`SH000001`）、個股
（`600519`、`AAPL`）、場外基金（`000001`、`161725`）。舊的
`baseline.stage0_split()` 只分「指數 / 非指數」，個股因此被丟進基金池，
md5 排序後全部落進 train——`docs/stage1_results.json` 的 test 8 檔裡只有
`600028` 一檔個股，等於從來沒有量測過個股表現。

判定規則（**只看代碼形狀與設定檔，不看資料內容**）
--------------------------------------------------
切分必須決定性：同一份標注在兩台機器上要切出同一組 train/test，所以這裡
不讀 NAV、不看檔名日期、不看快取目錄。

1. `[assets].stocks`（`config.toml`）列出的代碼 → ``stock``。
   A 股 6 位數代碼無法從形狀分辨個股與場外基金（`600519` 是貴州茅台，
   `000001` 是華夏成長），只能明列。
2. ``SH`` / ``SZ`` / ``BJ`` + 6 位數 → ``index``。
3. 1–6 個英文字母（可帶 `US.` 前綴）→ ``stock``（美股個股與海外 ETF 都是
   交易所價格序列，一起歸此類）。
4. 其餘（含 6 位數未列入 `stocks` 者、`<code>.csv` 之類）→ ``fund``。
   場內 ETF/LOF 也留在 ``fund``：它們是基金家族的淨值/價格序列，混進
   「個股」會讓分池指標失去意義。

類別順序固定為 `ASSET_CLASSES = ("index", "stock", "fund")`，切分與報表
都依這個順序走，輸出才會穩定。
"""

from __future__ import annotations

import re

from .dataio import cfg_get

__all__ = [
    "ASSET_CLASSES",
    "DEFAULT_STOCK_CODES",
    "asset_class",
    "classify",
    "group_codes",
    "stock_codes",
]

#: 固定順序；切分配額與報表欄位都照這個順序。
ASSET_CLASSES = ("index", "stock", "fund")

#: `[assets].stocks` 缺鍵時的後備清單：目前語料裡已確認的 A 股個股。
DEFAULT_STOCK_CODES = (
    "002415",
    "002910",
    "600028",
    "600276",
    "600519",
    "601088",
    "601899",
)

_INDEX_RE = re.compile(r"^(?:SH|SZ|BJ)\d{6}$")
_TICKER_RE = re.compile(r"^(?:US\.)?[A-Z]{1,6}$")
_MARKET_6_RE = re.compile(r"^(?:SH|SZ|BJ)(\d{6})$")
_SIX_RE = re.compile(r"^\d{6}$")


def _norm(code) -> str:
    """代碼正規化：去空白、轉大寫（切分與比對都用這個形式）。"""
    return str(code).strip().upper()


def _stock_key(code: str) -> str:
    """個股清單的比對鍵：`SH600519` 與 `600519` 視為同一個代碼。"""
    match = _MARKET_6_RE.match(code)
    return match.group(1) if match else code


def stock_codes(cfg: dict | None = None) -> list[str]:
    """`[assets].stocks` 的正規化清單（去重、排序）；缺鍵時回 `DEFAULT_STOCK_CODES`。"""
    raw = cfg_get(cfg, "assets", "stocks", default=None)
    if raw is None:
        raw = DEFAULT_STOCK_CODES
    keys = {_stock_key(_norm(code)) for code in raw if _norm(code)}
    return sorted(keys)


def asset_class(code, cfg: dict | None = None, *, stocks=None) -> str:
    """單一代碼的資產類別：``"index"`` / ``"stock"`` / ``"fund"``。

    Parameters
    ----------
    code
        標的代碼（`600519`、`SH600519`、`AAPL`、`US.AAPL`、`SH000001`…）。
    cfg
        config dict；只用來讀 `[assets].stocks`。
    stocks
        已解析好的個股鍵集合（`stock_codes()` 的結果）；給了就不再讀 cfg，
        讓呼叫端對整批代碼只解析一次設定檔。

    Raises
    ------
    ValueError
        代碼是空字串／None。
    """
    text = _norm(code)
    if not text:
        raise ValueError("asset_class 收到空代碼")
    keys = stock_codes(cfg) if stocks is None else stocks
    if _stock_key(text) in keys:
        return "stock"
    if _INDEX_RE.match(text):
        return "index"
    if _TICKER_RE.match(text):
        return "stock"
    return "fund"


def classify(codes, cfg: dict | None = None) -> dict[str, str]:
    """整批代碼 → ``{代碼(正規化): 類別}``（同一批只查一次設定檔）。"""
    keys = stock_codes(cfg)
    out: dict[str, str] = {}
    for code in codes:
        text = _norm(code)
        if text:
            out[text] = asset_class(text, stocks=keys)
    return out


def group_codes(codes, cfg: dict | None = None) -> dict[str, list[str]]:
    """整批代碼 → ``{類別: [代碼...]}``。

    三個類別一律存在（可能是空清單），順序照 `ASSET_CLASSES`；每組內排序，
    讓後續 md5 排序的輸入與順序無關。
    """
    groups: dict[str, list[str]] = {name: [] for name in ASSET_CLASSES}
    for code, name in classify(codes, cfg).items():
        groups[name].append(code)
    for name in ASSET_CLASSES:
        groups[name].sort()
    return groups
