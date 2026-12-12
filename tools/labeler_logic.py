"""標注工具的純邏輯層：段編輯、無空隙接合、undo。

為什麼要拆出這個模組
------------------
GUI 的硬規則「段與段首尾相接、首段起點固定、末段終點固定」如果只寫在
tkinter 的事件處理器裡，就無法用 assert 驗證，而這條規則一旦破了，
整批標注資料就作廢。這裡把規則寫成純函式：

    (segments, nav_index) -> 新 segments

每個操作最後都經過 `normalize()` 收尾，所以「無空隙、無重疊、首尾釘死」
是函式回傳值的**不變式**，而不是呼叫端的責任。GUI 只負責按鍵映射與畫圖，
測試則直接對這些函式下 assert，不需要開視窗。

設計取捨
--------
* 用 dataclass 而不是 DataFrame 當工作型別：編輯時要頻繁複製、比較、
  取單一段，DataFrame 的 index 對齊反而容易出錯；存檔時才轉回 DataFrame。
* 段長下限（min_len）不在這裡擋：標注中途必然出現短段（先切再合），
  擋住會讓使用者卡死。長度交給 `validate()` 報 error。
* 所有編輯都保留 `source` 語意（見 labeling_spec.md §3）：這是日後評估
  預標器品質的唯一訊號，不能因為「反正要存檔」而丟掉。

關於 `blank`
-----------
「空白開始」是預設狀態：畫面上只有一條走勢線，沒有任何色塊。它仍然需要
一個段才能編輯（不然連第一刀都下不了），所以記憶體裡放一個
`source="blank"` 的整段。`blank` **不是**合法的存檔值（`SOURCES` 沒有它），
因此 `to_frame()` 一律把它轉成 `human`；`from_frame()` 遇到未知 source
則回退成呼叫端給的預設值，兩邊都不會讓檔案或驗證爆掉。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Iterable, NamedTuple, Sequence

import numpy as np
import pandas as pd

from trendseg.dataio import cfg_get
from trendseg.labeling import COLUMNS, LABELS, SOURCES, Issue, validate

__all__ = [
    "MAIN",
    "HUMAN",
    "HUMAN_EDITED",
    "MODEL",
    "MODEL_OK",
    "BLANK",
    "Segment",
    "Result",
    "UndoStack",
    "as_index",
    "day_pos",
    "nearest_pos",
    "seg_days",
    "segment_at",
    "touched",
    "seed_segments",
    "seed_blank",
    "from_frame",
    "to_frame",
    "normalize",
    "check_tiling",
    "nudge_start",
    "nudge_end",
    "move_boundary",
    "split_at",
    "merge_next",
    "delete_at",
    "set_label",
    "apply_range",
    "accept_one",
    "accept_all",
    "summary_by_source",
    "effective_min_len",
    "adaptive_cfg",
    "validate_window",
    # 唯一的「完成/存檔」審核閘門
    "ReviewGate",
    "window_review_gate",
    "human_touched",
    "DECIDED_SOURCES",
    # 介面文案（純資料）：底部短句、按鈕提示、F1 說明、工具列寬度模型
    "HINT_SHORT",
    "HINT_TOOLTIP",
    "TOOLTIPS",
    "TOOLTIP_KEYS",
    "HELP_LINES",
    "tooltip_for",
    "TOOLBAR_ITEM_WIDTH",
    "TOOLBAR_ROWS",
    "TOOLBAR_CHAR_PX",
    "TOOLBAR_ITEM_PAD_PX",
    "TOOLBAR_GAP_PX",
    "TOOLBAR_MARGIN_PX",
    "toolbar_row_width_px",
    "toolbar_required_width_px",
    "toolbar_fits",
    "fit_label",
    "STATUS_FILE_LIMIT",
    "STATUS_PROGRESS_LIMIT",
    "STATUS_SOURCE_LIMIT",
]

MAIN = "main"
HUMAN = "human"
HUMAN_EDITED = "human_edited"
MODEL = "model"
MODEL_OK = "model_ok"
# 只存在於記憶體：整段未標注的空白畫布。存檔時一律轉成 HUMAN。
BLANK = "blank"

# 段上「人真的做過判斷」的痕跡。blank / model 都只是畫面預設值，
# 不能拿來證明有人看過這個窗口。
DECIDED_SOURCES = (HUMAN, HUMAN_EDITED, MODEL_OK)


@dataclass
class Segment:
    """一個主段。日期都是「該基金實際存在的交易日」（含頭含尾）。"""

    start: pd.Timestamp
    end: pd.Timestamp
    label: str = "range"
    scale: str = MAIN
    source: str = HUMAN
    note: str = ""

    def copy(self) -> "Segment":
        return replace(self)


class Result(NamedTuple):
    """編輯操作的結果：新段清單 / 是否真的有變 / 給使用者的理由。"""

    segs: list[Segment]
    changed: bool
    msg: str


# --------------------------------------------------------------------------- #
# 基本定位工具
# --------------------------------------------------------------------------- #
def as_index(nav_index) -> pd.DatetimeIndex:
    """把任何日期序列正規化成遞增、去時分秒的 DatetimeIndex。"""
    idx = pd.DatetimeIndex(pd.to_datetime(nav_index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def day_pos(index: pd.DatetimeIndex, ts) -> int:
    """ts 在交易日索引中的位置；不是交易日就回 -1。"""
    if ts is None:
        return -1
    try:
        if pd.isna(ts):
            return -1
    except (TypeError, ValueError):
        return -1
    stamp = pd.Timestamp(ts)
    if stamp.tz is not None:
        stamp = stamp.tz_localize(None)
    stamp = stamp.normalize()
    pos = int(index.searchsorted(stamp))
    if pos < len(index) and index[pos] == stamp:
        return pos
    return -1


def nearest_pos(index: pd.DatetimeIndex, ts) -> int:
    """最接近 ts 的交易日位置（滑鼠點擊用，索引為空時回 -1）。"""
    if len(index) == 0:
        return -1
    stamp = pd.Timestamp(ts)
    if stamp.tz is not None:
        stamp = stamp.tz_localize(None)
    stamp = stamp.normalize()
    pos = int(index.searchsorted(stamp))
    if pos >= len(index):
        return len(index) - 1
    if pos == 0:
        return 0
    before, after = index[pos - 1], index[pos]
    return pos - 1 if (stamp - before) <= (after - stamp) else pos


def seg_days(index: pd.DatetimeIndex, seg: Segment) -> int:
    """段長（交易日數，含頭含尾）。日期不合法時回 0。"""
    a, b = day_pos(index, seg.start), day_pos(index, seg.end)
    if a < 0 or b < 0 or b < a:
        return 0
    return b - a + 1


def segment_at(segs: Sequence[Segment], ts) -> int | None:
    """回傳包含 ts 的段索引（含頭含尾）。"""
    stamp = pd.Timestamp(ts)
    for i, seg in enumerate(segs):
        if seg.start <= stamp <= seg.end:
            return i
    return None


def touched(source: str) -> str:
    """人動過 label 或邊界後該段的新 source。

    一律變成 human_edited：規格 §3 要的是「預標器錯在哪」的訊號，
    所以即使是 model_ok 被再改一次，也該留下人為介入的痕跡。
    """
    return HUMAN_EDITED


# --------------------------------------------------------------------------- #
# 與 DataFrame 互轉
# --------------------------------------------------------------------------- #
def seed_segments(index: pd.DatetimeIndex, label: str = "range") -> list[Segment]:
    """沒有任何標注檔時的起點：一個覆蓋全部歷史的段。

    為什麼不給空清單：空白清單沒有「段」可以切分，使用者無從下手；
    先鋪一個全段，第一個動作就是 `s` 切第一刀，符合實際操作順序。
    """
    if len(index) == 0:
        return []
    return [Segment(index[0], index[-1], label=label, source=HUMAN)]


def seed_blank(index: pd.DatetimeIndex) -> list[Segment]:
    """「空白開始」的起點：一個覆蓋全窗口、source=blank 的段。

    段本身是必要的（沒有段就沒有邊界可以拖、沒有地方可以雙擊切分），
    但 `source=blank` 讓繪圖層知道「這不是使用者標的顏色」，所以不畫色塊。
    只要切過段或設過標籤，source 就會變成 human / human_edited，顏色才出現。
    """
    return seed_evenly(index, 1, label="range", source=BLANK)


def clip_to_index(segs: Iterable[Segment], index: pd.DatetimeIndex) -> list[Segment]:
    """把段夾進 index 的首尾交易日；完全落在索引外的段丟掉。

    與 `normalize()` 的差別：`normalize()` 對「日期不在索引裡」的段是整段丟棄
    （那是為了擋 candidates 用了非交易日的情況）。但換標注窗口時，既有標注的
    段常常是「跨出窗口」而不是「不存在」——例如原本 2013-12-10..2024-08-29
    的一段，窗口只取 2020–2023 時應該裁成 2020-04-10..2022-12-31，而不是消失。
    少了這一步，使用者換窗口後會看到 0 段、以為檔案被清空。
    """
    idx = as_index(index)
    if len(idx) == 0:
        return []
    first, last = idx[0], idx[-1]
    out: list[Segment] = []
    for seg in segs:
        start, end = seg.start, seg.end
        if start > end or end < first or start > last:
            continue
        if start < first:
            start = first
        if end > last:
            end = last
        pos = int(idx.searchsorted(start, side="left"))
        if pos >= len(idx):
            continue
        start = idx[pos]
        pos = int(idx.searchsorted(end, side="right")) - 1
        if pos < 0:
            continue
        end = idx[pos]
        if start > end:
            continue
        clipped = seg.copy()
        clipped.start, clipped.end = start, end
        out.append(clipped)
    out.sort(key=lambda s: (s.start, s.end))
    return out


def seed_evenly(
    index: pd.DatetimeIndex,
    n: int = 10,
    *,
    label: str = "range",
    source: str = HUMAN,
) -> list[Segment]:
    """把整段歷史均分成 n 段，當作「完全沒有種子檔」的新基金起點。

    為什麼要均分而不是像 `seed_segments` 給一整段：一整段等於要求使用者
    自己從頭切十幾刀，每刀都要先把開始位置拖到對的月份；均分之後幾乎每刀
    只需要微調幾十個交易日，30–50 檔的總操作量差一個量級。首尾仍釘在
    `index[0]` / `index[-1]`，切點一律落在真實交易日上（`normalize` 也接受）。
    """
    idx = as_index(index)
    if len(idx) == 0:
        return []
    parts = max(1, min(int(n), len(idx)))
    bounds = [round(k * len(idx) / parts) for k in range(parts + 1)]
    segs: list[Segment] = []
    for k in range(parts):
        lo, hi = bounds[k], bounds[k + 1] - 1
        if lo > hi:  # 交易日太少時不要產生空段
            continue
        segs.append(Segment(idx[lo], idx[hi], label=label, source=source))
    return normalize(segs, idx)


def from_frame(df: pd.DataFrame | None, scale: str = MAIN, default_source: str = MODEL) -> list[Segment]:
    """DataFrame -> Segment 清單（只取指定 scale，按 start 排序）。

    `source == "deleted"` 的列是預標留下的墓碑（它記錄「這裡原本有一段候選，
    但被否決」），不是真的段。如果當成段載入，`normalize()` 會把它吞進相鄰段
    並把 label 汙染成墓碑上的值，所以這裡直接跳過。
    """
    if df is None or len(df) == 0:
        return []
    out: list[Segment] = []
    for _, rec in df.iterrows():
        if str(rec.get("scale", "")).strip() != scale:
            continue
        source = str(rec.get("source", "") or "").strip() or default_source
        if source == "deleted":
            continue
        if source not in SOURCES:
            # 檔案裡出現不認得的 source（手改、舊版程式、或誤存了記憶體用的
            # `blank`）時回退，不要讓它一路傳到 validate 變成 bad_enum 錯誤。
            source = default_source
        start = pd.to_datetime(rec.get("start_date"), errors="coerce")
        end = pd.to_datetime(rec.get("end_date"), errors="coerce")
        if pd.isna(start) or pd.isna(end):
            continue
        label = str(rec.get("label", "") or "").strip()
        if label not in LABELS:
            label = "range"
        note = rec.get("note")
        out.append(
            Segment(
                start=pd.Timestamp(start).normalize(),
                end=pd.Timestamp(end).normalize(),
                label=label,
                scale=scale,
                source=source,
                note="" if (note is None or pd.isna(note)) else str(note),
            )
        )
    out.sort(key=lambda s: (s.start, s.end))
    return out


def to_frame(segs: Sequence[Segment], fund: str) -> pd.DataFrame:
    """Segment 清單 -> 符合 labeling_spec.md §3 的 DataFrame（可直接 save_labels）。

    `blank`（空白畫布）不是合法的存檔 source：它只是「還沒被標注」的記憶體
    狀態，寫進檔案會讓 `validate()` 報 bad_enum，也會讓 `review_state` 誤判。
    這裡統一轉成 `human`，所以「存檔」與「驗證」兩條路徑都不會看到 blank。
    """
    rows = [
        {
            "fund": fund,
            "start_date": s.start,
            "end_date": s.end,
            "label": s.label,
            "scale": s.scale,
            "source": HUMAN if s.source == BLANK else s.source,
            "note": s.note,
        }
        for s in segs
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


# --------------------------------------------------------------------------- #
# 正規化：無空隙不變式的唯一守門員
# --------------------------------------------------------------------------- #
def normalize(segs: Iterable[Segment], index: pd.DatetimeIndex) -> list[Segment]:
    """把任何段清單修成「鋪滿、不重疊、首尾釘死」的形狀。

    修法（順序有意義）：
      1. 丟掉日期不在索引裡的段（例如 candidates 用了非交易日）
      2. 依 start 排序，重疊的合併成一段（保留前段 label）
      3. 首段 start = 第一天，末段 end = 最後一天
      4. 其餘每段的 start 一律接在前一段 end 的下一個交易日

    第 4 步會把「空隙」無條件併給前一段：空隙沒有自己的 label，
    與其報錯讓使用者手動補，不如先鋪滿再讓他用 `[`/`]` 修邊界。
    """
    idx = as_index(index)
    if len(idx) == 0:
        return []

    clean = [
        s.copy()
        for s in segs
        if day_pos(idx, s.start) >= 0 and day_pos(idx, s.end) >= 0 and s.start <= s.end
    ]
    clean.sort(key=lambda s: (s.start, s.end))
    if not clean:
        return []

    merged: list[Segment] = [clean[0]]
    for seg in clean[1:]:
        prev = merged[-1]
        if day_pos(idx, seg.start) <= day_pos(idx, prev.end):  # 重疊或同一天
            if day_pos(idx, seg.end) > day_pos(idx, prev.end):
                prev.end = seg.end
            if not prev.note and seg.note:
                prev.note = seg.note
        else:
            merged.append(seg)

    merged[0].start = idx[0]
    for i in range(1, len(merged)):
        nxt = day_pos(idx, merged[i - 1].end) + 1
        if nxt >= len(idx):  # 前段已經到最後一天，後面的段不該存在
            del merged[i:]
            break
        merged[i].start = idx[nxt]
    merged[-1].end = idx[-1]
    return merged


def check_tiling(segs: Sequence[Segment], index: pd.DatetimeIndex) -> list[str]:
    """檢查無空隙不變式，回傳問題描述（空清單 = 合法）。測試與 GUI 自檢用。"""
    idx = as_index(index)
    problems: list[str] = []
    if len(idx) == 0:
        return ["交易日索引為空"]
    if not segs:
        return ["沒有任何段"]

    for i, seg in enumerate(segs):
        if seg.label not in LABELS:
            problems.append(f"seg{i} label={seg.label!r} 不合法")
        # blank 是記憶體狀態（空白畫布），不是存檔值；它出現在這裡是正常的，
        # 但寫檔前會由 to_frame() 轉成 human。
        if seg.source not in SOURCES and seg.source != BLANK:
            problems.append(f"seg{i} source={seg.source!r} 不合法")
        a, b = day_pos(idx, seg.start), day_pos(idx, seg.end)
        if a < 0 or b < 0:
            problems.append(f"seg{i} 邊界不在交易日索引內（{seg.start} ~ {seg.end}）")
        elif a > b:
            problems.append(f"seg{i} start > end")

    if problems:
        return problems

    if segs[0].start != idx[0]:
        problems.append(f"首段起點 {segs[0].start.date()} != 第一天 {idx[0].date()}")
    if segs[-1].end != idx[-1]:
        problems.append(f"末段終點 {segs[-1].end.date()} != 最後一天 {idx[-1].date()}")

    for i in range(1, len(segs)):
        prev_end = day_pos(idx, segs[i - 1].end)
        expect_pos = prev_end + 1
        if expect_pos >= len(idx):
            problems.append(f"seg{i} 出現在最後一天之後")
            continue
        expect = idx[expect_pos]
        actual = day_pos(idx, segs[i].start)
        if actual < 0:
            continue
        if actual < expect_pos:
            problems.append(f"seg{i} 起點 {segs[i].start.date()} 與前段重疊")
        elif actual > expect_pos:
            problems.append(
                f"seg{i} 起點 {segs[i].start.date()} 與前段 {segs[i-1].end.date()} 之間有缺口（應為 {expect.date()}）"
            )
    return problems


# --------------------------------------------------------------------------- #
# 編輯操作
# --------------------------------------------------------------------------- #
def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def nudge_start(
    segs: Sequence[Segment], index: pd.DatetimeIndex, i: int, delta: int = 1
) -> Result:
    """移動第 i 段的 start，並把前一段的 end 同步接上。

    上下界：不能越過前段的 start（前段至少留 1 天）、不能越過本段的 end。
    首段固定：規格要求 main 從第一天開始，否則 validate 會報 incomplete。
    """
    idx = as_index(index)
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")
    if i == 0:
        return Result(out, False, "首段起點固定（必須從第一天開始）")

    seg, prev = out[i], out[i - 1]
    cur = day_pos(idx, seg.start)
    lo = day_pos(idx, prev.start) + 1
    hi = day_pos(idx, seg.end)
    if cur < 0 or lo < 0 or hi < 0:
        return Result(out, False, "邊界日期不合法")
    target = _clamp(cur + delta, lo, hi)
    if target == cur:
        return Result(out, False, "")
    prev.end = idx[target - 1]
    seg.start = idx[target]
    seg.source = touched(seg.source)
    prev.source = touched(prev.source)
    return Result(out, True, "")


def nudge_end(
    segs: Sequence[Segment], index: pd.DatetimeIndex, i: int, delta: int = 1
) -> Result:
    """移動第 i 段的 end，並把下一段的 start 同步接上。末段固定。"""
    idx = as_index(index)
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")
    if i == len(out) - 1:
        return Result(out, False, "末段終點固定（必須到最後一天）")

    seg, nxt = out[i], out[i + 1]
    cur = day_pos(idx, seg.end)
    lo = day_pos(idx, seg.start)
    hi = day_pos(idx, nxt.end) - 1
    if cur < 0 or lo < 0 or hi < 0:
        return Result(out, False, "邊界日期不合法")
    target = _clamp(cur + delta, lo, hi)
    if target == cur:
        return Result(out, False, "")
    seg.end = idx[target]
    nxt.start = idx[target + 1]
    seg.source = touched(seg.source)
    nxt.source = touched(nxt.source)
    return Result(out, True, "")


def move_boundary(
    segs: Sequence[Segment], index: pd.DatetimeIndex, i: int, day
) -> Result:
    """把第 i 段與第 i+1 段之間的界線拖到 `day`（滑鼠拖曳用）。

    語意與 `nudge_end` 相同：左段 `end = day`、右段 `start = day 的下一個交易日`，
    兩段都至少留 1 天；拖過頭就夾住（拖曳時夾住比報錯好用，因為滑鼠本來就會
    往前多跑幾格）。因為界線是共用的，左右兩段的 source 都要記成 human_edited。
    """
    idx = as_index(index)
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out) - 1):
        return Result(out, False, "沒有可拖曳的邊界")
    left, right = out[i], out[i + 1]
    target_pos = day_pos(idx, day)
    if target_pos < 0:
        return Result(out, False, "拖曳位置不是本基金的交易日")

    lo = day_pos(idx, left.start)
    hi = day_pos(idx, right.end) - 1
    if lo < 0 or hi < 0:
        return Result(out, False, "邊界日期不合法")
    target = _clamp(target_pos, lo, hi)
    cur = day_pos(idx, left.end)
    if target == cur:
        return Result(out, False, "")

    left.end = idx[target]
    right.start = idx[target + 1]
    left.source = touched(left.source)
    right.source = touched(right.source)
    return Result(out, True, "")


def split_at(segs: Sequence[Segment], index: pd.DatetimeIndex, i: int, cut) -> Result:
    """在第 i 段的 cut 日切開：cut 日成為新段的 start（規格 §2 慣例 3）。

    新段沿用原段 label：讓它立刻可以被 1/2/3 改掉，同時 flip_flop 警告
    會提醒「這裡標籤其實該不同」。
    """
    idx = as_index(index)
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")

    seg = out[i]
    cut_pos = day_pos(idx, cut)
    sp, ep = day_pos(idx, seg.start), day_pos(idx, seg.end)
    if cut_pos < 0:
        return Result(out, False, "游標日不是本基金的交易日")
    if cut_pos <= sp:
        return Result(out, False, "切分點必須晚於本段起點（先按 → 移到切分日）")
    if cut_pos > ep:
        return Result(out, False, "切分點不在本段之內")

    new_seg = Segment(
        start=idx[cut_pos],
        end=seg.end,
        label=seg.label,
        scale=seg.scale,
        source=HUMAN,  # 人從無到有新增的段
        note="",
    )
    seg.end = idx[cut_pos - 1]
    seg.source = touched(seg.source)
    out.insert(i + 1, new_seg)
    return Result(out, True, "")


def merge_next(segs: Sequence[Segment], index: pd.DatetimeIndex, i: int) -> Result:
    """把第 i 段與下一段合併，沿用前段的 label（規格要求）。"""
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")
    if i >= len(out) - 1:
        return Result(out, False, "最後一段沒有下一段可合併")

    a, b = out[i], out[i + 1]
    a.end = b.end
    if not a.note and b.note:
        a.note = b.note
    a.source = touched(a.source)
    del out[i + 1]
    return Result(out, True, "")


def delete_at(segs: Sequence[Segment], index: pd.DatetimeIndex, i: int) -> Result:
    """刪除第 i 段，把它佔的交易日併給前一段（首段併給後一段）。

    併給前一/後一段而不是留下空缺：無空隙是硬規則，刪除只能「吸收」，
    不能「挖洞」。來源改成 human_edited，因為留下來的段邊界變了。
    """
    idx = as_index(index)
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")
    if len(out) <= 1:
        return Result(out, False, "只剩一段（必須覆蓋全部歷史），無法刪除")

    if i == 0:
        out[1].start = idx[0]
        out[1].source = touched(out[1].source)
        del out[0]
        return Result(out, True, "")

    prev = out[i - 1]
    prev.end = out[i].end
    prev.source = touched(prev.source)
    del out[i]
    return Result(out, True, "")


def set_label(segs: Sequence[Segment], index: pd.DatetimeIndex, i: int, label: str) -> Result:
    """設定第 i 段的 label。"""
    if label not in LABELS:
        raise ValueError(f"label={label!r} 不在 {LABELS}")
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")
    if out[i].label == label:
        # 按鍵本身就是一次明確的判斷：空白/未確認的段即使 label 剛好一樣，
        # 也要上色（source=human），否則「空白畫布按一次 s 再按 3」會被
        # 當成沒人碰過、或反過來被當成已審核。已由人處理過的段則不動。
        if out[i].source in (BLANK, MODEL):
            out[i].source = HUMAN
            return Result(out, True, "")
        return Result(out, False, "")
    out[i].label = label
    out[i].source = touched(out[i].source)
    return Result(out, True, "")


def apply_range(
    segs: Sequence[Segment],
    index: pd.DatetimeIndex,
    start,
    end,
    label: str = "range",
) -> Result:
    """把 `[start, end]` 這段日期框成一個（或數個）指定標籤的段。

    滑鼠框選就是這個操作：「若區間內已有段則先切再套用」——
    1. 起點落在某段中間 → 先在起點切一刀
    2. 終點落在某段中間 → 在終點的下一個交易日再切一刀
    3. 完全落在區間內的段，label 換成指定的值、source 記成 human

    為什麼要先切再套用，而不是「產生一個覆蓋區間的新段」：無空隙是硬規則，
    新段若與既有段重疊，`normalize()` 會把兩段併掉並保留舊 label，使用者的
    框選就靜默失效。先切再改 label 不會動到邊界，tiling 天生成立。
    """
    if label not in LABELS:
        raise ValueError(f"label={label!r} 不在 {LABELS}")
    idx = as_index(index)
    out = [s.copy() for s in segs]
    if not out:
        return Result(out, False, "沒有可標注的段")

    a, b = day_pos(idx, start), day_pos(idx, end)
    if a < 0 or b < 0:
        return Result(out, False, "選取範圍不含本基金的交易日")
    if a > b:
        a, b = b, a
    lo, hi = idx[a], idx[b]
    did = False

    i = segment_at(out, lo)
    if i is None:
        return Result(out, False, "選取範圍不在任何段內")
    if out[i].start != lo:
        res = split_at(out, idx, i, lo)
        if not res.changed:
            return res
        out = res.segs
        did = True

    if b + 1 < len(idx):
        j = segment_at(out, hi)
        if j is not None and out[j].end != hi:
            res = split_at(out, idx, j, idx[b + 1])
            if res.changed:
                out = res.segs
                did = True

    n = 0
    for seg in out:
        if seg.start < lo or seg.end > hi:
            continue
        n += 1
        if seg.label != label:
            seg.label = label
            seg.source = HUMAN  # 人明確框出來的範圍
            did = True
        elif seg.source != HUMAN:
            # label 剛好一樣也算「標過了」：這是人明確框過的一塊，
            # blank 要開始上色、model/model_ok 要留下人為介入的痕跡。
            seg.source = HUMAN
            did = True

    if not did:
        return Result(out, False, "")
    return Result(normalize(out, idx), True, f"已標注 {n} 段為 {label}")


def accept_one(segs: Sequence[Segment], i: int) -> Result:
    """`p`：只接受「還沒被人動過」的預標段。"""
    out = [s.copy() for s in segs]
    if not out or not (0 <= i < len(out)):
        return Result(out, False, "沒有可編輯的段")
    if out[i].source != MODEL:
        return Result(out, False, f"這一段是 {out[i].source}，只有 model 可接受")
    out[i].source = MODEL_OK
    return Result(out, True, "")


def accept_all(segs: Sequence[Segment]) -> Result:
    """`a`：把所有 model 段一次接受。"""
    out = [s.copy() for s in segs]
    n = 0
    for seg in out:
        if seg.source == MODEL:
            seg.source = MODEL_OK
            n += 1
    if n == 0:
        return Result(out, False, "沒有 model 段可接受")
    return Result(out, True, f"已接受 {n} 段")


def summary_by_source(segs: Sequence[Segment]) -> dict[str, int]:
    """各 source 的段數（規格 §7 停損統計用）。"""
    out: dict[str, int] = {}
    for seg in segs:
        out[seg.source] = out.get(seg.source, 0) + 1
    return out


# --------------------------------------------------------------------------- #
# 短窗口自適應：本窗口的段長下限
# --------------------------------------------------------------------------- #
_MIN_LEN_FLOOR = 5  # 再短的窗口也不要逼使用者把段切得比 5 天還長
_MIN_LEN_DIVISOR = 12  # 一個窗口大約容納 12 段


def effective_min_len(n_days: int, cfg_value: int = 10) -> int:
    """本窗口實際採用的 main 段長下限：`min(配置值, max(5, n // 12))`。

    為什麼需要：`config.toml` 的 10 日是「一整段歷史」的 up/down 硬下限（`range`
    完全不看長度）。標注窗口只取 164 個交易日（018147）時，使用者切成 10 段
    （每段 13–17 日）是完全合理的，但 10 日門檻對更短的窗口（例如 60 日的候選
    視窗）還是太嚴，會讓整段畫面一片紅，真正該看的訊息被淹掉。用 n//12 讓下限
    隨窗口縮小，同時保底 5 日（太短的段沒有趨勢可言）。
    配置值本身不動：這裡只是算出「本窗口要用的值」。
    `warn_len`（建議 ≥ 20 日）**不**隨窗口調整，它只是提示。
    """
    n = max(0, int(n_days))
    base = max(1, int(cfg_value))
    return max(1, min(base, max(_MIN_LEN_FLOOR, n // _MIN_LEN_DIVISOR)))


def adaptive_cfg(cfg: dict | None, n_days: int) -> dict:
    """回傳 cfg 的複本，只把 `[scale.main].min_len` 換成本窗口的下限。

    一定要複製：`config.toml` 是全域設定，標注器若就地改寫，同一個行程裡
    其他基金（或 --list 報表）會跟著被改掉。
    `warn_len` 不在覆寫範圍：短窗口只放寬硬下限，不改變「建議 ≥ 20 日」的提示。
    """
    local = copy.deepcopy(cfg or {})
    base = int(cfg_get(cfg or {}, "scale", "main", "min_len", default=10))
    scale = local.setdefault("scale", {})
    if not isinstance(scale, dict):
        scale = {}
        local["scale"] = scale
    main = scale.setdefault("main", {})
    if not isinstance(main, dict):
        main = {}
        scale["main"] = main
    main["min_len"] = effective_min_len(n_days, base)
    return local


def validate_window(
    df: pd.DataFrame,
    index: pd.DatetimeIndex,
    cfg: dict | None = None,
    nav: pd.Series | None = None,
) -> tuple[list[Issue], int]:
    """本窗口專用的驗證：下限**真的被放寬**時才把 `too_short` 降級成 warn。

    `relaxed = min_len < base`（`base` 是 `config.toml` 的值）。長窗口（約 120
    日以上）算出來的下限等於配置值，代表沒有放寬，`too_short` 就必須維持
    error——否則標注器會說「0 error」而 `scripts/validate_labels.py` 同一個檔
    卻報 error，使用者等到關窗後才知道白做（002910 的 13 日短段就是這樣）。

    只降級 too_short（它是「風格」問題），gap / overlap / incomplete /
    bad_date 仍然是 error——那些是會讓資料作廢的結構錯誤，不該因為窗口短就放過。
    `short_advice` 本來就是 warn，這裡原樣放行：既不再降級，也不會被升級成 error。
    回傳 `(issues, 本窗口最短段日數)`，讓狀態列能直接顯示用了哪個下限。
    """
    idx = as_index(index)
    n = len(idx)
    base = int(cfg_get(cfg or {}, "scale", "main", "min_len", default=10))
    min_len = effective_min_len(n, base)
    relaxed = min_len < base
    issues = validate(df, idx, adaptive_cfg(cfg, n), nav=nav)
    out: list[Issue] = []
    for issue in issues:
        if relaxed and issue.code == "too_short" and issue.is_error:
            out.append(
                Issue(
                    "warn",
                    "too_short",
                    f"{issue.msg}（本窗口下限 {min_len} 日，僅提示）",
                    issue.row,
                )
            )
        else:
            out.append(issue)
    return out, min_len


# --------------------------------------------------------------------------- #
# 唯一的審核閘門（「完成」與「存檔」都只能走這裡）
# --------------------------------------------------------------------------- #
def human_touched(segs: Sequence[Segment]) -> bool:
    """至少一段留下人的判斷痕跡（套用標籤 / 改標籤 / p、a 確認）。"""
    return any(seg.source in DECIDED_SOURCES for seg in segs)


@dataclass(frozen=True)
class ReviewGate:
    """「這個窗口能不能變成 reviewed」的唯一判斷結果。

    `ok` 只代表驗證與人工動作都到位；能不能真的退休原始檔，還要看
    `blockers`（`retire_blockers()` 的輸出），GUI 端補上後再一次判斷。
    """

    ok: bool
    errors: tuple = ()
    reason: str = ""
    blockers: tuple = ()

    def rejected(self, reason: str, blockers: Sequence[str] = ()) -> "ReviewGate":
        kept = tuple(blockers) if blockers else self.blockers
        return ReviewGate(False, self.errors, reason, kept)


def window_review_gate(
    segs: Sequence[Segment],
    index: pd.DatetimeIndex,
    cfg: dict | None = None,
    *,
    nav: pd.Series | None = None,
    fund: str = "",
    issues: Sequence[Issue] | None = None,
    decided: bool = True,
) -> ReviewGate:
    """把「能不能完成」純化成一個判斷，存檔與完成都只認它。

    `decided` 是呼叫端維護的旗標：本窗口至少出現過一次**明確的標注動作**
    （按 1/2/3、框選、p/a 確認，或本來就載入了有人工痕跡的檔案）。切分／
    合併／移邊界只是改邊界，不算「標過了」——否則空白畫布按一次 `s`
    就會被當成審核完成，正是這次要修的問題。

    `issues` 若已算過（GUI 的 `refresh_validation()`）就直接用，避免同一個
    窗口驗證兩次；沒給就自己算。
    """
    if not segs:
        return ReviewGate(False, (), "沒有任何段")
    if all(seg.source == BLANK for seg in segs):
        return ReviewGate(False, (), "空白畫布尚未標注：先按 1/2/3 或框選再完成")
    if issues is None:
        issues, _ = validate_window(to_frame(segs, fund), index, cfg, nav=nav)
    errs = tuple(i for i in issues if i.is_error)
    if errs:
        return ReviewGate(False, errs, f"還有 {len(errs)} 個 error，先修掉才能完成")
    if not decided:
        # 呼叫端的旗標才是「有沒有人真的判斷過」的唯一依據：切分／合併／移邊界
        # 都會改段，卻不該等同「這個窗口被看過」（空白畫布按一次 s 就完成的
        # bug 正是這樣來的）。只有 1/2/3 標籤、拖曳框選、p/a 確認才算。
        return ReviewGate(
            False,
            (),
            "尚未確認任何一段：按 1/2/3 標籤、拖曳框選，或按 a 全部接受",
        )
    return ReviewGate(True)


# --------------------------------------------------------------------------- #
# Undo
# --------------------------------------------------------------------------- #
class UndoStack:
    """段狀態快照堆疊（預設 50 步，遠超規格要求的 20 步）。

    只存段與選取位置，不存圖片：重建畫面的成本很低，存狀態才是關鍵。
    """

    def __init__(self, limit: int = 50) -> None:
        self.limit = max(1, int(limit))
        self._items: list[tuple[tuple[Segment, ...], int]] = []

    def push(self, segs: Sequence[Segment], selected: int) -> None:
        self._items.append((tuple(s.copy() for s in segs), int(selected)))
        if len(self._items) > self.limit:
            del self._items[0]

    def undo(self) -> tuple[list[Segment], int] | None:
        if not self._items:
            return None
        segs, selected = self._items.pop()
        return [s.copy() for s in segs], selected

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


# --------------------------------------------------------------------------- #
# 介面文案（純資料，方便寫測試）
# --------------------------------------------------------------------------- #
# 底部提示只留一行：原本兩行約 200 字的長句在 900 px 高的視窗裡會把驗證區
# 擠掉，而且沒有人會去讀它。完整說明搬到 F1（HELP_LINES），底部只負責讓人
# 「記得有這些鍵」。
HINT_SHORT = (
    "↑↓ 選段 · [ ] 移邊界 · 1/2/3 標籤 · s 切分 · m 合併 · "
    "Ctrl+S 存進度 · Ctrl+E 完成 · F1 全部說明"
)

# 底部提示區自己的 tooltip：滑過去看就知道長句搬到哪了。
HINT_TOOLTIP = (
    "上面這行只放最常用的鍵。\n"
    "完整說明：按 F1 或工具列「操作說明」。\n"
    "滑鼠：點圖定位、拖虛線移邊界、雙擊切分、右鍵選單、拖曳框選、滾輪縮放（Shift 平移）。"
)

# 每個工具列控件對應的說明。值是最多 3 行的繁體中文，提到快捷鍵或滑鼠動作。
TOOLTIPS: dict[str, str] = {
    "load": (
        "載入所選基金目前該標的窗口（有指定日期就用那個窗口）。\n"
        "滑鼠：先在下拉選單選基金，再按這裡。"
    ),
    "blank": (
        "空白開始：只留一條走勢線，不讀既有標注或預標，適合從零開始切。\n"
        "鍵盤：s 在游標處切第一刀，或直接雙擊圖面。"
    ),
    "labelled": (
        "載入既有標注：讀這個窗口已存的標注檔，接著修改。\n"
        "鍵盤：L"
    ),
    "candidates": (
        "載入預標候選：讀機器預分的段，再逐段改成人工標注。\n"
        "鍵盤：p 接受這一段、a 全部接受。"
    ),
    "label_mode": (
        "目前標籤：滑鼠拖曳框選新段時要套用的標籤。\n"
        "鍵盤：1 上漲、2 下跌、3 區間（和這裡的下拉同步）。"
    ),
    "save": (
        "儲存進度（Ctrl+S）：寫到 data/in_progress/，可反覆覆蓋。\n"
        "不寫 data/labelled/、也不刪 non_labelled 的原始檔。"
    ),
    "finish": (
        "完成並關閉（Ctrl+E）：驗證沒有 error 才寫 labelled、刪除原始檔，然後關窗。\n"
        "有 error 會列出來，不動任何檔案。"
    ),
    "zoom": (
        "圖表放大：隱藏右側段落表格與驗證訊息，兩張圖撐滿整個寬度。\n"
        "再按一次還原；F11 是全螢幕切換。"
    ),
    "help": (
        "操作說明：完整列出鍵盤與滑鼠用法，視窗可關、不會擋住標注。\n"
        "鍵盤：F1；關閉：Esc"
    ),
}

TOOLTIP_KEYS: tuple[str, ...] = (
    "load",
    "blank",
    "labelled",
    "candidates",
    "label_mode",
    "save",
    "finish",
    "zoom",
    "help",
)


def tooltip_for(key: str) -> str:
    """回傳某個控件的提示文字；沒登記的 key 回空字串（呼叫端就不顯示）。"""
    return TOOLTIPS.get(key, "")


# F1 說明視窗的完整表格：(分類, 說明)。
HELP_LINES: tuple[tuple[str, str], ...] = (
    ("選段", "↑ / ↓：上一個 / 下一個段落（右側表格的選取會跟著移動）"),
    ("選段", "Ctrl+← / Ctrl+→：切換到前一個 / 後一個段落（與 ↑↓ 相同，方向更直覺）"),
    ("選段", "滑鼠點圖面：把游標移到最近的交易日，並選取那一段"),
    ("選段", "← / →：游標前後移一個交易日（決定切分的落點）"),
    ("邊界", "[ / ]：選取段的起點往前 / 往後一個交易日"),
    ("邊界", "Shift+[ / Shift+]：選取段的終點往前 / 往後一個交易日"),
    ("邊界", "拖曳圖上的虛線：直接用滑鼠移動段界（上下兩張圖都能拖）"),
    ("標籤", "1 / 2 / 3：把選取段改成上漲 / 下跌 / 區間"),
    ("標籤", "「目前標籤」下拉：設定滑鼠框選新段時要用的標籤"),
    ("分段", "s：在游標那一天切一刀（也可以雙擊圖面）"),
    ("分段", "按著左鍵拖曳：框選一個區間，直接建成新段"),
    ("分段", "m：選取段與下一段合併"),
    ("分段", "x：刪除選取段，前後會自動接起來"),
    ("接受", "p：接受這一段（來源改成 human_edited）"),
    ("接受", "a：接受這個窗口的全部段落"),
    ("復原", "u 或 Ctrl+Z：復原上一步（最多 50 步）"),
    ("滑鼠", "滾輪：以游標所在日為中心縮放時間軸"),
    ("滑鼠", "Shift+滾輪：時間軸左右平移"),
    ("滑鼠", "右鍵：改標籤 / 切分 / 合併 / 刪除的選單"),
    ("檢視", "Ctrl+0：時間軸回到全歷史"),
    ("檢視", "「圖表放大」鈕：隱藏右側表格與驗證訊息，兩張圖撐滿寬度"),
    ("檢視", "F11：全螢幕切換（再按一次還原）"),
    ("檔案", "Ctrl+S 儲存進度：寫到 data/in_progress/<代碼>_<起日>_<迄日>.csv，可反覆覆蓋"),
    ("檔案", "Ctrl+E 完成並關閉：寫入 data/labelled、刪除 data/non_labelled 原始檔後關窗"),
    ("檔案", "Ctrl+E 有 error 時不寫檔：先修到沒有 error（warn 不擋）"),
    ("檔案", "Ctrl+D：載回自動儲存的草稿"),
    ("檔案", "n / b：下一個 / 上一個窗口"),
    ("檔案", "L：載入這個窗口的既有標注"),
    ("檔案", "Ctrl+Q：離開（有未存的變更會先問）"),
    ("說明", "F1 或工具列「操作說明」：開這一頁；Esc 關閉"),
)


# --------------------------------------------------------------------------- #
# 工具列寬度模型
# --------------------------------------------------------------------------- #
# Tk 的 width= 單位是「字型裡 '0' 的寬」，10pt Microsoft JhengHei UI 約 7.5 px；
# 一個中文字大約佔 2 個單位。這裡只用來估算「視窗夠不夠寬」，數字刻意取保守
# 值（寧可估寬一點），實際會不會被裁切由 labeler.py 的 toolbar_problems() 量。
TOOLBAR_CHAR_PX = 7.5
TOOLBAR_ITEM_PAD_PX = 18  # ttk.Button 內距＋邊框（保守估計）
TOOLBAR_GAP_PX = 4  # 相鄰元件的間隔
TOOLBAR_MARGIN_PX = 40  # 視窗邊距＋工具列 padding

# 每顆按鈕宣告的 width（單位：字元）就從這裡取，避免「宣告寬度」和「版面
# 計算」各寫一份而漂移。
TOOLBAR_ITEM_WIDTH: dict[str, int] = {
    "fund_label": 2,  # 「基金」
    "fund_combo": 8,
    "load": 6,
    "sep": 2,
    "blank": 9,  # 空白開始（4 個中文字留一點餘裕）
    "labelled": 13,  # 載入既有標注
    "candidates": 13,  # 載入預標候選
    "label_mode": 4,  # 「目前標籤」這四個字
    "label_combo": 5,
    "save": 8,  # 存進度（3 個中文字＝6 單位，留 2 單位餘裕）
    "finish": 12,  # 完成並關閉（5 個中文字＝10 單位，留 2 單位餘裕）
    "zoom": 10,  # 圖表放大 / 還原版面（同寬，切換時不跳位）
    "help": 10,  # 操作說明
}

# 工具列分兩列：第一列選「資料從哪來」，第二列是「目前標籤＋存檔動作＋看圖工具」。
TOOLBAR_ROWS: tuple[tuple[str, ...], ...] = (
    ("fund_label", "fund_combo", "load", "sep", "blank", "labelled", "candidates"),
    ("label_mode", "label_combo", "save", "finish", "zoom", "help"),
)


def toolbar_row_width_px(
    row: Sequence[str],
    *,
    char_px: float = TOOLBAR_CHAR_PX,
    item_pad_px: int = TOOLBAR_ITEM_PAD_PX,
    gap_px: int = TOOLBAR_GAP_PX,
) -> int:
    """估算一列工具列需要多少像素（含元件內距與間隔）。"""
    if not row:
        return 0
    total = sum(TOOLBAR_ITEM_WIDTH.get(key, 0) * char_px + item_pad_px for key in row)
    return int(round(total + gap_px * (len(row) - 1)))


def toolbar_required_width_px() -> int:
    """工具列最寬那一列需要多少像素（視窗至少要比這個寬才不會擠）。"""
    return max(toolbar_row_width_px(row) for row in TOOLBAR_ROWS)


def toolbar_fits(window_width_px: int, *, margin_px: int = TOOLBAR_MARGIN_PX) -> bool:
    """在給定視窗寬度下，工具列每顆按鈕都放得下嗎？"""
    return toolbar_required_width_px() + int(margin_px) <= int(window_width_px)


# ---- 狀態文字長度上限 ------------------------------------------------ #
# 工具列會顯示檔名、來源與進度，這三種字串都可能很長（絕對路徑、很多窗口）。
# 太長會把整個視窗的最小寬度撐大，於是窄視窗下所有東西一起被推出畫面。
# 這裡只裁「顯示用」的字串，資料本身（var_file / var_progress）保持完整。
STATUS_FILE_LIMIT = 58
STATUS_PROGRESS_LIMIT = 62
STATUS_SOURCE_LIMIT = 46


def fit_label(text: str, limit: int, *, keep_tail: bool = False) -> str:
    """把過長的一行文字裁到 limit 個字元，中間或尾端用「…」表示。

    keep_tail=True 時保留尾端（檔名、版本號這種「後面才重要」的資訊）。
    裁完的長度一定 <= limit，且永遠不會多出換行（工具列只放得下一行）。
    """
    text = str(text).replace("\n", " ")
    limit = int(limit)
    if limit <= 1 or len(text) <= limit:
        return text
    if keep_tail and limit >= 6:
        head = max(2, limit // 4)
        tail = limit - head - 1
        return text[:head] + "…" + text[-tail:]
    return text[: limit - 1] + "…"

