"""`tools/labeler` 的純邏輯測試（純 assert script，不用 pytest）。

驗的是「破了就讓整批標注作廢」的那幾條規則：
  * 無空隙 / 無重疊 / 首尾釘死（每次編輯後都檢查，不只檢查一次）
  * split / merge / delete 的段數與連續性
  * undo 真的還原
  * source 狀態轉移
  * `import tools.labeler` 不炸（GUI 匯入冒煙）

執行：
    & "C:\\Users\\user\\anaconda3\\envs\\machine_learning\\python.exe" -X utf8 tests\\test_labeler.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from tools import labeler_logic as L
from trendseg.dataio import load_config
from trendseg.labeling import COLUMNS, LABELS, SOURCES, Issue, load_labels, save_labels, validate

TOTAL = 0
FAILED: list[str] = []


def list_rows(out: str) -> list[str]:
    """從 `--list` 輸出挑出「資料列」（一列一個窗口）。

    代碼欄可能是純數字基金，也可能是兩字母前綴的指數（`SH000001`…），所以不能
    用「首字是數字」判斷；改認「代碼欄 + 空白 + `YYYY-MM-DD..YYYY-MM-DD`」。
    """
    import re

    pattern = re.compile(r"^\S+\s+\d{4}-\d{2}-\d{2}\.\.\d{4}-\d{2}-\d{2}")
    return [ln for ln in out.splitlines() if pattern.match(ln)]


def check(name: str):
    """把單一測試的斷言失敗收集起來，最後統一 exit code，不中斷其他案例。"""

    def deco(fn):
        global TOTAL
        TOTAL += 1
        try:
            fn()
        except BaseException:  # noqa: BLE001 - 測試就是要抓全部
            FAILED.append(name)
            print(f"[FAIL] {name}")
            traceback.print_exc()
        else:
            print(f"[ok]   {name}")
        return fn

    return deco


def make_index(n: int = 80) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=n)


def thirds(index: pd.DatetimeIndex) -> list[L.Segment]:
    a, b, c = len(index) // 3, 2 * len(index) // 3, len(index) - 1
    return [
        L.Segment(index[0], index[a], label="up", source=L.MODEL),
        L.Segment(index[a + 1], index[b], label="down", source=L.MODEL),
        L.Segment(index[b + 1], index[c], label="range", source=L.MODEL),
    ]


def assert_tiling(segs, index) -> None:
    problems = L.check_tiling(segs, index)
    assert problems == [], f"無空隙不變式破了：{problems}"
    assert sum(L.seg_days(index, s) for s in segs) == len(index)


# --------------------------------------------------------------------------- #
# 1. 邊界移動後仍然無空隙 / 無重疊
# --------------------------------------------------------------------------- #
@check("nudge 邊界後仍無空隙/無重疊（多種 delta）")
def _() -> None:
    index = make_index()
    for delta in (-7, -3, -1, 1, 3, 7):
        segs = thirds(index)
        assert_tiling(segs, index)

        out = L.nudge_start(segs, index, 1, delta).segs
        assert_tiling(out, index)
        assert out[0].end == index[L.day_pos(index, out[1].start) - 1], "前段 end 沒跟上"

        out = L.nudge_end(segs, index, 1, delta).segs
        assert_tiling(out, index)
        assert out[2].start == index[L.day_pos(index, out[1].end) + 1], "後段 start 沒跟上"

        out = L.nudge_start(segs, index, 2, delta).segs
        assert_tiling(out, index)


@check("首段 start 不可動、末段 end 不可動")
def _() -> None:
    index = make_index()
    segs = thirds(index)

    res = L.nudge_start(segs, index, 0, -1)
    assert res.changed is False and res.msg, "首段 start 應該被拒絕"
    assert res.segs[0].start == index[0]

    res = L.nudge_end(segs, index, len(segs) - 1, 1)
    assert res.changed is False and res.msg, "末段 end 應該被拒絕"
    assert res.segs[-1].end == index[-1]

    # 也不能透過「往外拉」繞過：第 2 段 start 往左最多到第 1 個交易日之後
    out = L.nudge_start(segs, index, 1, -999).segs
    assert out[0].start == index[0], "首段 start 被推歪"
    assert L.seg_days(index, out[0]) >= 1, "前段被吃光"
    assert_tiling(out, index)

    out = L.nudge_end(segs, index, 0, +999).segs
    assert out[-1].end == index[-1], "末段 end 被推歪"
    assert L.seg_days(index, out[-1]) >= 1, "末段被吃光"
    assert_tiling(out, index)


@check("段長不得小於 1，前段永遠保留至少 1 天")
def _() -> None:
    index = make_index(30)
    segs = [L.Segment(index[0], index[4], "up", source=L.MODEL),
            L.Segment(index[5], index[29], "down", source=L.MODEL)]
    out = L.nudge_start(segs, index, 1, -3).segs
    assert L.seg_days(index, out[0]) == 2 and L.seg_days(index, out[1]) == 28
    assert_tiling(out, index)


# --------------------------------------------------------------------------- #
# 2. split / merge / delete
# --------------------------------------------------------------------------- #
@check("split：段數 +1、連續、新段 source=human、cut 日屬於新段")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    cut = index[35]
    res = L.split_at(segs, index, 1, cut)
    assert res.changed is True
    out = res.segs
    assert len(out) == 4, len(out)
    assert_tiling(out, index)
    assert out[2].start == cut, "cut 日應該成為新段 start（含頭）"
    assert out[1].end == index[L.day_pos(index, cut) - 1]
    assert out[2].source == L.HUMAN, "新增段 source 應為 human"
    assert out[2].label == out[1].label, "新段沿用原段 label"
    assert out[1].source == L.HUMAN_EDITED


@check("split：切點在段首/段外/非交易日都被拒絕")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    for cut, why in (
        (segs[1].start, "切在段首"),
        (index[0], "切在段外"),
        (pd.Timestamp("2024-01-06"), "非交易日（週六）"),
    ):
        res = L.split_at(segs, index, 1, cut)
        assert res.changed is False, why
        assert len(res.segs) == 3


@check("merge：段數 -1、沿用前段 label、仍連續")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    split3 = L.split_at(segs, index, 1, index[35]).segs
    res = L.merge_next(split3, index, 1)
    assert res.changed is True and len(res.segs) == 3
    assert res.segs[1].label == split3[1].label
    assert res.segs[1].end == split3[2].end
    assert_tiling(res.segs, index)
    # 最後一段沒有下一段
    assert L.merge_next(segs, index, 2).changed is False


@check("delete：中間段被前段吸收、首段被後段吸收、只剩一段時拒絕")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    removed = segs[1]
    res = L.delete_at(segs, index, 1)
    assert res.changed is True and len(res.segs) == 2
    assert res.segs[0].end == removed.end, "前段沒有吸收被刪除的區間"
    assert res.segs[0].source == L.HUMAN_EDITED
    assert_tiling(res.segs, index)

    res = L.delete_at(segs, index, 0)
    assert len(res.segs) == 2 and res.segs[0].start == index[0], "首段被刪後應由後段接手第一天"
    assert_tiling(res.segs, index)

    single = [L.Segment(index[0], index[-1])]
    assert L.delete_at(single, index, 0).changed is False
    assert L.merge_next(single, index, 0).changed is False


# --------------------------------------------------------------------------- #
# 3. undo
# --------------------------------------------------------------------------- #
@check("undo stack：LIFO 還原、容量上限、可以連續復原 20 步")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    stack = L.UndoStack(50)
    snapshots = [list(segs)]
    for step in range(25):
        stack.push(segs, 1)
        segs = L.nudge_end(segs, index, 0, 1).segs if step % 2 == 0 else L.nudge_start(segs, index, 1, 1).segs
        snapshots.append(list(segs))

    assert len(stack) >= 20, f"undo 深度只有 {len(stack)}"
    for expect in reversed(snapshots[:-1]):
        got, _sel = stack.undo()
        assert [(s.start, s.end) for s in got] == [(s.start, s.end) for s in expect]
    assert stack.undo() is None, "空了還回傳東西"
    assert len(L.UndoStack(3)) == 0
    small = L.UndoStack(3)
    for _i in range(10):
        small.push(segs, 0)
    assert len(small) == 3, "容量上限沒生效"


@check("GUI 層 undo：split → undo 回到原狀（透過 App 的 commit 路徑）")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    before = [(s.start, s.end) for s in segs]
    stack = L.UndoStack(50)
    stack.push(segs, 0)  # 模擬 App._commit 的第一步
    segs = L.split_at(segs, index, 1, index[35]).segs
    assert len(segs) == 4
    restored, sel = stack.undo()
    assert [(s.start, s.end) for s in restored] == before
    assert sel == 0


# --------------------------------------------------------------------------- #
# 4. source 狀態轉移
# --------------------------------------------------------------------------- #
@check("source：model→model_ok、改 label/邊界→human_edited、新段→human")
def _() -> None:
    index = make_index()
    segs = thirds(index)
    assert {s.source for s in segs} == {L.MODEL}

    res = L.accept_one(segs, 1)
    assert res.segs[1].source == L.MODEL_OK
    assert L.accept_one(res.segs, 1).changed is False, "已接受的段不該再被接受"

    labeled = L.set_label(segs, index, 0, "range").segs
    assert labeled[0].source == L.HUMAN_EDITED
    # 同一個 label 再按一次不算修改
    assert L.set_label(labeled, index, 0, "range").changed is False
    assert labeled[0].source == L.HUMAN_EDITED

    nudged = L.nudge_start(segs, index, 1, 1).segs
    assert nudged[0].source == L.HUMAN_EDITED and nudged[1].source == L.HUMAN_EDITED, "相鄰兩段都要記到"

    split = L.split_at(segs, index, 1, index[30]).segs
    assert split[1].source == L.HUMAN_EDITED and split[2].source == L.HUMAN

    allok = L.accept_all(split)
    assert allok.changed is True and allok.msg, "全部接受要有回饋訊息"
    # 只有 model 會被接受；被人動過的段（human / human_edited）必須原樣保留，
    # 否則「預標器品質」的統計會被自己的按鍵污染。
    assert [s.source for s in allok.segs] == [
        L.MODEL_OK, L.HUMAN_EDITED, L.HUMAN, L.MODEL_OK
    ], [s.source for s in allok.segs]
    assert L.accept_all(allok.segs).changed is False


@check("source 統計：summary_by_source 與規格 §7 對得上")
def _() -> None:
    index = make_index()
    segs = L.accept_one(thirds(index), 0).segs
    assert L.summary_by_source(segs) == {L.MODEL_OK: 1, L.MODEL: 2}


# --------------------------------------------------------------------------- #
# 5. 正規化 / CSV 往返 / validate 整合
# --------------------------------------------------------------------------- #
@check("normalize：修好空隙、重疊、非交易日，且首尾釘死")
def _() -> None:
    index = make_index(40)
    broken = [
        L.Segment(index[3], index[9], "up", source=L.MODEL),      # 開頭有空隙
        L.Segment(index[8], index[19], "down", source=L.MODEL),   # 與前段重疊
        L.Segment(index[25], index[35], "range", source=L.MODEL), # 與前段有空隙
        # 末段少吃到 index[-1]
    ]
    out = L.normalize(broken, index)
    assert out[0].start == index[0] and out[-1].end == index[-1]
    assert_tiling(out, index)
    assert all(s.label in ("up", "down", "range") for s in out)

    # 空清單 + 非交易日邊界
    assert L.normalize([], index) == []
    off = [L.Segment(pd.Timestamp("2024-01-06"), index[-1])]
    assert L.normalize(off, index) == [], "整段非交易日應被丟掉（呼叫端會補 seed）"


@check("to_frame/from_frame：欄位齊全、可存可讀、save_labels 往返一致")
def _() -> None:
    index = make_index(30)
    segs = [L.Segment(index[0], index[9], "up", source=L.MODEL),
            L.Segment(index[10], index[-1], "down", source=L.HUMAN_EDITED)]
    df = L.to_frame(segs, "000369")
    assert list(df.columns) == COLUMNS, list(df.columns)
    assert set(df["fund"]) == {"000369"}

    back = L.from_frame(df, L.MAIN, default_source=L.MODEL)
    assert [(s.start, s.end, s.label, s.source) for s in back] == [
        (s.start, s.end, s.label, s.source) for s in segs
    ]

    # 註：不用 tempfile.mkdtemp —— 它建立的目錄 mode 是 0o700，在這台機器
    # （沙箱化的檔案權限）下連自己都寫不進去，改用一般 mkdir。
    tmp = PROJECT_ROOT / "_tmp_test_roundtrip"
    tmp.mkdir(exist_ok=True)
    try:
        path = tmp / "000369.csv"
        save_labels(df, path)
        again = load_labels(path)
        assert len(again) == 2
        assert [(s.start, s.end) for s in L.from_frame(again, L.MAIN)] == [
            (s.start, s.end) for s in segs
        ]
        # 混入 sub 段：main 編輯不該把它吃掉，存檔要原樣帶回去
        mixed = pd.concat(
            [df, pd.DataFrame([{"fund": "000369", "start_date": index[0], "end_date": index[4],
                                "label": "up", "scale": "sub", "source": "human", "note": ""}],
                              columns=COLUMNS)],
            ignore_index=True,
        )
        assert len(L.from_frame(mixed, L.MAIN)) == 2, "main 過濾漏了 sub 段"
    finally:
        for leftover in tmp.glob("*"):
            leftover.unlink(missing_ok=True)
        try:
            tmp.rmdir()
        except OSError:
            pass


@check("validate 整合：連續分段不產生 gap/overlap，過短段轉成 too_short")
def _() -> None:
    cfg = load_config()
    index = make_index(60)
    segs = [L.Segment(index[0], index[49], "up", source=L.MODEL),
            L.Segment(index[50], index[53], "down", source=L.MODEL),
            L.Segment(index[54], index[59], "range", source=L.MODEL)]
    df = L.to_frame(segs, "000369")
    codes = {i.code for i in validate(df, index, cfg)}
    assert "gap" not in codes and "overlap" not in codes, codes
    assert "incomplete" not in codes, codes
    assert "too_short" in codes, f"4 日短於 cfg 的 min_len(5)，應該報 too_short：{codes}"

    # 每檔 2 段、每段都夠長 → 不該有結構性 error
    segs = [L.Segment(index[0], index[29], "up", source=L.MODEL),
            L.Segment(index[30], index[-1], "down", source=L.MODEL)]
    issues = validate(L.to_frame(segs, "000369"), index, cfg)
    assert [i for i in issues if i.is_error] == [], [str(i) for i in issues]


@check("from_frame：source=deleted 的墓碑列不算段（不汙染相鄰 label）")
def _() -> None:
    index = make_index(20)
    df = L.to_frame([L.Segment(index[0], index[9], "up", source=L.MODEL)], "000369")
    tomb = pd.DataFrame(
        [{"fund": "000369", "start_date": index[10], "end_date": index[19],
          "label": "range", "scale": "main", "source": "deleted", "note": ""}],
        columns=COLUMNS,
    )
    segs = L.from_frame(pd.concat([df, tomb], ignore_index=True), L.MAIN)
    assert len(segs) == 1, [s.source for s in segs]
    filled = L.normalize(segs, index)
    assert filled[0].label == "up", "墓碑的 label 不該被吸收進相鄰段"


@check("seed_segments：空歷史給空、否則一段鋪滿全歷史")
def _() -> None:
    index = make_index(10)
    single = L.seed_segments(index)
    assert len(single) == 1 and single[0].start == index[0] and single[0].end == index[-1]
    assert L.seed_segments(index[:0]) == []


@check("Issue 物件與 validate 的欄位契約（GUI 驗證區依此上色）")
def _() -> None:
    cfg = load_config()
    index = make_index(60)
    df = L.to_frame([L.Segment(index[0], index[-1], "range", source=L.MODEL)], "000369")
    issues = validate(df, index, cfg)
    assert issues, "全段 range 應該至少有 warn"
    for issue in issues:
        assert isinstance(issue, Issue)
        assert issue.level in ("error", "warn"), issue.level
        assert isinstance(issue.is_error, bool)
        assert str(issue)  # 驗證區直接 str() 顯示


# --------------------------------------------------------------------------- #
# 6. GUI 匯入冒煙（不開視窗）
# --------------------------------------------------------------------------- #
@check("import tools.labeler 不報錯、關鍵符號都在、參數解析可用")
def _() -> None:
    from tools import labeler as G

    assert callable(G.main) and hasattr(G, "LabelerApp")
    assert set(G.LABEL_COLORS) == {"up", "down", "range"}
    assert G.PROJECT_ROOT.exists()
    assert G.KEYTAG

    args = G._parse_args(["--selftest", "--fund", "000369", "--no-autosave"])
    assert args.selftest is True and args.fund == "000369" and args.no_autosave is True
    args = G._parse_args([])
    assert args.selftest is False and args.zoom_pad == 30 and args.autosave_seconds == 30.0


@check("8 欄候選檔（含 confidence/method）讀進來只剩 7 欄、段數不變")
def _() -> None:
    index = make_index(40)
    df = L.to_frame(
        [L.Segment(index[0], index[19], "up", source=L.MODEL),
         L.Segment(index[20], index[-1], "down", source=L.MODEL)],
        "016452",
    )
    df["confidence"] = [0.66, 0.71]
    df["method"] = ["hmm", "rule"]
    tmp = PROJECT_ROOT / "_tmp_cand8.csv"
    try:
        # 直接用 to_csv 造出真正的 8 欄候選檔（欄序與 data/candidates 一致）
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        assert len(pd.read_csv(tmp).columns) == 9
        back = load_labels(tmp)
        assert list(back.columns) == list(COLUMNS), list(back.columns)
        segs = L.from_frame(back)
        assert len(segs) == 2
        assert all(s.source == L.MODEL for s in segs)
        assert L.check_tiling(segs, index) == []
    finally:
        tmp.unlink(missing_ok=True)


@check("main() 有 --help 可解析（argparse 存在且程式可達）")
def _() -> None:
    from tools import labeler as G

    try:
        G._parse_args(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("--help 沒有觸發 SystemExit")


@check("seed_evenly 均分 10 段且連續、首尾釘死、source=human")
def _() -> None:
    index = make_index(97)
    segs = L.seed_evenly(index, 10, label="range", source=L.HUMAN)
    assert len(segs) == 10, len(segs)
    assert segs[0].start == index[0] and segs[-1].end == index[-1]
    assert all(s.label == "range" and s.source == L.HUMAN for s in segs)
    assert L.check_tiling(segs, index) == [], L.check_tiling(segs, index)
    assert sum(L.seg_days(index, s) for s in segs) == len(index)


@check("CLI：--list / --next / --raw 解析、--fund 不存在回退出碼 2、路徑指向 data/")
def _() -> None:
    from tools import labeler as G
    from trendseg import dataio

    cfg = dataio.load_config()
    args = G._parse_args(["--list"])
    assert args.list is True
    args = G._parse_args(["--next"])
    assert args.next is True
    args = G._parse_args([])
    assert args.list is False and args.next is False
    assert args.raw is None, args.raw
    args = G._parse_args(["--raw", "data/non_labelled/024973_daily_nav.csv", "--fund", "000369"])
    assert args.raw == "data/non_labelled/024973_daily_nav.csv", args.raw
    assert args.fund == "000369", "兩個都給時由 main() 決定 --raw 優先"

    # 明確不存在的基金：main() 應該在建立視窗前就擋下（不碰 data/non_labelled）
    assert G.main(["--fund", "999999"]) == 2

    assert G.SEED_SEGMENTS == 10
    win = G.label_path_for("000369", "2025-01-02", "2025-12-31", cfg)
    assert win.parent == dataio.get_label_dir(cfg), win
    assert win.name == "000369_20250102_20251231.csv", win.name
    assert G.candidate_path_for("000369", "2025-01-02", "2025-12-31", cfg).parent == dataio.get_candidate_dir(cfg)
    assert G.draft_dir(cfg).name == ".autosave"
    assert G.draft_dir(cfg).parent == dataio.get_label_dir(cfg).parent
    assert G.draft_path("000369", "2025-01-02", "2025-12-31", cfg).name == win.name
    # labelled 目錄是唯一可寫入的真相來源
    assert "non_labelled" not in str(win)


# --------------------------------------------------------------------------- #
# reviewed / seeded 進度語意（第三輪規格：兩種概念不可混用）
# --------------------------------------------------------------------------- #
def _review_cfg(tmp_name: str = "_tmp_review_dir") -> dict:
    """把寫入導到專案下的暫存目錄，避免測試污染 data/labelled。"""
    import copy

    from trendseg import dataio

    cfg = copy.deepcopy(load_config())
    cfg.setdefault("data", {})["label_dir"] = tmp_name
    return cfg


def _write_sources(cfg: dict, fund: str, sources: list[str], n: int = 3) -> Path:
    """把 n 段（source 照給定清單）寫成該窗口的標注檔，回傳檔案路徑。"""
    from tools import labeler as G

    index = make_index(n * 5)
    segs = L.seed_evenly(index, n, label="range", source=L.MODEL)
    df = L.to_frame(segs, fund)
    df["source"] = sources
    path = G.label_path_for(fund, index[0], index[-1], cfg)
    G.save_labels(df, path)
    return path


def _window_label_path(cfg: dict, fund: str, n: int = 3) -> Path:
    """`_write_sources()` 會寫到的那個路徑（只算路徑，不寫檔）。"""
    from tools import labeler as G

    index = make_index(n * 5)
    return G.label_path_for(fund, index[0], index[-1], cfg)


# --- 合成窗口（一個原始檔＝一個窗口）用的暫存資料集 ------------------------- #
def _nav_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """合成原始淨值檔的內容，欄位同 `data/non_labelled/*.csv`。"""
    nav = pd.Series([100.0 * 1.001**i for i in range(len(index))], index=index)
    ret = nav.pct_change().fillna(0.0) * 100.0
    return pd.DataFrame(
        {
            "Date": [d.strftime("%Y-%m-%d") for d in index],
            "NAV": nav.round(4).to_numpy(),
            "DailyReturn": ret.round(4).to_numpy(),
        }
    )


def _nav_for_segs(index: pd.DatetimeIndex, segs) -> pd.Series:
    """合成與段標籤同向的淨值：`up` 每步 +0.2%、`down` −0.2%、`range` 持平。

    `label_endpoint` 是 error（up 必漲、down 必跌），測試資料的淨值方向就必須
    跟標籤一致；否則測 too_short / 完成流程時會先被方向錯誤擋下，測到別的東西。
    """
    pos = {pd.Timestamp(ts): i for i, ts in enumerate(index)}
    values: list[float] = [float("nan")] * len(index)
    v = 100.0
    for seg in segs:
        step = {"up": 1.002, "down": 0.998}.get(seg.label, 1.0)
        a = pos[pd.Timestamp(seg.start)]
        b = pos[pd.Timestamp(seg.end)]
        for k in range(a, b + 1):
            values[k] = v
            v *= step
    return pd.Series(values, index=index)


def _tmp_base(tmp_name: str) -> Path:
    """暫存根目錄；rmtree 之前必查它真的在專案底下（寫錯一次就刪掉整個工作區）。"""
    p = PROJECT_ROOT / tmp_name
    assert p != PROJECT_ROOT and PROJECT_ROOT in p.parents, p
    return p


def _tmp_window_cfg(tmp_name: str = "_tmp_window_data") -> dict:
    """把 raw / labelled / candidates 全導到專案下的暫存目錄（不碰 data/）。"""
    import copy

    cfg = copy.deepcopy(load_config())
    data = cfg.setdefault("data", {})
    base = Path(tmp_name)
    data["raw_dir"] = str(base / "raw")
    data["label_dir"] = str(base / "labelled")
    data["candidate_dir"] = str(base / "candidates")
    data["retired_dir"] = str(base / "retired_raw")
    return cfg


def _write_window(cfg: dict, fund: str, start: str, end: str) -> tuple[Path, pd.DatetimeIndex]:
    """在暫存 raw_dir 寫一個 `<code>_<s>_<e>.csv` 窗口，回傳 (路徑, 交易日索引)。"""
    from trendseg import dataio

    index = pd.bdate_range(start, end)
    raw_dir = dataio.get_raw_dir(cfg)
    raw_dir.mkdir(parents=True, exist_ok=True)
    name = f"{fund}_{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}.csv"
    path = raw_dir / name
    _nav_frame(index).to_csv(path, index=False, encoding="utf-8-sig")
    return path, index


def _synthetic_labels(index: pd.DatetimeIndex, fund: str, n: int = 3) -> pd.DataFrame:
    """合成一份「已標注」的 7 欄表（n 段、human、首尾釘死）。"""
    return L.to_frame(L.seed_evenly(index, n, label="range", source=L.HUMAN), fund)


@check("reviewed/seeded：全 model 不算 reviewed、任一 model 就算 seeded")
def _() -> None:
    import shutil

    from tools import labeler as G

    cfg = _review_cfg("_tmp_review_dir")
    tmpdir = _tmp_base("_tmp_review_dir")
    try:
        path = _window_label_path(cfg, "TESTX")
        assert G.review_state_of(path) == G.NO_LABEL  # 沒有檔案 → none
        assert _write_sources(cfg, "TESTX", [L.MODEL, L.MODEL, L.MODEL]) == path
        assert G.review_state_of(path) == G.SEEDED, G.review_state_of(path)
        _write_sources(cfg, "TESTX", [L.MODEL_OK, L.MODEL, L.MODEL_OK])
        assert G.review_state_of(path) == G.SEEDED, "只要還有一行 model 就不算審核過"
        _write_sources(cfg, "TESTX", [L.HUMAN, L.HUMAN_EDITED, L.MODEL_OK])
        assert G.review_state_of(path) == G.REVIEWED, G.review_state_of(path)
        # 同檔的另一個窗口是另一個檔：狀態不可互相污染
        other = _window_label_path(cfg, "TESTX", n=6)
        assert other != path, (other, path)
        assert G.review_state_of(other) == G.NO_LABEL, "另一個窗口還沒標，不該跟著變 reviewed"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@check("按 a 全部接受後檔案不再有 model 行 → 由 seeded 變 reviewed")
def _() -> None:
    import shutil

    from tools import labeler as G

    cfg = _review_cfg("_tmp_review_dir2")
    tmpdir = _tmp_base("_tmp_review_dir2")
    try:
        index = make_index(30)
        segs = L.seed_evenly(index, 3, label="range", source=L.MODEL)
        path = _write_sources(cfg, "TESTA", [L.MODEL, L.MODEL, L.MODEL])
        assert G.review_state_of(path) == G.SEEDED
        accepted = L.accept_all(segs).segs
        assert all(s.source != L.MODEL for s in accepted)
        G.save_labels(L.to_frame(accepted, "TESTA"), path)
        assert G.review_state_of(path) == G.REVIEWED
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@check("n/b 跳過 reviewed、停在 seeded（且不含自己）；同檔不同窗口算不同項目")
def _() -> None:
    from tools import labeler as G

    jan = pd.Timestamp("2024-01-01")
    mar = pd.Timestamp("2024-03-01")

    class Probe:
        # 第 0 與第 1 項是同一檔基金的兩個窗口：切換時不可被當成同一項目
        entries = [
            G.WindowEntry("A", Path("A_20240101_20240201.csv"), jan, jan),
            G.WindowEntry("A", Path("A_20240301_20240401.csv"), mar, mar),
            G.WindowEntry("B", Path("B_20240101_20240201.csv"), jan, jan),
            G.WindowEntry("C", Path("C_20240101_20240201.csv"), jan, jan),
            G.WindowEntry("D", Path("D_20240101_20240201.csv"), jan, jan),
        ]
        states: dict[tuple[str, pd.Timestamp], str] = {}
        _next_unreviewed = G.LabelerApp._next_unreviewed

        def _state_of_entry(self, entry) -> str:
            return Probe.states[(entry.fund, entry.start)]

    R, S = G.REVIEWED, G.SEEDED
    keys = [("A", jan), ("A", mar), ("B", jan), ("C", jan), ("D", jan)]

    # A1 審完、A2（同檔另一個窗口）只有種子 → 下一站就是 A2
    Probe.states = {keys[0]: R, keys[1]: S, keys[2]: R, keys[3]: R, keys[4]: R}
    assert Probe()._next_unreviewed(0, 1) == 1, "同檔的另一個窗口就是下一站"
    assert Probe()._next_unreviewed(1, 1) is None, "從 A2 出發不可回自己，其他都 reviewed → None"
    assert Probe()._next_unreviewed(0, -1) == 1, "反向要繞回 A2(seeded)"

    # B1、D1 都只有種子：往前停在 B1，反向繞回 D1
    Probe.states = {keys[0]: R, keys[1]: R, keys[2]: S, keys[3]: R, keys[4]: S}
    assert Probe()._next_unreviewed(0, 1) == 2, "A1 之後應停在 B1(seeded)"
    assert Probe()._next_unreviewed(2, -1) == 4, "反向從 B1 繞回 D1(seeded)"

    Probe.states = {k: R for k in keys}
    assert Probe()._next_unreviewed(0, 1) is None


@check("進度：空白載入／未存檔不算已審核，存檔成功後才 +1")
def _() -> None:
    """回歸測試：空白開始的窗口曾被算成 reviewed，導致進度行多算一格。"""
    import shutil

    from tools import labeler as G

    cfg = _review_cfg("_tmp_progress_state")
    tmpdir = _tmp_base("_tmp_progress_state")
    shutil.rmtree(tmpdir, ignore_errors=True)
    try:
        # 窗口一：真的已審核（檔案在、沒有任何 model 行）
        rev_index = make_index(15)
        _write_sources(cfg, "000901", [L.HUMAN, L.HUMAN, L.HUMAN])
        reviewed_entry = G.WindowEntry(
            "000901", Path("000901.csv"), rev_index[0], rev_index[-1], len(rev_index)
        )
        # 窗口二：還沒有標注檔（空白開始）
        blank_index = make_index(9)
        blank_entry = G.WindowEntry(
            "000902", Path("000902.csv"), blank_index[0], blank_index[-1], len(blank_index)
        )
        assert not blank_entry.label_file(cfg).exists(), blank_entry.label_file(cfg)

        class Var:
            def __init__(self) -> None:
                self.text = ""

            def set(self, value: str) -> None:  # noqa: D401
                self.text = value

        class Probe:
            _state_of_entry = G.LabelerApp._state_of_entry
            _refresh_progress = G.LabelerApp._refresh_progress
            _frame = G.LabelerApp._frame
            save = G.LabelerApp.save

            def _review_gate(self):
                # 這個單元測試沒有真的原始檔（entry.path 不存在），所以只跑純邏輯
                # 那半段；原始檔能不能退休由別的測試（finish）負責。
                return L.window_review_gate(
                    self.segs, self.index, self.cfg, nav=None, fund=self.fund, issues=self.issues
                )

            def refresh_validation(self) -> None:
                self.issues = []

            def flash(self, msg: str) -> None:
                self.msgs.append(msg)

            def _set_status_saved(self, how: str = "存檔", target: Path | None = None) -> None:
                self.saved_how = how
                self.saved_target = target

            def _rel(self, path: Path) -> str:
                return str(path)

        p = Probe()
        p.cfg = cfg
        p.entries = [reviewed_entry, blank_entry]
        p.entry = blank_entry
        p.fund = "000902"
        p.window_name = blank_entry.name
        p.index = blank_index
        p.segs = L.seed_blank(blank_index)
        p.sel = 0
        p.mod_count = 0
        p.dirty = False
        p.memory_from_file = False
        p._extra = None
        p._state_cache = {}
        p.issues = []
        p.msgs = []
        p.var_progress = Var()
        p.var_sources = Var()

        # 空白載入、什麼都還沒改：已審核只能算第一個窗口（1 / 2），不能變 2
        p._refresh_progress()
        assert "已審核 1 / 共 2" in p.var_progress.text, p.var_progress.text
        assert p._state_of_entry(blank_entry) != G.REVIEWED, p._state_of_entry(blank_entry)

        # 改了但沒存：同樣不算已審核
        p.segs = L.seed_evenly(blank_index, 2, label="range", source=L.HUMAN)
        p.dirty = True
        p._refresh_progress()
        assert "已審核 1 / 共 2" in p.var_progress.text, p.var_progress.text

        # 存檔成功 → 才 +1
        assert p.save() is True, p.msgs
        assert blank_entry.label_file(cfg).exists(), blank_entry.label_file(cfg)
        p._refresh_progress()
        assert "已審核 2 / 共 2" in p.var_progress.text, p.var_progress.text
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@check("--list：中文五欄、統計行正確、一列一個窗口、不建立任何 labelled 檔")
def _() -> None:
    import contextlib
    import io

    from tools import labeler as G
    from trendseg import dataio

    cfg = load_config()
    # 使用者可能已經把所有窗口標完 → non_labelled 全空、原始檔都在 retired_raw。
    # 那時只把 cfg 的 raw_dir 指到歸檔目錄（格式相同、只讀），其餘設定不動，
    # `run_list` 走的還是同一條生產路徑，下面的「不寫 labelled」也照樣驗得到。
    if not dataio.list_raw_entries(cfg):
        import copy

        cfg = copy.deepcopy(cfg)
        cfg.setdefault("data", {})["raw_dir"] = str(dataio.get_retired_dir(load_config()))
    before = {p.name for p in dataio.get_label_dir(cfg).glob("*.csv")}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = G.run_list(cfg)
    out = buf.getvalue()
    assert rc == 0, rc
    head = out.splitlines()[0]
    for col in ("代碼", "窗口", "交易日", "狀態", "段數"):
        assert col in head, head
    for text in ("已審核", "已開啟", "只有候選", "未標注"):
        assert text in out, text
    rows = list_rows(out)
    assert len(rows) == len(G.raw_entries(cfg)), (len(rows), len(G.raw_entries(cfg)))
    after = {p.name for p in dataio.get_label_dir(cfg).glob("*.csv")}
    assert before == after, f"--list 不該寫檔：{before} → {after}"


# --------------------------------------------------------------------------- #
# 標注窗口（--start / --end）：裁完之後首尾釘死、窗口外的段不顯示
# --------------------------------------------------------------------------- #
@check("窗口裁切：首段釘在窗口第一天、末段釘在最後一天、窗口外的段被丟掉")
def _() -> None:
    import shutil

    from trendseg.window import window_bounds

    cfg = _tmp_window_cfg("_tmp_clip_window")
    base = _tmp_base("_tmp_clip_window")
    try:
        _path, full = _write_window(cfg, "000901", "2013-12-10", "2026-12-02")
        idx, err = window_bounds(full, "2024-04-01", "2026-12-02")
        assert err == "", err
        assert len(idx) < len(full), "窗口應該真的裁掉東西"

        df = _synthetic_labels(full, "000901")
        segs = L.normalize(L.clip_to_index(L.from_frame(df, scale=L.MAIN), idx), idx)
        assert segs, "裁完不該一段都不剩"
        assert segs[0].start == idx[0], f"首段應釘在 {idx[0]}，實際 {segs[0].start}"
        assert segs[-1].end == idx[-1], f"末段應釘在 {idx[-1]}，實際 {segs[-1].end}"
        assert len(segs) < len(df), f"窗口外的段應被丟掉：{len(segs)} vs {len(df)}"
        assert all(idx[0] <= s.start and s.end <= idx[-1] for s in segs), "不該有段露在窗口外"
        assert_tiling(segs, idx)  # 無空隙 / 無重疊 / 覆蓋整個窗口

        frame = L.to_frame(segs, "000901")
        starts = pd.to_datetime(frame["start_date"])
        ends = pd.to_datetime(frame["end_date"])
        assert starts.min() == idx[0] and ends.max() == idx[-1]
        assert (starts >= idx[0]).all() and (ends <= idx[-1]).all(), "存檔內容不該超出窗口"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("resolve_window：命中回整個窗口；start>end / 格式錯 / 找不到基金 / 單日窗口都回繁中錯誤")
def _() -> None:
    import shutil

    from tools import labeler as G
    from trendseg import dataio

    cfg = load_config()
    # 不要硬編某檔：資料會被「標注完成後自動刪除 raw」移走，
    # 挑一個現存最長的窗口就足夠驗「整檔窗口」行為。
    entries = dataio.list_raw_entries(cfg)
    if not entries:
        # 全部窗口都標完、raw 已歸檔 → 改驗 retired_raw 的歸檔檔（格式完全相同）：
        # 只把 cfg 的 raw_dir 指過去，標注／候選目錄等其餘設定不動。
        import copy

        cfg = copy.deepcopy(cfg)
        cfg.setdefault("data", {})["raw_dir"] = str(dataio.get_retired_dir(load_config()))
        entries = dataio.list_raw_entries(cfg)
    assert entries, "data/non_labelled 與 data/retired_raw 都沒有任何檔案，無法驗 resolve_window"
    pick = max(entries, key=lambda e: e.days)
    # 同一檔基金可能有多個 raw 窗口（161725 就有 5 個）：用 pick 自己的起訖去解，
    # 才驗得到「這個檔名 = 這個窗口」。檔名邊界不一定是交易日（例如 2022-05-01），
    # 所以實際索引只要求在檔名區間內、且兩端差距不超過一週。
    entry, index, err = G.resolve_window(
        pick.fund, f"{pick.start:%Y-%m-%d}", f"{pick.end:%Y-%m-%d}", cfg
    )
    assert err == "" and entry is not None and index is not None, err
    assert entry.path == pick.path, (entry.path, pick.path)
    assert index[0] >= entry.start and index[-1] <= entry.end, (index[0], index[-1])
    assert index[0] - entry.start <= pd.Timedelta(days=7), (index[0], entry.start)
    assert entry.end - index[-1] <= pd.Timedelta(days=7), (entry.end, index[-1])
    assert len(index) > 100, "整檔窗口應該有上百個交易日"

    for start, end, needle in (
        ("2025-01-01", "2024-01-01", "晚於"),
        ("2024/01/01", None, "格式錯誤"),
    ):
        got, idx, msg = G.resolve_window(pick.fund, start, end, cfg)
        assert got is None and idx is None, f"{start}..{end} 應被拒"
        assert needle in msg, msg
    got, idx, msg = G.resolve_window("999999", None, None, cfg)
    assert got is None and idx is None and "找不到基金" in msg, msg

    # 只有一個交易日的窗口：載入了也沒東西可切
    tmpcfg = _tmp_window_cfg("_tmp_one_day")
    base = _tmp_base("_tmp_one_day")
    try:
        _write_window(tmpcfg, "000902", "2024-01-01", "2024-01-01")
        got, idx, msg = G.resolve_window("000902", None, None, tmpcfg)
        assert got is None and idx is None, msg
        assert "只有 1 個交易日" in msg, msg
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("既有標注跨窗口邊界：outside_counts 計數、_clip_extra 夾到端點不整段丟")
def _() -> None:
    import shutil

    from tools import labeler as G
    from trendseg.window import outside_counts

    tmpcfg = _tmp_window_cfg("_tmp_cross_window")
    base = _tmp_base("_tmp_cross_window")
    try:
        _path, full = _write_window(tmpcfg, "000903", "2013-12-10", "2026-12-02")
        cut = pd.Timestamp("2024-04-01")
        win_end = pd.Timestamp("2026-11-01")
        pos = int(full.get_indexer([cut], method="bfill")[0])
        # 第 1 段整段在窗口左邊、第 2 段跨過左邊界又超到右邊界外 → (1, 1)
        segs = [
            L.Segment(full[0], full[pos - 3], label="up", source=L.HUMAN),
            L.Segment(full[pos - 2], full[-1], label="down", source=L.HUMAN),
        ]
        df = L.to_frame(segs, "000903")
        idx = full[(full >= cut) & (full <= win_end)]
        assert len(idx) < len(full)
        outside, clipped = outside_counts(df, idx)
        assert (outside, clipped) == (1, 1), f"應是 1 段全在外、1 段跨邊界：({outside}, {clipped})"

        class _Fake:
            index = idx

        extra = pd.DataFrame(
            [
                {  # 整段在窗口外 → 丟掉
                    "fund": "000903",
                    "start_date": pd.Timestamp("2013-12-10"),
                    "end_date": pd.Timestamp("2014-01-01"),
                    "label": "up",
                    "scale": "sub",
                    "source": L.HUMAN,
                    "note": "",
                },
                {  # 跨左邊界 → 起日夾到窗口第一天
                    "fund": "000903",
                    "start_date": pd.Timestamp("2024-03-01"),
                    "end_date": pd.Timestamp("2024-05-01"),
                    "label": "down",
                    "scale": "sub",
                    "source": L.HUMAN,
                    "note": "",
                },
            ],
            columns=COLUMNS,
        )
        kept = G.LabelerApp._clip_extra(_Fake(), extra)
        assert kept is not None and len(kept) == 1, kept
        assert pd.Timestamp(kept.iloc[0]["start_date"]) == idx[0], kept.iloc[0].to_dict()
        assert pd.Timestamp(kept.iloc[0]["end_date"]) == pd.Timestamp("2024-05-01")
        assert L.HUMAN == kept.iloc[0]["source"], "裁切不該動 source（不能假裝人審過）"

        only_outside = extra.iloc[[0]]
        assert G.LabelerApp._clip_extra(_Fake(), only_outside) is None
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("--list 一列一窗口、--raw 進得了 argparse、預設常數只有一份")
def _() -> None:
    import contextlib
    import io
    import shutil

    from tools import labeler as G
    from trendseg.window import DEFAULT_START

    assert DEFAULT_START == "2024-01-01", DEFAULT_START
    assert G.DEFAULT_START == DEFAULT_START, "labeler 要用同一個預設常數，不可自己硬寫"

    args = G._parse_args(["--fund", "000369", "--start", "2024-01-01", "--end", "2025-01-01"])
    assert (args.start, args.end) == ("2024-01-01", "2025-01-01"), args
    args = G._parse_args(["--list"])
    assert args.start is None and args.end is None
    assert G._parse_args(["--raw", "x.csv"]).raw == "x.csv"

    cfg = _tmp_window_cfg("_tmp_list_windows")
    base = _tmp_base("_tmp_list_windows")
    try:
        # 同一檔兩個窗口 + 另一檔一個窗口 → 三列（同檔不同窗口不可併成一列）
        _write_window(cfg, "000700", "2024-01-02", "2024-06-28")
        _write_window(cfg, "000700", "2024-07-01", "2024-12-31")
        _write_window(cfg, "000701", "2024-01-02", "2024-03-29")
        entries = G.raw_entries(cfg)
        assert len(entries) == 3, [(e.fund, e.window) for e in entries]

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = G.run_list(cfg)
        out = buf.getvalue()
        assert rc == 0, rc
        body = list_rows(out)
        assert len(body) == 3, body
        assert sum(1 for ln in body if ln.startswith("000700")) == 2, body
        assert any("2024-01-02..2024-06-28" in ln for ln in body), body
        assert any("2024-07-01..2024-12-31" in ln for ln in body), body
        assert DEFAULT_START in out.splitlines()[-1], out.splitlines()[-1]
    finally:
        shutil.rmtree(base, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 空白開始 / blank 來源 / 邊界拖曳 / 框選建段 / 短窗口自適應
# --------------------------------------------------------------------------- #
@check("seed_blank：只有一段、source=blank、覆蓋整個窗口")
def _() -> None:
    index = make_index(80)
    segs = L.seed_blank(index)
    assert len(segs) == 1, segs
    seg = segs[0]
    assert seg.source == L.BLANK, seg.source
    assert seg.label == "range", seg.label
    assert (seg.start, seg.end) == (index[0], index[-1]), (seg.start, seg.end)
    assert L.seg_days(index, seg) == len(index)
    assert_tiling(segs, index)


@check("blank 段存檔時轉成 human（SOURCES 沒有 blank，寫進去會 bad_enum）")
def _() -> None:
    index = make_index(40)
    df = L.to_frame(L.seed_blank(index), "TEST000001")
    assert df["source"].tolist() == [L.HUMAN], df["source"].tolist()
    assert set(df["source"]) <= set(SOURCES), df["source"].tolist()  # 不可把 blank 寫進檔案
    issues = validate(df, index, load_config())
    assert [i for i in issues if i.code == "bad_enum"] == [], [str(i) for i in issues]
    back = L.from_frame(df)
    assert [s.source for s in back] == [L.HUMAN], [s.source for s in back]


@check("from_frame：未知 source（例如 blank）回退成 default_source")
def _() -> None:
    index = make_index(40)
    df = L.to_frame(thirds(index), "TEST000001")
    df["source"] = "blank"  # 模擬舊版或手改過的檔案
    back = L.from_frame(df, default_source=L.HUMAN)
    assert [s.source for s in back] == [L.HUMAN] * 3, [s.source for s in back]
    assert_tiling(back, index)


@check("check_tiling 接受 blank（記憶體狀態合法，只是不落地）")
def _() -> None:
    index = make_index(60)
    assert L.check_tiling(L.seed_blank(index), index) == []
    mixed = [L.Segment(index[0], index[29], "up", source=L.BLANK),
             L.Segment(index[30], index[-1], "range", source=L.HUMAN)]
    assert L.check_tiling(mixed, index) == []


@check("空白段設標籤後就上色（source 不再是 blank）")
def _() -> None:
    index = make_index(50)
    res = L.set_label(L.seed_blank(index), index, 0, "up")
    assert res.changed, res.msg
    assert res.segs[0].label == "up", res.segs[0].label
    assert res.segs[0].source != L.BLANK, res.segs[0].source
    assert L.to_frame(res.segs, "TEST000002")["source"].tolist() == [L.HUMAN_EDITED]


@check("move_boundary：界線拖到指定日，左右兩段同步推移")
def _() -> None:
    index = make_index(90)
    segs = thirds(index)
    a = len(index) // 3
    day = index[a + 3]
    res = L.move_boundary(segs, index, 0, day)
    assert res.changed, res.msg
    out = res.segs
    assert out[0].end == day, out[0].end
    assert out[1].start == index[a + 4], out[1].start
    assert (out[0].source, out[1].source) == (L.HUMAN_EDITED, L.HUMAN_EDITED)
    assert_tiling(out, index)
    # 拖到同一格不算改動（避免每次點擊都塞一筆 undo）
    assert not L.move_boundary(out, index, 0, day).changed


@check("move_boundary：拖過頭會夾在左右兩段之內，不會挖出空隙")
def _() -> None:
    index = make_index(90)
    a, b = len(index) // 3, 2 * len(index) // 3
    segs = thirds(index)
    # 往右拖過頭：夾在第二段 end 的前一格，第二段仍留得到 days
    res = L.move_boundary(segs, index, 0, index[-1])
    assert res.changed, res.msg
    assert res.segs[0].end == index[b - 1], res.segs[0].end
    assert res.segs[1].start == index[b], res.segs[1].start
    assert_tiling(res.segs, index)
    # 往左拖過頭：夾在第一段 start，兩段都至少留 1 天
    res = L.move_boundary(segs, index, 0, index[0])
    assert res.changed, res.msg
    assert res.segs[0].end == index[0], res.segs[0].end
    assert res.segs[1].start == index[1], res.segs[1].start
    assert_tiling(res.segs, index)


@check("move_boundary：不合法的段索引 / 非交易日都被拒絕")
def _() -> None:
    index = make_index(60)
    segs = thirds(index)
    assert not L.move_boundary(segs, index, 9, index[10]).changed
    assert not L.move_boundary(segs, index, -1, index[10]).changed
    assert not L.move_boundary(segs, index, len(segs) - 1, index[10]).changed  # 最後一段沒有右鄰
    saturday = pd.Timestamp("2024-02-03")  # bdate_range 不含週末
    assert not L.move_boundary(segs, index, 0, saturday).changed
    assert_tiling(segs, index)


@check("apply_range：在空白畫布上框選一段（先切再上色）")
def _() -> None:
    index = make_index(80)
    res = L.apply_range(L.seed_blank(index), index, index[10], index[20], label="up")
    assert res.changed, res.msg
    out = res.segs
    assert [s.label for s in out] == ["range", "up", "range"], [s.label for s in out]
    assert out[1].source in (L.HUMAN, L.HUMAN_EDITED), out[1].source
    assert all(s.source != L.BLANK for s in out), "框選後畫布就要開始上色"
    assert_tiling(out, index)


@check("apply_range：跨既有段時先切再套用，tiling 仍連續")
def _() -> None:
    index = make_index(90)
    segs = thirds(index)
    lo, hi = index[5], index[len(index) - 6]
    res = L.apply_range(segs, index, lo, hi, label="down")
    assert res.changed, res.msg
    out = res.segs
    assert_tiling(out, index)
    inside = [s for s in out if s.start >= lo and s.end <= hi]
    assert inside, "區間內至少要有一段"
    assert all(s.label == "down" for s in inside), [s.label for s in inside]
    assert all(s.source != L.MODEL for s in inside), "框過的段不能再是 model"
    assert out[0].label == "up", out[0].label  # 區間外不受影響
    assert out[-1].label == "range", out[-1].label


@check("apply_range：未知標籤直接拒絕（不要靜默塞一個壞值進畫面）")
def _() -> None:
    index = make_index(40)
    segs = thirds(index)
    try:
        L.apply_range(segs, index, index[5], index[9], label="sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("label=sideways 應該丟 ValueError")


@check("effective_min_len：短窗口自動放寬（config 10 日；< 120 日窗口才放寬）")
def _() -> None:
    # 下限 = min(配置值, max(5, n // 12))；配置值是 up/down 的 10 日硬下限
    assert L.effective_min_len(164) == 10, L.effective_min_len(164)  # 164//12=13 > 10
    assert L.effective_min_len(500) == 10, L.effective_min_len(500)
    assert L.effective_min_len(120) == 10, L.effective_min_len(120)  # 剛好不放寬
    assert L.effective_min_len(119) == 9, L.effective_min_len(119)  # 119//12=9 → 放寬
    assert L.effective_min_len(96) == 8, L.effective_min_len(96)
    assert L.effective_min_len(30) == 5, L.effective_min_len(30)
    assert L.effective_min_len(1) == 5, L.effective_min_len(1)
    assert L.effective_min_len(164, cfg_value=8) == 8, "配置更嚴時不該放大下限"
    assert L.effective_min_len(0) == 5, L.effective_min_len(0)


@check("adaptive_cfg 只改複本，不會就地改寫 config.toml 的設定")
def _() -> None:
    cfg = load_config()
    before = int(cfg["scale"]["main"]["min_len"])
    warn_before = int(cfg["scale"]["main"]["warn_len"])
    local = L.adaptive_cfg(cfg, 96)
    assert local is not cfg
    # config 的 min_len 已經是 5（下限地板），任何窗口都不會再放寬；
    # 若有人把 config 調回 10，96 日窗口應該回到 8。
    assert int(local["scale"]["main"]["min_len"]) == min(before, 8), local["scale"]["main"]
    assert int(cfg["scale"]["main"]["min_len"]) == before, "原 cfg 被就地改寫了"
    assert int(local["scale"]["main"]["warn_len"]) == warn_before == 20, (
        "短窗口只放寬硬下限，warn_len（建議 20 日）不該被改掉"
    )
    assert int(L.adaptive_cfg(None, 60)["scale"]["main"]["min_len"]) == 5

    # 機制本身（放寬到 5 日地板）用顯式 base=10 的 cfg 驗，不受 config 預設影響。
    ten = {"scale": {"main": {"min_len": 10, "warn_len": 20}}}
    assert int(L.adaptive_cfg(ten, 96)["scale"]["main"]["min_len"]) == 8
    assert int(L.adaptive_cfg(ten, 60)["scale"]["main"]["min_len"]) == 5
    assert int(ten["scale"]["main"]["min_len"]) == 10, "原 cfg 被就地改寫了"


def _short_window() -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.Series]:
    """短窗口：96 個交易日切 10 段（每段 6 日，最後一段 42 日）。

    96 // 12 = 8 < config 的 10，所以本窗口的下限會被放寬成 8 日。
    """
    index = make_index(96)
    sizes = [6, 6, 6, 6, 6, 6, 6, 6, 6, 42]
    assert sum(sizes) == len(index), (sum(sizes), len(index))
    segs, pos = [], 0
    for k, size in enumerate(sizes):
        segs.append(
            L.Segment(
                index[pos],
                index[pos + size - 1],
                label=("up", "down", "range")[k % 3],
                source=L.HUMAN,
            )
        )
        pos += size
    nav = _nav_for_segs(index, segs)
    return L.to_frame(segs, "TESTSHORT"), index, nav


@check("validate_window：短窗口下限被放寬時，6 日段的 too_short 降級成 warn")
def _() -> None:
    import copy

    df, index, nav = _short_window()
    # 機制測試：固定舊的 10 日基準，才看得到「短窗口放寬到 8」的行為。
    cfg = copy.deepcopy(load_config())
    cfg["scale"]["main"]["min_len"] = 10
    raw_err = [i for i in validate(df, index, cfg, nav=nav) if i.code == "too_short" and i.is_error]
    assert raw_err, "前提：用 10 日下限，6 日的 up/down 是 too_short error"
    issues, min_len = L.validate_window(df, index, cfg, nav=nav)
    assert min_len == 8, min_len
    short = [i for i in issues if i.code == "too_short"]
    assert short, [str(i) for i in issues]
    assert all(not i.is_error for i in short), [str(i) for i in short]
    assert all("本窗口下限 8 日" in i.msg for i in short), short[0].msg
    assert [i for i in issues if i.is_error] == [], [str(i) for i in issues if i.is_error]


@check("validate_window：長窗口下限沒放寬，too_short 維持 error（6 日的 up）")
def _() -> None:
    index = make_index(600)
    sizes = [6, 294, 300]
    assert sum(sizes) == len(index), (sum(sizes), len(index))
    segs, pos = [], 0
    for k, size in enumerate(sizes):
        segs.append(
            L.Segment(
                index[pos],
                index[pos + size - 1],
                label=("up", "down", "range")[k % 3],
                source=L.HUMAN,
            )
        )
        pos += size
    df = L.to_frame(segs, "TESTLONG")
    import copy

    nav = pd.Series([100.0 * 1.001**i for i in range(len(index))], index=index)
    cfg = copy.deepcopy(load_config())
    cfg["scale"]["main"]["min_len"] = 10  # 機制測試：固定舊的 10 日基準
    base = int(cfg["scale"]["main"]["min_len"])
    issues, min_len = L.validate_window(df, index, cfg, nav=nav)
    assert min_len == base == 10, (min_len, base)
    short = [i for i in issues if i.code == "too_short"]
    assert short, f"6 日短於 {base} 日，應該報 too_short：{[str(i) for i in issues]}"
    assert all(i.is_error for i in short), [str(i) for i in short]
    assert all("僅提示" not in i.msg for i in short), short[0].msg
    assert not [i for i in issues if i.code == "short_advice"], (
        "error 優先，同一段不該同時給 short_advice"
    )


@check("validate_window：結構錯誤（gap）不會因為短窗口被降級")
def _() -> None:
    df, index, nav = _short_window()
    holed = df.drop(index=df.index[3]).reset_index(drop=True)
    issues, _min_len = L.validate_window(holed, index, load_config(), nav=nav)
    codes = {(i.code, i.is_error) for i in issues}
    assert ("gap", True) in codes, codes


@check("validate：12 日的 up 在長窗口只給 short_advice warn，p 仍可接受")
def _() -> None:
    index = make_index(600)
    segs = [
        L.Segment(index[0], index[11], "up", source=L.MODEL),  # 12 日：10 <= n < 20
        L.Segment(index[12], index[311], "range", source=L.HUMAN),
        L.Segment(index[312], index[-1], "down", source=L.HUMAN),
    ]
    df = L.to_frame(segs, "TESTSHORTADV")
    cfg = load_config()
    issues, min_len = L.validate_window(df, index, cfg)
    assert min_len == int(cfg["scale"]["main"]["min_len"]), min_len
    assert [i for i in issues if i.is_error] == [], [str(i) for i in issues if i.is_error]
    adv = [i for i in issues if i.code == "short_advice"]
    assert len(adv) == 1, [str(i) for i in issues]
    assert adv[0].row == 0 and not adv[0].is_error, adv[0]
    assert "建議 ≥ 20" in adv[0].msg and "僅提示" not in adv[0].msg, adv[0].msg
    accepted = L.accept_one(segs, 0)
    assert accepted.changed, "12 日的 up 只是提示，按 p 應該還是可以接受"
    assert accepted.segs[0].source == L.MODEL_OK, accepted.segs[0].source


@check("validate：1 日的 range 完全合法（無 issue、p 也能接受）")
def _() -> None:
    index = make_index(400)
    segs = [
        L.Segment(index[0], index[298], "up", source=L.MODEL),
        L.Segment(index[299], index[299], "range", source=L.MODEL),  # 1 日 range
        L.Segment(index[300], index[-1], "down", source=L.MODEL),
    ]
    df = L.to_frame(segs, "TESTONEDAY")
    issues = validate(df, index, load_config())
    assert [i for i in issues if i.row == 1] == [], [str(i) for i in issues]
    assert not [i for i in issues if i.is_error], [str(i) for i in issues]
    assert not [i for i in issues if i.code in ("too_short", "short_advice")], [
        str(i) for i in issues
    ]
    accepted = L.accept_one(segs, 1)
    assert accepted.changed, "1 日的 range 也該能按 p 接受"
    assert accepted.segs[1].source == L.MODEL_OK, accepted.segs[1].source


@check("labeler：來源常數、狀態文字、--source 參數（預設 auto 依序挑檔）")
def _() -> None:
    from tools import labeler as G

    assert G.SOURCE_BLANK == "blank" == L.BLANK
    assert (G.SOURCE_LABELLED, G.SOURCE_CANDIDATES) == ("labelled", "candidates")
    assert G.SOURCE_PROGRESS == "progress", G.SOURCE_PROGRESS
    # 五種來源：auto 不是檔案狀態，只是「開檔時自己挑」的入口
    assert set(G.SOURCE_TEXT) == {
        G.SOURCE_AUTO,
        G.SOURCE_BLANK,
        G.SOURCE_LABELLED,
        G.SOURCE_PROGRESS,
        G.SOURCE_CANDIDATES,
    }, set(G.SOURCE_TEXT)
    assert G._parse_args([]).source == G.SOURCE_AUTO, "預設應該自動挑來源"
    for src in (G.SOURCE_BLANK, G.SOURCE_LABELLED, G.SOURCE_PROGRESS, G.SOURCE_CANDIDATES):
        assert G._parse_args(["--source", src]).source == src, src
    # 底部提示只留一行短句（完整按鍵表搬到 F1 視窗，見下面「介面文案」那組）
    assert G.HINT == L.HINT_SHORT, G.HINT
    assert len(G.HINT) <= 90, len(G.HINT)
    assert "F1" in G.HINT and "Ctrl+S" in G.HINT and "Ctrl+E" in G.HINT, G.HINT


@check("labeler：main() 要把 --source 傳給 load_entry（否則 blank 被 auto 蓋掉）")
def _() -> None:
    import ast
    from pathlib import Path

    tree = ast.parse(Path("tools/labeler.py").read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [
        n for n in ast.walk(main)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "load_entry"
    ]
    assert calls, "main 要呼叫 app.load_entry"
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert kw.get("source") is not None, "load_entry 呼叫缺少 source=..."
    src = kw["source"]
    assert isinstance(src, ast.Attribute) and src.attr == "source", ast.dump(src)


@check("labeler：標籤中文對照與滑鼠容差常數")
def _() -> None:
    from tools import labeler as G

    assert G.LABEL_TEXT == {"up": "上漲", "down": "下跌", "range": "區間"}, G.LABEL_TEXT
    assert all(G.LABEL_BY_TEXT[text] == label for label, text in G.LABEL_TEXT.items())
    assert set(G.LABEL_COLORS) == set(LABELS), G.LABEL_COLORS
    assert G.BOUNDARY_TOL_PX >= 4, G.BOUNDARY_TOL_PX
    assert G.MIN_VISIBLE_BARS == 30, G.MIN_VISIBLE_BARS


@check("label_path_for：標注檔名是 <code>_<起日>_<迄日>.csv，且落在 labelled 目錄")
def _() -> None:
    from tools import labeler as G
    from trendseg import dataio

    cfg = load_config()
    p = G.label_path_for("024973", "2025-08-01", "2026-12-04", cfg)
    assert p.name == "024973_20250801_20261204.csv", p.name
    assert p.parent == dataio.get_label_dir(cfg), p.parent
    # 時間戳輸入也要正規化成 YYYYMMDD（--start 給字串、GUI 給 Timestamp）
    q = G.label_path_for(
        "024973", pd.Timestamp("2025-08-01"), pd.Timestamp("2026-12-04 00:00"), cfg
    )
    assert q == p, (q, p)
    assert G.label_filename("024973", "2025-08-01", "2026-12-04") == p.name
    assert G.raw_filename("024973", "2025-08-01", "2026-12-04") == p.name
    assert G.candidate_path_for("024973", "2025-08-01", "2026-12-04", cfg).name == p.name
    assert G.draft_path("024973", "2025-08-01", "2026-12-04", cfg).name == p.name
    assert G.draft_path("024973", "2025-08-01", "2026-12-04", cfg).parent.name == ".autosave"
    # 資料層契約（另一個 agent 提供）與本檔算出來的路徑一致
    contract = getattr(dataio, "label_path_for", None)
    if callable(contract):
        assert Path(contract("024973", "2025-08-01", "2026-12-04", cfg)) == p, contract(
            "024973", "2025-08-01", "2026-12-04", cfg
        )


@check("label_path_for：cfg 的 label_dir 覆寫會改寫標注/草稿/候選路徑，--label-dir 有解析")
def _() -> None:
    import copy

    from tools import labeler as G
    from trendseg import dataio

    cfg = copy.deepcopy(load_config())
    override = Path(dataio.PROJECT_ROOT) / "data" / ".tmp_labeldir_test"
    cfg.setdefault("data", {})["label_dir"] = str(override)
    p = G.label_path_for("600519", "2020-01-02", "2020-12-31", cfg)
    assert p.parent == override, p.parent
    assert G.draft_path("600519", "2020-01-02", "2020-12-31", cfg).parent == override.parent / ".autosave"
    # 參數解析：--label-dir 是路徑字串，預設 None。
    ns = G._parse_args(["--raw", "x.csv", "--label-dir", str(override), "--source", "blank"])
    assert ns.label_dir == str(override), ns.label_dir
    assert ns.source == "blank", ns.source
    assert G._parse_args(["--raw", "x.csv"]).label_dir is None


@check("find_raw_window：命中該窗口、沒給窗口取最新、找不到回 None")
def _() -> None:
    import shutil

    from tools import labeler as G
    from trendseg import dataio

    cfg = _tmp_window_cfg("_tmp_find_raw")
    base = _tmp_base("_tmp_find_raw")
    try:
        w1, i1 = _write_window(cfg, "000800", "2024-01-02", "2024-06-28")
        w2, i2 = _write_window(cfg, "000800", "2024-07-01", "2024-12-31")

        hit = G.find_raw_window("000800", "2024-07-01", "2024-12-31", cfg)
        assert hit is not None and hit.path == w2, hit
        assert (hit.start, hit.end) == (pd.Timestamp("2024-07-01"), pd.Timestamp("2024-12-31")), hit
        assert hit.days == len(i2), (hit.days, len(i2))

        # 只給起日：落在哪個窗口就給哪個
        assert G.find_raw_window("000800", "2024-02-01", cfg=cfg).path == w1
        # 完全沒給窗口：取最新那個
        assert G.find_raw_window("000800", cfg=cfg).path == w2
        # 比所有窗口都晚的請求：仍回到最新的窗口（由呼叫端判斷要不要調日期）
        assert G.find_raw_window("000800", "2030-01-01", "2030-12-31", cfg).path == w2
        # 這個目錄沒有那檔基金 → None（呼叫端負責印中文錯誤並 exit 2）
        assert G.find_raw_window("000899", cfg=cfg) is None

        # 資料層 find_raw 的契約：有就用，答案要跟我們的一致
        finder = getattr(dataio, "find_raw", None)
        if callable(finder):
            assert Path(finder("000800", "2024-07-01", "2024-12-31", cfg)) == w2
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("--raw：直接指定原始檔（優先於 --fund），基金與窗口取自檔名")
def _() -> None:
    import shutil

    from tools import labeler as G

    cfg = _tmp_window_cfg("_tmp_raw_arg")
    base = _tmp_base("_tmp_raw_arg")
    try:
        path, index = _write_window(cfg, "000810", "2024-01-02", "2024-06-28")
        entry = G.entry_from_raw_path(path, cfg)
        assert entry is not None, path
        assert entry.fund == "000810", entry.fund
        assert (entry.start, entry.end) == (
            pd.Timestamp("2024-01-02"),
            pd.Timestamp("2024-06-28"),
        ), entry
        assert entry.path == path and entry.days == len(index), (entry.path, entry.days)
        assert entry.label_file(cfg).name == "000810_20240102_20240628.csv"

        # 相對路徑也吃（以專案根為基準）
        rel = path.relative_to(PROJECT_ROOT)
        assert G.entry_from_raw_path(str(rel), cfg) is not None, rel
        # 不存在的檔 / 傳目錄 → None（不炸 traceback）
        assert G.entry_from_raw_path(path.with_name("000810_20990101_20991231.csv"), cfg) is None
        assert G.entry_from_raw_path(base, cfg) is None

        # --raw 優先於 --fund：--fund 給一個不存在的代碼也照 --raw 走
        got, idx, err = G.resolve_window("999999", None, None, cfg, raw=path)
        assert err == "", err
        assert got is not None and got.path == path, got
        assert idx is not None and len(idx) == len(index)

        bad, bad_idx, bad_err = G.resolve_window(
            "000810", None, None, cfg, raw="no_such_window.csv"
        )
        assert bad is None and bad_idx is None, (bad, bad_idx)
        assert "找不到原始淨值檔" in bad_err, bad_err
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("存檔路徑＝<code>_<s>_<e>.csv：寫進去再讀回來，窗口與段數一致")
def _() -> None:
    import shutil

    from tools import labeler as G

    cfg = _tmp_window_cfg("_tmp_save_window")
    base = _tmp_base("_tmp_save_window")
    try:
        _raw, index = _write_window(cfg, "000820", "2024-01-02", "2024-06-28")
        entry = G.find_raw_window("000820", "2024-01-02", "2024-06-28", cfg)
        assert entry is not None
        target = entry.label_file(cfg)
        assert target.name == "000820_20240102_20240628.csv", target.name
        assert target.parent == base / "labelled", target

        segs = L.seed_evenly(index, 3, label="range", source=L.MODEL)
        G.save_labels(L.to_frame(segs, entry.fund), target)
        assert target.exists(), target
        back = load_labels(target)
        assert len(back) == 3, len(back)
        starts = pd.to_datetime(back["start_date"])
        ends = pd.to_datetime(back["end_date"])
        assert starts.min() == index[0] and ends.max() == index[-1]
        assert G.review_state_of(target) == G.SEEDED, "全 model 仍是 seeded（沒人審過）"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("同檔兩個窗口各有各的標注檔與草稿（切窗口不會互相覆蓋）")
def _() -> None:
    import shutil

    from tools import labeler as G

    cfg = _tmp_window_cfg("_tmp_two_windows")
    base = _tmp_base("_tmp_two_windows")
    try:
        w1, i1 = _write_window(cfg, "000830", "2024-01-02", "2024-06-28")
        w2, _i2 = _write_window(cfg, "000830", "2024-07-01", "2024-12-31")
        e1 = G.find_raw_window("000830", "2024-01-02", "2024-06-28", cfg)
        e2 = G.find_raw_window("000830", "2024-07-01", "2024-12-31", cfg)
        assert e1 is not None and e2 is not None and e1 != e2, (e1, e2)
        assert e1.path == w1 and e2.path == w2
        assert len(G.raw_entries(cfg)) == 2, "同檔兩個窗口要算兩個項目"

        lp1, lp2 = e1.label_file(cfg), e2.label_file(cfg)
        assert lp1 != lp2, (lp1, lp2)
        assert lp1.name == "000830_20240102_20240628.csv", lp1.name
        assert lp2.name == "000830_20240701_20241231.csv", lp2.name
        dp1 = G.draft_path("000830", e1.start, e1.end, cfg)
        dp2 = G.draft_path("000830", e2.start, e2.end, cfg)
        assert dp1 != dp2, (dp1, dp2)

        # 標其中一個窗口：另一個窗口的狀態不受影響
        G.save_labels(
            L.to_frame(L.seed_evenly(i1, 2, label="up", source=L.HUMAN), "000830"), lp1
        )
        assert G.review_state_of(lp1) == G.REVIEWED
        assert G.review_state_of(lp2) == G.NO_LABEL, "另一個窗口還沒標，不該跟著變 reviewed"
        assert e1.status(cfg) == G.REVIEWED and e2.status(cfg) == G.NO_LABEL
    finally:
        shutil.rmtree(base, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 12. 介面文案：tooltip / F1 說明 / 底部短句 / 工具列寬度
# --------------------------------------------------------------------------- #
@check("TOOLTIPS：覆蓋全部 9 個 key、值非空且 <= 120 字、最多 3 行")
def _() -> None:
    assert set(L.TOOLTIPS) == set(L.TOOLTIP_KEYS), set(L.TOOLTIPS) ^ set(L.TOOLTIP_KEYS)
    assert len(L.TOOLTIPS) == 9, len(L.TOOLTIPS)
    # 兩顆新按鈕一定要有 tooltip（沒寫等於使用者只能靠猜）
    assert {"save", "finish"} <= set(L.TOOLTIPS), set(L.TOOLTIPS)
    assert L.tooltip_for("save") == L.TOOLTIPS["save"]
    assert L.tooltip_for("finish") == L.TOOLTIPS["finish"]
    for key, text in L.TOOLTIPS.items():
        assert isinstance(text, str) and text.strip(), key
        assert len(text) <= 120, (key, len(text))
        assert text.count("\n") <= 2, (key, "最多 3 行")


@check("HELP_LINES：至少 12 條、每條兩欄都非空、分類不只一種")
def _() -> None:
    assert isinstance(L.HELP_LINES, tuple), type(L.HELP_LINES)
    assert len(L.HELP_LINES) >= 12, len(L.HELP_LINES)
    cats = set()
    for item in L.HELP_LINES:
        assert isinstance(item, tuple) and len(item) == 2, item
        cat, desc = item
        assert isinstance(cat, str) and cat.strip(), item
        assert isinstance(desc, str) and desc.strip(), item
        cats.add(cat)
    assert len(cats) >= 3, cats
    assert "滑鼠" in cats, "滑鼠用法一定要在 F1 視窗裡"


@check("tooltip_for：未知 key 回空字串、已知 key 回原文")
def _() -> None:
    assert L.tooltip_for("nope") == ""
    assert L.tooltip_for("") == ""
    assert L.tooltip_for("zoom") == L.TOOLTIPS["zoom"]
    assert L.tooltip_for("help") == L.TOOLTIPS["help"]


@check("底部短句：<= 90 字元、單行、含最常用快捷鍵、labeler.HINT 同步")
def _() -> None:
    from tools import labeler as G

    assert len(L.HINT_SHORT) <= 90, len(L.HINT_SHORT)
    assert "\n" not in L.HINT_SHORT, "底部只留一行"
    for token in ("↑↓", "Ctrl+S", "F1"):
        assert token in L.HINT_SHORT, token
    assert G.HINT == L.HINT_SHORT, (G.HINT, L.HINT_SHORT)
    assert len(L.HINT_TOOLTIP) > 0 and "\n" in L.HINT_TOOLTIP


@check("工具列寬度模型：1280 與 1024 都放得下、每列元件都宣告寬度")
def _() -> None:
    assert L.toolbar_fits(1280), L.toolbar_required_width_px()
    assert L.toolbar_required_width_px() + L.TOOLBAR_MARGIN_PX <= 1280
    assert not L.toolbar_fits(500), "500 寬應該放不下（模型要真的有在判斷）"
    assert len(L.TOOLBAR_ROWS) == 2, L.TOOLBAR_ROWS
    seen = set()
    for row in L.TOOLBAR_ROWS:
        for key in row:
            assert key in L.TOOLBAR_ITEM_WIDTH, key
            seen.add(key)
        width = L.toolbar_row_width_px(row)
        assert width + L.TOOLBAR_MARGIN_PX <= 1280, (row, width)
    for key in L.TOOLTIP_KEYS:
        assert key in seen, f"tooltip 的 {key} 沒有對應的按鈕寬度"


@check("tooltip 模組可匯入；延遲夠長（不要滑過去就閃）")
def _() -> None:
    from tools import tooltip as T

    assert callable(T.Tooltip), T.Tooltip
    assert T.DELAY_MS >= 300, T.DELAY_MS
    assert T.EDGE_PX > 0 and T.WRAP_PX > 100


# --------------------------------------------------------------------------- #
@check("fit_label：超長字串裁到上限、keep_tail 保留尾端、不會帶換行")
def test_fit_label() -> None:
    # 工具列只放得下一行，太長的檔名／進度會把整個視窗的最小寬度撐大。
    assert L.fit_label("abc", 10) == "abc"
    long_text = "017436_20250102_20261201.csv  ->  data/labelled/017436_20250102_20261201.csv"
    cut = L.fit_label(long_text, 20)
    assert len(cut) <= 20 and cut.endswith("…"), cut
    tail = L.fit_label(long_text, 20, keep_tail=True)
    assert len(tail) <= 20 and "…" in tail and tail.endswith("csv"), tail
    assert "\n" not in L.fit_label("a\nb", 10)
    assert L.STATUS_FILE_LIMIT <= 80 and L.STATUS_PROGRESS_LIMIT <= 80
    assert L.STATUS_SOURCE_LIMIT <= 80


# --------------------------------------------------------------------------- #
# 13. 儲存進度（Ctrl+S）／完成並關閉（Ctrl+E）／載入優先序
# --------------------------------------------------------------------------- #
def _progress_cfg(base: Path) -> dict:
    """暫存 cfg：四個目錄全在 base 底下，測試絕不碰真的 data/。"""
    import copy

    cfg = copy.deepcopy(load_config())
    data = cfg.setdefault("data", {})
    data["raw_dir"] = str(base / "raw")
    data["label_dir"] = str(base / "labelled")
    data["candidate_dir"] = str(base / "candidates")
    data["in_progress_dir"] = str(base / "in_progress")
    data["retired_dir"] = str(base / "retired_raw")
    return cfg


class _FakeRoot:
    """`finish()` 最後會 destroy 視窗；測試只需要知道有沒有被呼叫。"""

    def __init__(self) -> None:
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


def _label_app_probe(cfg: dict, entry, index: pd.DatetimeIndex, *, segs=None):
    """借 LabelerApp 的存檔／完成方法，但不建 Tk（測試不需要螢幕）。"""
    from tools import labeler as G

    class Probe:
        save = G.LabelerApp.save
        save_progress = G.LabelerApp.save_progress
        _save_in_progress_only = G.LabelerApp._save_in_progress_only
        _review_gate = G.LabelerApp._review_gate
        finish = G.LabelerApp.finish
        _frame = G.LabelerApp._frame
        _show_finish_errors = G.LabelerApp._show_finish_errors
        _show_finish_blockers = G.LabelerApp._show_finish_blockers
        _panel_retire_blockers = G.LabelerApp._panel_retire_blockers

        def refresh_validation(self) -> None:
            self.issues, self.min_len_eff = L.validate_window(
                self._frame(), self.index, self.cfg, nav=self.nav["nav"]
            )

        def _set_status_saved(self, how: str = "存檔", target=None) -> None:
            self.saved.append((how, target))

        def _refresh_progress(self) -> None:
            pass

        def flash(self, msg: str) -> None:
            self.msgs.append(msg)

        def _rel(self, path) -> str:
            return str(path)

    p = Probe()
    p.cfg = cfg
    p.entry = entry
    p.fund = entry.fund
    p.index = index
    p.segs = segs if segs is not None else L.seed_evenly(index, 2, label="range", source=L.HUMAN)
    p.nav = {"nav": _nav_for_segs(index, p.segs)}
    p.sel, p.cursor = 0, index[0]
    p._extra = None
    p.issues = []
    p.msgs = []
    p.saved = []
    p.dirty = False
    p.memory_from_file = False
    p.last_progress_ts = ""
    p.last_draft_ts = ""
    p.has_progress_file = False
    p.status_target = None
    p._state_cache = {}
    p.window_name = entry.name
    p.root = _FakeRoot()
    p.decided = L.human_touched(p.segs)
    return p


@check("in_progress_path：命名 <code>_<s>_<e>.csv、落在 in_progress/、create 才建目錄")
def test_in_progress_path() -> None:
    import shutil

    from tools import labeler as G
    from trendseg import dataio

    base = _tmp_base("_tmp_progress_path")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        d = dataio.get_in_progress_dir(cfg)
        assert not d.exists(), d
        # 只算路徑時不該留下空目錄（判斷「有沒有進度」不該製造空目錄）
        lazy = G.in_progress_path("024973", "2025-08-01", "2026-12-04", cfg)
        assert not d.exists(), f"沒有要寫檔時不該建目錄：{d}"
        p = G.in_progress_path("024973", "2025-08-01", "2026-12-04", cfg, create=True)
        assert p.name == "024973_20250801_20261204.csv", p.name
        assert p.parent == d and d.is_dir(), (p.parent, d)
        assert p.parent.name == "in_progress", p.parent
        assert p.is_absolute(), p
        assert p == lazy, (p, lazy)
        # 日期給 Timestamp 也要正規化成 YYYYMMDD（GUI 傳的是 Timestamp）
        q = G.in_progress_path(
            "024973", pd.Timestamp("2025-08-01"), pd.Timestamp("2026-12-04 00:00"), cfg
        )
        assert q == p, (q, p)
        # WindowEntry.progress_file 走同一套規則
        e = G.WindowEntry(
            "024973", Path("024973.csv"), pd.Timestamp("2025-08-01"), pd.Timestamp("2026-12-04")
        )
        assert e.progress_file(cfg) == p, (e.progress_file(cfg), p)
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+S 存進度：只寫 in_progress、不寫 labelled、raw 不動、清未存檔紅點")
def test_save_progress() -> None:
    import shutil

    from tools import labeler as G
    from trendseg import dataio

    base = _tmp_base("_tmp_progress_save")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000910", "2024-01-02", "2024-06-28")
        entry = G.WindowEntry("000910", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index)
        p.dirty = True
        assert p.save_progress() is True, p.msgs
        ip = G.in_progress_path("000910", index[0], index[-1], cfg)
        lp = G.label_path_for("000910", index[0], index[-1], cfg)
        assert ip.exists(), ip
        assert not lp.exists(), f"Ctrl+S 不該寫 labelled：{lp}"
        assert raw.exists(), "Ctrl+S 不該刪 data/non_labelled 的原始檔"
        label_dir = dataio.get_label_dir(cfg)
        assert not label_dir.exists() or not list(label_dir.glob("*.csv")), "labelled 目錄不該多檔案"
        df = G.load_labels(ip)
        assert len(df) == 2, df
        assert set(df["fund"]) == {"000910"}, df
        assert p.dirty is False, "存進度後不該還是「未存檔」"
        assert p.saved and p.saved[-1][0] == "進度" and p.saved[-1][1] == ip, p.saved
        # 狀態列看得到「已存進度」與 in_progress 路徑（規格要求的字樣）
        assert any("已存進度" in m or "進度" in str(s) for m, s in [(m, p.saved[-1][1]) for m in p.msgs])
        # --list／狀態欄：只有進度檔 → 進行中
        assert entry.status(cfg) == G.PROGRESS, entry.status(cfg)
        assert entry.status_text(cfg) == "進行中", entry.status_text(cfg)
        # 反覆存：覆蓋同一個檔，不會多一份
        assert p.save_progress() is True
        assert len(list(dataio.get_in_progress_dir(cfg).glob("*.csv"))) == 1
        # 空白畫布不寫進度（等於宣告整段是 range，會誤導下次開檔）
        p.segs = L.seed_blank(index)
        p.dirty = True
        assert p.save_progress() is False, "空白畫布不該存進度"
        assert p.dirty is True
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+E 完成：有 error 時不寫 labelled、不刪 raw、不清進度、不關窗")
def test_finish_blocked_by_error() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_progress_error")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000911", "2024-01-02", "2024-06-28")
        entry = G.WindowEntry("000911", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index)
        assert p.save_progress() is True, p.msgs
        ip = G.in_progress_path("000911", index[0], index[-1], cfg)
        lp = G.label_path_for("000911", index[0], index[-1], cfg)
        assert ip.exists() and not lp.exists()

        def _bad() -> None:
            p.issues = [L.Issue("error", "selftest", "假 error 不准完成")]

        p.refresh_validation = _bad
        shown: list = []
        p._show_finish_errors = shown.append
        assert p.finish() is False, "有 error 不可以完成"
        assert shown and shown[0], "必須彈出「無法完成」對話框"
        lines = G.finish_error_message(shown[0]).splitlines()
        assert lines[0] == "[error] selftest: 假 error 不准完成", lines[0]
        assert lines[-1] == "共 1 個 error，請修正後再完成", lines[-1]
        # 三個「絕對不能動」的東西
        assert not lp.exists(), f"有 error 時不該寫 labelled：{lp}"
        assert raw.exists(), "有 error 時不該刪原始檔"
        assert ip.exists(), "有 error 時不該清掉 in_progress"
        assert p.root.destroyed is False, "有 error 時不可以關窗"
        # 對話框最多 8 條 error，最後一行是總數
        many = [L.Issue("error", f"e{i}", "x") for i in range(12)]
        body = G.finish_error_message(many).splitlines()
        assert len(body) == 9, body
        assert body[-1] == "共 12 個 error，請修正後再完成", body[-1]
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+E 完成：寫 labelled（含 .bak）、刪 raw、清 in_progress 與草稿、關窗")
def test_finish_ok() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_progress_finish")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000912", "2024-01-02", "2024-06-28")
        entry = G.WindowEntry("000912", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index)
        lp = G.label_path_for("000912", index[0], index[-1], cfg)
        bak = lp.with_name(lp.name + ".bak")
        # 先有一份舊 labelled（要驗 .bak）＋一份進度＋一份草稿
        G.save_labels(
            L.to_frame(L.seed_evenly(index, 2, label="up", source=L.HUMAN), "000912"), lp
        )
        assert p.save_progress() is True, p.msgs
        ip = G.in_progress_path("000912", index[0], index[-1], cfg)
        dp = G.draft_path("000912", index[0], index[-1], cfg)
        G.save_labels(p._frame(), dp)
        assert ip.exists() and dp.exists()
        p.dirty = True
        p.refresh_validation()
        errs = [i for i in p.issues if i.is_error]
        assert not errs, f"這個案例本來就不該有 error：{[(i.code, i.msg) for i in errs]}"
        assert p.finish() is True, p.msgs
        assert lp.exists(), "完成就該有 labelled 檔"
        assert bak.exists(), "覆蓋既有標注要先備份成 .bak"
        assert len(G.load_labels(lp)) == 2, G.load_labels(lp)
        assert not raw.exists(), "完成後原始檔應該被刪"
        assert not ip.exists(), "完成後 in_progress 要清掉"
        assert not dp.exists(), "完成後草稿要清掉"
        assert p.root.destroyed is True, "完成後要關窗"
        assert p.memory_from_file is True and p.dirty is False
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+E 完成：原始檔不能退休時不寫 labelled、不刪 raw、不關窗、列出原因")
def test_finish_blocked_by_retire_blocker() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_progress_retire")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        # 原始檔窗口是 2024-01-02..2024-06-28，但畫面只載到倒數第 3 個交易日
        # （模擬「資料尾巴還沒標到」）。驗證只看畫面索引，所以是乾淨的；
        # 「能不能退休」要看原始資料的實際末日，這裡就是要擋。
        raw, full_index = _write_window(cfg, "000914", "2024-01-02", "2024-06-28")
        index = full_index[:-3]
        entry = G.WindowEntry("000914", raw, full_index[0], full_index[-1], len(full_index))
        p = _label_app_probe(cfg, entry, index)
        lp = G.label_path_for("000914", full_index[0], full_index[-1], cfg)
        p.refresh_validation()
        errs = [i for i in p.issues if i.is_error]
        assert not errs, f"這個案例本來就不該有 validation error：{[(i.code, i.msg) for i in errs]}"
        shown: list = []
        panel: list = []
        p._show_finish_blockers = shown.append
        p._panel_retire_blockers = panel.append
        assert p.finish() is False, "原始檔不能退休時不可以完成"
        assert shown, "必須跳出「無法完成」對話框並列出原因"
        body = G.retire_blocker_message(shown[0]).splitlines()
        assert any("早於原始資料末日" in line for line in body), body
        assert body[-1] == "共 1 個問題，請修正後再完成（原始檔尚未被刪除）", body[-1]
        assert panel and panel[0] == shown[0], "同樣的原因也要留在底部驗證面板"
        # 三個「絕對不能動」的東西
        assert not lp.exists(), f"有 blocker 時不該寫 labelled：{lp}"
        assert raw.exists(), "有 blocker 時不該刪原始檔"
        assert p.root.destroyed is False, "有 blocker 時不可以關窗"
        # 尾巴補齊（首尾釘在原始資料首尾）→ 放行，照既有流程完成
        p.index = full_index
        p.segs = L.seed_evenly(full_index, 2, label="range", source=L.HUMAN)
        p.nav = {
            "nav": pd.Series(
                [1.0 + i * 0.01 for i in range(len(full_index))], index=full_index
            )
        }
        p.refresh_validation()
        errs = [i for i in p.issues if i.is_error]
        assert not errs, f"補齊後不該還有 error：{[(i.code, i.msg) for i in errs]}"
        assert p.finish() is True, p.msgs
        assert lp.exists(), "沒問題時就該照既有流程寫 labelled"
        assert not raw.exists(), "沒問題時原始檔應該被退休"
        assert p.root.destroyed is True, "沒問題時才關窗"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+E 完成：長窗口的 too_short 是 error → 擋下（與外部驗證一致）")
def test_finish_blocked_by_long_window_too_short() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_progress_tooshort")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        # 600 日以上的窗口：effective_min_len 等於配置值（現在是 5），
        # 所以 4 日的 up 必須是 error（關窗後 validate_labels.py 抓到的就是這個）。
        raw, index = _write_window(cfg, "000913", "2024-01-02", "2026-06-30")
        segs = [
            L.Segment(index[0], index[3], label="up", source=L.HUMAN),  # 4 日 < 5
            L.Segment(index[4], index[-1], label="down", source=L.HUMAN),
        ]
        entry = G.WindowEntry("000913", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index, segs=segs)
        lp = G.label_path_for("000913", index[0], index[-1], cfg)
        p.refresh_validation()
        errs = [i for i in p.issues if i.is_error]
        assert errs and all(i.code == "too_short" for i in errs), [
            (i.code, i.is_error, i.msg) for i in errs
        ]
        shown: list = []
        p._show_finish_errors = shown.append
        assert p.finish() is False, "長窗口的 too_short 不可以放行"
        assert shown, "必須彈出「無法完成」"
        body = G.finish_error_message(shown[0])
        assert "too_short" in body and "僅提示" not in body, body
        assert not lp.exists(), f"有 error 時不該寫 labelled：{lp}"
        assert raw.exists(), "有 error 時不該刪原始檔"
        assert p.root.destroyed is False, "有 error 時不可以關窗"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+E 完成：12 日 up 只有 short_advice warn、夾 1 日 range → 照樣完成")
def test_finish_allows_short_advice_and_one_day_range() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_progress_shortadvice")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000915", "2024-01-02", "2026-11-30")
        # 700 個交易日以上：下限就是 config 的 10 日（沒有放寬），
        # 12 日的 up 落在 10–19 的建議區 → 只該有 warn；
        # 中間那 1 日 range 在新規則下完全合法（range 不看長度）。
        segs = [
            L.Segment(index[0], index[11], label="up", source=L.HUMAN),
            L.Segment(index[12], index[12], label="range", source=L.HUMAN),
            L.Segment(index[13], index[-1], label="down", source=L.HUMAN),
        ]
        entry = G.WindowEntry("000915", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index, segs=segs)
        lp = G.label_path_for("000915", index[0], index[-1], cfg)
        p.refresh_validation()
        errs = [i for i in p.issues if i.is_error]
        assert not errs, f"12 日 up / 1 日 range 都不該是 error：{[(i.code, i.msg) for i in errs]}"
        adv = [i for i in p.issues if i.code == "short_advice"]
        assert len(adv) == 1 and not adv[0].is_error, [str(i) for i in p.issues]
        assert p.finish() is True, p.msgs
        assert lp.exists(), "只有 warn 時就該照正常流程寫 labelled"
        assert not raw.exists(), "完成後原始檔應該被退休"
        assert p.root.destroyed is True, "完成後要關窗"
        saved = G.load_labels(lp)
        assert list(saved["label"]) == ["up", "range", "down"], saved
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("Ctrl+E 完成：up 但整段下跌（label_endpoint error）→ 擋下、不寫 labelled、不刪 raw、不關窗")
def test_finish_blocked_by_wrong_direction() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_progress_direction")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000916", "2024-01-02", "2026-06-30")
        # 兩段都夠長（> 10 日），唯一的問題是「標 up 卻整段下跌」。
        segs = [
            L.Segment(index[0], index[149], label="up", source=L.HUMAN),
            L.Segment(index[150], index[-1], label="down", source=L.HUMAN),
        ]
        entry = G.WindowEntry("000916", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index, segs=segs)
        # 只把 up 段改成下跌（第二段 down 仍維持下降），讓方向錯誤成為唯一 error。
        nav = _nav_for_segs(index, segs)
        nav.iloc[0:150] = [100.0 * 0.998**k for k in range(150)]
        p.nav = {"nav": nav}
        lp = G.label_path_for("000916", index[0], index[-1], cfg)
        p.refresh_validation()
        errs = [i for i in p.issues if i.is_error]
        assert errs and all(i.code == "label_endpoint" for i in errs), [
            (i.code, i.is_error, i.msg) for i in errs
        ]
        assert "標 up 但結束淨值低於起始" in errs[0].msg, errs[0].msg
        shown: list = []
        p._show_finish_errors = shown.append
        assert p.finish() is False, "方向與標籤相反時不可以完成"
        assert shown, "必須彈出「無法完成」"
        body = G.finish_error_message(shown[0])
        assert "label_endpoint" in body and "僅提示" not in body, body
        assert not lp.exists(), f"有 error 時不該寫 labelled：{lp}"
        assert raw.exists(), "有 error 時不該刪原始檔"
        assert p.root.destroyed is False, "有 error 時不可以關窗"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("載入優先序：labelled > in_progress > candidates > 空白；load_entry 預設 auto")
def test_load_priority() -> None:
    import inspect
    import shutil

    from tools import labeler as G
    from trendseg import dataio

    base = _tmp_base("_tmp_progress_priority")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000913", "2024-01-02", "2024-06-28")
        entry = G.WindowEntry("000913", raw, index[0], index[-1], len(index))
        cp = G.candidate_path_for("000913", index[0], index[-1], cfg)
        ip = G.in_progress_path("000913", index[0], index[-1], cfg, create=True)
        lp = G.label_path_for("000913", index[0], index[-1], cfg)

        assert G.auto_source(entry, cfg) == G.SOURCE_BLANK
        assert entry.status(cfg) == G.NO_LABEL
        G.save_labels(
            L.to_frame(L.seed_evenly(index, 3, label="range", source=L.MODEL), "000913"), cp
        )
        assert G.auto_source(entry, cfg) == G.SOURCE_CANDIDATES
        assert entry.status(cfg) == G.CANDIDATE_ONLY
        G.save_labels(
            L.to_frame(L.seed_evenly(index, 2, label="range", source=L.HUMAN), "000913"), ip
        )
        assert G.auto_source(entry, cfg) == G.SOURCE_PROGRESS, "進度比機器候選更接近使用者的判斷"
        assert entry.status(cfg) == G.PROGRESS
        G.save_labels(
            L.to_frame(L.seed_evenly(index, 2, label="range", source=L.HUMAN), "000913"), lp
        )
        assert G.auto_source(entry, cfg) == G.SOURCE_LABELLED, "已完成的一定最優先"
        assert entry.status(cfg) == G.REVIEWED, entry.status(cfg)
        # 開檔預設一定要走這套優先序，不然上面三條等於沒接上
        sig = inspect.signature(G.LabelerApp.load_entry)
        assert sig.parameters["source"].default == G.SOURCE_AUTO, sig
        assert G._parse_args(["--source", "progress"]).source == G.SOURCE_PROGRESS
        assert dataio.list_in_progress_entries(cfg)[0].fund == "000913"
    finally:
        shutil.rmtree(base, ignore_errors=True)


@check("存檔：閘門沒過只寫進度、不寫 labelled，狀態列說明原因")
def test_save_blocked_writes_progress_only() -> None:
    """回歸測試：「存檔」不能是繞過驗證的後門（存檔＝完成用同一個閘門）。"""
    import shutil
    import types

    from tools import labeler as G

    base = _tmp_base("_tmp_save_gate_blocked")
    shutil.rmtree(base, ignore_errors=True)
    old_mb = G.messagebox
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000941", "2024-01-02", "2024-06-28")
        entry = G.WindowEntry("000941", raw, index[0], index[-1], len(index))
        lp = entry.label_file(cfg)
        ip = G.in_progress_path("000941", index[0], index[-1], cfg)
        # 全是 model 段、沒有任何人工動作：驗證沒 error，但閘門仍然不過
        p = _label_app_probe(
            cfg, entry, index, segs=L.seed_evenly(index, 2, label="range", source=L.MODEL)
        )
        p.decided = False
        p.refresh_validation = types.MethodType(
            lambda self: (setattr(self, "issues", []), setattr(self, "min_len_eff", 10)), p
        )
        gate = p._review_gate()
        assert gate.ok is False and "尚未確認任何一段" in gate.reason, gate
        assert p.save() is True, p.msgs  # 存檔成功，但只落在進度
        assert not lp.exists(), f"閘門沒過不可以寫 labelled：{lp}"
        assert ip.exists(), f"閘門沒過應該改寫進度：{ip}"
        assert any("尚未確認任何一段" in m for m in p.msgs), p.msgs
        assert p.memory_from_file is False, "進度檔不是 labelled，不能算已審核"
        assert p.entry.status(cfg) != G.REVIEWED, p.entry.status(cfg)
        # 完成走同一道閘門：不寫 labelled、不刪原始檔、不關窗
        assert p.finish() is False
        assert not lp.exists(), "沒有通過閘門就不該有 labelled"
        assert raw.exists(), "沒有通過閘門就不該刪原始檔"
        assert p.root.destroyed is False
        assert any("尚未標注" in m or "無法完成" in m for m in p.msgs), p.msgs
    finally:
        G.messagebox = old_mb
        shutil.rmtree(base, ignore_errors=True)


@check("未觸碰守衛：只切分／移邊界不算標過；狀態列說明為什麼不能完成")
def test_untouched_canvas_guard() -> None:
    """回歸測試：空白畫布按一次 `s` 曾被當成「審核完成」。"""
    import shutil
    import types

    from tools import labeler as G

    base = _tmp_base("_tmp_untouched_guard")
    shutil.rmtree(base, ignore_errors=True)
    old_mb = G.messagebox
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000942", "2024-01-02", "2024-03-29")
        entry = G.WindowEntry("000942", raw, index[0], index[-1], len(index))
        p = _label_app_probe(cfg, entry, index)
        p.refresh_validation = types.MethodType(
            lambda self: (setattr(self, "issues", []), setattr(self, "min_len_eff", 10)), p
        )
        # 空白開始 + 只按 s 切一段：沒有任何人工判斷 → 仍然不能完成
        assert L.window_review_gate(
            L.seed_blank(index), index, cfg, issues=[], decided=False
        ).reason.startswith("空白畫布")
        p.segs = L.split_at(L.seed_blank(index), index, 0, index[10]).segs
        assert len(p.segs) >= 2, p.segs
        p.decided = False
        gate = p._review_gate()
        assert gate.ok is False and "尚未確認任何一段" in gate.reason, gate
        assert p.save() is True
        assert not entry.label_file(cfg).exists(), "空白畫布不可以寫成 labelled"
        assert any("尚未確認任何一段" in m for m in p.msgs), p.msgs
        # 載入 model 候選後只切一刀，也一樣不算標過（切分不改 decided）
        p.segs = L.split_at(
            L.seed_evenly(index, 2, label="range", source=L.MODEL), index, 0, index[20]
        ).segs
        p.decided = False
        gate = p._review_gate()
        assert gate.ok is False and "尚未確認任何一段" in gate.reason, gate
        # 真的按一次 1 標籤 → 純邏輯層的閘門才放行
        marked = L.set_label(p.segs, index, 0, "up").segs
        assert L.human_touched(marked) is True
        assert L.window_review_gate(marked, index, cfg, issues=[], decided=False).ok is False
        assert L.window_review_gate(marked, index, cfg, issues=[], decided=True).ok is True
    finally:
        G.messagebox = old_mb
        shutil.rmtree(base, ignore_errors=True)


@check("load_entry 全有或全無：壞標注檔／缺原始檔都不留半切換狀態")
def test_load_entry_atomic() -> None:
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_load_atomic")
    shutil.rmtree(base, ignore_errors=True)
    old_mb = G.messagebox

    class MB:
        def __init__(self) -> None:
            self.errs: list = []

        def showerror(self, *args, **kwargs) -> None:
            self.errs.append(args)

    class Root:
        def title(self, *args, **kwargs) -> None:
            pass

    mb = MB()
    G.messagebox = mb
    try:
        cfg = _progress_cfg(base)
        raw_a, idx_a = _write_window(cfg, "000951", "2024-01-02", "2024-06-28")
        raw_b, idx_b = _write_window(cfg, "000952", "2024-01-02", "2024-06-28")
        ent_a = G.WindowEntry("000951", raw_a, idx_a[0], idx_a[-1], len(idx_a))
        ent_b = G.WindowEntry("000952", raw_b, idx_b[0], idx_b[-1], len(idx_b))
        G.save_labels(
            L.to_frame(L.seed_evenly(idx_a, 2, label="range", source=L.HUMAN), "000951"),
            ent_a.label_file(cfg),
        )
        lp_b = ent_b.label_file(cfg)
        lp_b.parent.mkdir(parents=True, exist_ok=True)
        lp_b.write_bytes(b"not-a-label-file\n")  # 壞檔：解析一定失敗

        class Probe:
            load_entry = G.LabelerApp.load_entry
            _load_entry_apply = G.LabelerApp._load_entry_apply
            _snapshot_view = G.LabelerApp._snapshot_view
            _restore_view = G.LabelerApp._restore_view
            _clip_extra = G.LabelerApp._clip_extra
            _VIEW_STATE = G.LabelerApp._VIEW_STATE

            def flash(self, msg: str) -> None:
                self.msgs.append(msg)

            def _set_status_saved(self, how: str = "存檔", target=None) -> None:
                pass

            def _refresh_all(self) -> None:
                pass

            def set_label_mode(self, mode: str) -> None:
                self.label_mode = mode

            def _autosave_now(self) -> None:
                pass

            def __getattr__(self, name: str):
                # 其餘 GUI 黏著（游標、狀態列、面板）都不影響「載入是否原子」，
                # 一律當成 no-op；但狀態欄位要照實回 AttributeError，快照才正確。
                if name in type(self)._VIEW_STATE:
                    raise AttributeError(name)
                return lambda *args, **kwargs: None

            def _refresh_progress(self) -> None:
                pass

            def _rel(self, path) -> str:
                return str(path)

        p = Probe()
        p.cfg = cfg
        p.root = Root()
        p.msgs = []
        p.funds = []  # 不碰基金下拉選單
        p._state_cache = {}
        p.status_target = None
        p.decided = False
        p.segs = []
        p.view = None
        assert p.load_entry(ent_a, source=G.SOURCE_LABELLED) is True, p.msgs
        before = {k: id(getattr(p, k)) for k in G.LabelerApp._VIEW_STATE}
        # 壞檔 → 失敗，而且整個畫面狀態原封不動（不會 half-switched 到 B）
        assert p.load_entry(ent_b, source=G.SOURCE_LABELLED) is False
        assert mb.errs, "壞檔要顯示錯誤，不能靜默失敗"
        assert {k: id(getattr(p, k)) for k in G.LabelerApp._VIEW_STATE} == before
        assert p.entry is ent_a and p.fund == "000951"
        assert p.segs[0].start == idx_a[0]
        # 原始檔不存在 → 同樣是全有或全無
        ghost = base / "raw" / "nope.csv"
        ent_c = G.WindowEntry("000953", ghost, idx_a[0], idx_a[-1], len(idx_a))
        assert p.load_entry(ent_c, source=G.SOURCE_BLANK) is False
        assert {k: id(getattr(p, k)) for k in G.LabelerApp._VIEW_STATE} == before
        assert p.entry is ent_a and p.segs[0].start == idx_a[0]
    finally:
        G.messagebox = old_mb
        shutil.rmtree(base, ignore_errors=True)


@check("完成：草稿比匯出的標注新時保留（搬到 data/.tmp/），不刪掉最後的判斷")
def test_finish_keeps_newer_draft() -> None:
    import os
    import shutil

    from tools import labeler as G

    base = _tmp_base("_tmp_finish_draft")
    shutil.rmtree(base, ignore_errors=True)
    try:
        cfg = _progress_cfg(base)
        raw, index = _write_window(cfg, "000961", "2024-01-02", "2024-06-28")
        fund = "000961"
        start, end = index[0], index[-1]
        lp = G.label_path_for(fund, start, end, cfg)
        G.save_labels(
            L.to_frame(L.seed_evenly(index, 2, label="range", source=L.HUMAN), fund), lp
        )
        baseline = lp.stat()
        exported = lp.read_bytes()
        dp = G.draft_path(fund, start, end, cfg)
        dp.parent.mkdir(parents=True, exist_ok=True)
        G.save_labels(
            L.to_frame(L.seed_evenly(index, 3, label="range", source=L.HUMAN_EDITED), fund), dp
        )
        # 模擬「存完 labelled 之後又改了」：草稿的 mtime 比舊 labelled 新
        future = baseline.st_mtime_ns + 10**9
        os.utime(dp, ns=(future, future))
        assert G.draft_holds_newer_edits(dp, baseline, exported) is True
        progress_removed, draft_removed, kept = G.clear_progress(
            fund, start, end, cfg, baseline=baseline, exported_bytes=exported
        )
        assert draft_removed is False and kept is not None, (draft_removed, kept)
        assert not dp.exists(), "較新的草稿不能被刪掉"
        assert kept.exists() and kept.parent == G.scratch_dir(cfg), (kept, G.scratch_dir(cfg))
        assert kept.name.startswith(dp.name), kept.name
        assert lp.exists(), "清草稿不該動到 labelled"
        # 反過來：草稿內容＝這次匯出的內容 → 安全刪除
        dp.write_bytes(exported)
        assert G.draft_holds_newer_edits(dp, baseline, exported) is False
        assert G.clear_progress(
            fund, start, end, cfg, baseline=baseline, exported_bytes=exported
        )[1] is True
        assert not dp.exists()
        # 真的走一次完成路徑：commit_window 保留較新的草稿，labelled 仍寫入
        newer = L.to_frame(
            L.seed_evenly(index, 4, label="range", source=L.HUMAN_EDITED), fund
        )
        G.save_labels(newer, dp)
        st = os.stat(lp)
        future2 = st.st_mtime_ns + 10**9
        os.utime(dp, ns=(future2, future2))
        rep = G.commit_window(fund, start, end, L.to_frame(
            L.seed_evenly(index, 3, label="range", source=L.HUMAN), fund
        ), cfg)
        assert rep.draft_kept is not None, rep
        assert not dp.exists(), "已搬到 data/.tmp/ 就不該留在 .autosave"
        assert rep.draft_kept.exists() and rep.draft_kept.parent == G.scratch_dir(cfg)
        assert rep.labelled.exists()
    finally:
        shutil.rmtree(base, ignore_errors=True)


def run() -> int:
    print(f"\n{'=' * 60}")
    if FAILED:
        print(f"FAILED {len(FAILED)}/{TOTAL}: {FAILED}")
        return 1
    print(f"ALL PASS {TOTAL}/{TOTAL}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(run())
