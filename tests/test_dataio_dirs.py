"""資料層約定測試：`python -X utf8 tests/test_dataio_dirs.py`

驗證「一檔多窗口」的檔案命名與資料層：
- 三個目錄都是絕對路徑、結尾目錄名正確（舊行為不變）；
- `raw_filename()` / `label_filename()` / `candidate_filename()` 產出
  `<code>_<YYYYMMDD>_<YYYYMMDD>.csv`；
- `list_raw_entries()` 同時認得新命名與舊命名（`<code>.csv`、
  `<code>_daily_nav.csv`），並依 `(fund, start)` 排序；
- `find_raw()` 的三段命中順序：精確窗口 → 覆蓋請求區間（取最寬）→ 最近的窗口；
- `retire_raw()` 只在「標注檔存在、≥2 段、且首尾蓋住整個窗口」時刪 non_labelled；
  沒有標注檔 / 段數不足 / 沒蓋住窗口 / 標注的是別的窗口 → 一律不刪；
- `raw_data_span()` 回檔案裡**實際**的首尾日（不是檔名上的請求區間），
  `retire_blockers()` 用它判斷能不能退休，且可先拿「即將寫入的段」預檢；
- 舊呼叫端（`list_raw_funds`、`raw_csv_path`、`label_path`、`candidate_path`、
  `nav_csv_path`）行為仍可用。

純 assert（環境沒有 pytest），風格跟 tests/test_core.py 一致。
"""

from __future__ import annotations

import copy
import errno
import os
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

# `python tests/test_dataio_dirs.py` 只會把 tests/ 放進 sys.path，專案根目錄要自己補
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trendseg import dataio  # noqa: E402

CHECKS = 0


def check(cond: bool, msg: str) -> None:
    """記一條檢查；失敗就 assert 中止（純 assert，沒有 pytest 可用）。"""
    global CHECKS
    CHECKS += 1
    assert bool(cond), msg


def business_days(start: date, count: int) -> list[date]:
    """從 start 起算 count 個「只跳週末」的日期（測試不需要真的交易日曆）。"""
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def write_nav(path: Path, days: list[date], *, base: float = 1.0) -> Path:
    """寫一份符合契約的淨值 CSV（`Date,NAV,DailyReturn`，utf-8-sig）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Date,NAV,DailyReturn"]
    for i, day in enumerate(days):
        nav = base + i * 0.01
        ret = "" if i == 0 else "1.0"
        lines.append(f"{day.isoformat()},{nav:.4f},{ret}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return path


def write_labels(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    """寫一份 7 欄標注檔；rows 是 `(start, end, source)`。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["start_date,end_date,start_log,end_log,source,confidence,note"]
    for start, end, source in rows:
        lines.append(f"{start},{end},-1.0,-0.99,{source},1.0,")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return path


def make_cfg(root: Path) -> dict:
    """把五個資料目錄指到 tmp（絕對路徑，避免動到真資料）。"""
    return {
        "data": {
            "raw_dir": str(root / "raw"),
            "label_dir": str(root / "label"),
            "candidate_dir": str(root / "cand"),
            "in_progress_dir": str(root / "in_progress"),
            "retired_dir": str(root / "retired_raw"),
        }
    }


def main() -> int:
    cfg_real = dataio.load_config()

    # ---- 1. 三個目錄：絕對路徑 + 結尾目錄名（舊行為不變） ------------------ #
    pairs = [
        ("raw", dataio.get_raw_dir(cfg_real), dataio.RAW_DIR, "non_labelled"),
        ("label", dataio.get_label_dir(cfg_real), dataio.LABEL_DIR, "labelled"),
        ("candidate", dataio.get_candidate_dir(cfg_real), dataio.CANDIDATE_DIR, "candidates"),
    ]
    for name, p, const, leaf in pairs:
        check(p.is_absolute(), f"{name} 目錄必須是絕對路徑：{p}")
        check(p.name == leaf, f"{name} 目錄結尾必須是 {leaf}：{p}")
        check(p == const, f"{name} 目錄 {p} 與模組常數 {const} 不一致")
        check(
            dataio.get_raw_dir(cfg_real) == dataio.RAW_DIR,
            "raw 目錄帶 cfg 與不帶 cfg 的結果不一致",
        )
    print(f"[1] dirs: raw={dataio.get_raw_dir(cfg_real)} label={dataio.get_label_dir(cfg_real)}")

    # ---- 2. 檔名函式 ----------------------------------------------------- #
    s, e = date(2025, 8, 1), date(2026, 12, 4)
    check(dataio.raw_filename("024973", s, e) == "024973_20250801_20261204.csv",
          f"raw_filename 不對：{dataio.raw_filename('024973', s, e)}")
    check(dataio.label_filename("024973", s, e) == "024973_20250801_20261204.csv",
          f"label_filename 不對：{dataio.label_filename('024973', s, e)}")
    check(dataio.candidate_filename("024973", s, e) == "024973_20250801_20261204.csv",
          f"candidate_filename 不對：{dataio.candidate_filename('024973', s, e)}")
    check(
        dataio.raw_filename(" 000369 ", "2024-01-02", "2024-02-03")
        == "000369_20240102_20240203.csv",
        "raw_filename 必須接受字串日期並 strip 代碼",
    )
    print(f"[2] filenames: {dataio.raw_filename('024973', s, e)}")

    # ---- 3. 真資料：清單可用 --------------------------------------------- #
    # 檔數不硬編：每個窗口「完成並關閉」都會 retire 掉一份 raw，硬編 10 檔
    # 會隨資料老化而紅（000369 就已經被 retire 掉了）。這裡只驗契約。
    # 使用者可能已經把所有窗口標完 → non_labelled 全空；那時把同一套公開 API
    # 指到 retired_raw（歸檔檔格式一樣、只讀不寫），契約照樣驗得到。
    cfg_raw = cfg_real
    funds = dataio.list_raw_funds(cfg=cfg_raw)
    used_fallback = False
    if not funds:
        cfg_raw = copy.deepcopy(cfg_real)
        cfg_raw.setdefault("data", {})["raw_dir"] = str(dataio.get_retired_dir(cfg_real))
        funds = dataio.list_raw_funds(cfg=cfg_raw)
        used_fallback = True
    check(
        len(funds) >= 1,
        f"list_raw_funds 應至少回 1 檔（non_labelled 或 retired_raw），實際 {len(funds)}：{funds}",
    )
    check(funds == sorted(set(funds)), f"list_raw_funds 必須排序且去重：{funds}")
    entries = dataio.list_raw_entries(cfg_raw)
    check(len(entries) >= len(funds), f"每檔至少一個窗口：{len(entries)} vs {len(funds)}")
    check(
        entries == sorted(entries, key=lambda x: (x.fund, x.start)),
        "list_raw_entries 必須依 (fund, start) 排序",
    )
    first = entries[0]
    check(first.days > 0, f"RawEntry.days 必須 > 0：{first}")
    check(first.start <= first.end, f"RawEntry 起訖日反了：{first}")
    raw_df = dataio.load_raw(first.fund, cfg=cfg_raw)
    check(not raw_df.empty, "load_raw 讀出空表")
    check({"nav", "ret"} <= set(raw_df.columns), f"缺少 nav/ret 欄位：{list(raw_df.columns)}")
    note = "（retired_raw 備援）" if used_fallback else ""
    print(f"[3] real raw{note}: {len(funds)} 檔 / {len(entries)} 窗口，首個={first.path.name}")

    # ---- 4. list_raw_entries：新舊命名都解析 ----------------------------- #
    tmp = Path(tempfile.mkdtemp(prefix="dataio_win_"))
    cfg = make_cfg(tmp)
    raw_dir = Path(cfg["data"]["raw_dir"])
    d_new = business_days(date(2025, 8, 1), 6)
    write_nav(raw_dir / "024973_20250801_20250808.csv", d_new)
    write_nav(raw_dir / "024973_20240102_20240109.csv", business_days(date(2024, 1, 2), 6))
    write_nav(raw_dir / "000369.csv", business_days(date(2023, 3, 1), 5))
    write_nav(raw_dir / "018147_daily_nav.csv", business_days(date(2022, 5, 1), 5))
    (raw_dir / "note.txt").write_text("ignore me", encoding="utf-8")

    entries = dataio.list_raw_entries(cfg)
    names = [e.path.name for e in entries]
    check(len(entries) == 4, f"應解析出 4 個窗口，實際 {len(entries)}：{names}")
    check(
        "024973_20240102_20240109.csv" in names
        and "024973_20250801_20250808.csv" in names,
        f"新命名窗口沒被解析：{names}",
    )
    check("000369.csv" in names, f"舊命名 <code>.csv 沒被解析：{names}")
    check("018147_daily_nav.csv" in names, f"舊命名 <code>_daily_nav.csv 沒被解析：{names}")
    check("note.txt" not in names, f"非 CSV 不該被列進來：{names}")
    multi = [e for e in entries if e.fund == "024973"]
    check(len(multi) == 2, f"024973 應該有 2 個窗口，實際 {len(multi)}")
    check(multi[0].start < multi[1].start, "同一檔的多個窗口必須依 start 遞增")
    check(multi[0].days == 6, f"RawEntry.days 應為 6，實際 {multi[0].days}")
    check(
        dataio.list_raw_funds(cfg=cfg) == ["000369", "018147", "024973"],
        f"list_raw_funds 多窗口也要去重：{dataio.list_raw_funds(cfg=cfg)}",
    )
    print(f"[4] entries: {names}")

    # ---- 5. find_raw：三種命中順序 --------------------------------------- #
    # 1) 精確窗口
    hit = dataio.find_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(hit is not None and hit.name == "024973_20250801_20250808.csv",
          f"精確窗口沒命中：{hit}")
    # 2) 覆蓋整個請求（取最寬：000369 只有一個窗口）
    wide = business_days(date(2023, 1, 2), 120)
    write_nav(raw_dir / "025687_20230102_20230630.csv", wide)
    hit = dataio.find_raw("025687", date(2023, 2, 1), date(2023, 3, 1), cfg)
    check(hit is not None and hit.name == "025687_20230102_20230630.csv",
          f"覆蓋窗口沒命中：{hit}")
    # 兩個都覆蓋時取較寬的
    write_nav(raw_dir / "025687_20230101_20231231.csv", business_days(date(2023, 1, 2), 200))
    hit = dataio.find_raw("025687", date(2023, 2, 1), date(2023, 3, 1), cfg)
    check(hit is not None and hit.name == "025687_20230101_20231231.csv",
          f"覆蓋時應取最寬的窗口：{hit}")
    # 3) 沒有覆蓋 → 最近的窗口
    hit = dataio.find_raw("024973", date(2025, 9, 1), date(2025, 12, 1), cfg)
    check(hit is not None and hit.name == "024973_20250801_20250808.csv",
          f"沒覆蓋時應取最近窗口：{hit}")
    # 4) 完全沒有 → None
    check(dataio.find_raw("999999", cfg=cfg) is None, "不存在的基金應回 None")
    # 不給窗口 → 最新窗口
    hit = dataio.find_raw("024973", cfg=cfg)
    check(hit is not None and hit.name == "024973_20250801_20250808.csv",
          f"不給窗口應回最新窗口：{hit}")
    print(f"[5] find_raw: exact/covering/nearest/None 皆符合")

    # ---- 6. label_path_for / candidate_path_for -------------------------- #
    lp = dataio.label_path_for("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    cp = dataio.candidate_path_for("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(lp.name == "024973_20250801_20250808.csv", f"label 檔名不對：{lp}")
    check(lp.parent == Path(cfg["data"]["label_dir"]), f"label 目錄不對：{lp.parent}")
    check(cp.name == "024973_20250801_20250808.csv", f"candidate 檔名不對：{cp}")
    check(cp.parent == Path(cfg["data"]["candidate_dir"]), f"candidate 目錄不對：{cp.parent}")
    print(f"[6] window paths: {lp.name} → {lp.parent.name} / {cp.parent.name}")

    # ---- 7. retire_raw：只有在「驗證通過且蓋住整個窗口」時才歸檔 -------- #
    # 7a. 沒有標注檔 → 不歸檔
    deleted, message = dataio.retire_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(not deleted, f"沒有標注檔時不該歸檔：{message}")
    check((raw_dir / "024973_20250801_20250808.csv").exists(), "沒有標注檔時 raw 檔應保留")
    check("未歸檔" in message, f"訊息應說明未歸檔原因：{message}")

    # 7b. 只有 1 段 → 不歸檔
    write_labels(lp, [("2025-08-01", "2025-08-05", "manual")])
    deleted, message = dataio.retire_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(not deleted, f"只有 1 段時不該歸檔：{message}")
    check((raw_dir / "024973_20250801_20250808.csv").exists(), "段數不足時 raw 檔應保留")

    # 7c. 兩段但沒蓋住整個窗口 → 不歸檔
    write_labels(
        lp,
        [("2025-08-01", "2025-08-04", "manual"), ("2025-08-05", "2025-08-06", "manual")],
    )
    deleted, message = dataio.retire_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(not deleted, f"沒蓋住窗口時不該歸檔：{message}")
    check((raw_dir / "024973_20250801_20250808.csv").exists(), "沒蓋住窗口時 raw 檔應保留")

    # 7d. 首尾蓋住整個窗口 → 歸檔（搬去 retired_raw/，不是刪掉）
    write_labels(
        lp,
        [("2025-08-01", "2025-08-06", "manual"), ("2025-08-07", "2025-08-08", "manual")],
    )
    retired_target = dataio.retired_path("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    deleted, message = dataio.retire_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(deleted, f"蓋住整個窗口時應該歸檔：{message}")
    check(
        not (raw_dir / "024973_20250801_20250808.csv").exists(),
        "歸檔後 non_labelled 不該還有這個檔",
    )
    check(retired_target.exists(), f"歸檔後 retired_path() 應該存在：{retired_target}")
    check(
        retired_target.parent == Path(cfg["data"]["retired_dir"]),
        f"歸檔目錄不對：{retired_target.parent}",
    )
    remaining = dataio.list_raw_entries(cfg)
    check(
        all(e.path.name != "024973_20250801_20250808.csv" for e in remaining),
        "歸檔的檔不該再被 list_raw_entries() 當成現有窗口",
    )
    hit = dataio.find_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(
        hit is None or hit.name != "024973_20250801_20250808.csv",
        f"歸檔的檔不該再被 find_raw() 拿到：{hit}",
    )
    check("已歸檔" in message and "retired_raw" in message, f"歸檔訊息不對：{message}")
    print(f"[7] retire_raw: {message}")

    # 7d-2. load_nav 從 retired 備援取資料（用乾淨目錄，免得 raw 還有同檔的其他窗口）
    root_arch = Path(tempfile.mkdtemp(prefix="dataio_arch_"))
    cfg_arch = make_cfg(root_arch)
    arch_raw = Path(cfg_arch["data"]["raw_dir"])
    arch_lab = Path(cfg_arch["data"]["label_dir"])
    write_nav(arch_raw / "524288_20250801_20250808.csv", d_new)
    write_labels(
        arch_lab / "524288_20250801_20250808.csv",
        [("2025-08-01", "2025-08-06", "manual"), ("2025-08-07", "2025-08-08", "manual")],
    )
    archived, arch_msg = dataio.retire_raw(
        "524288", date(2025, 8, 1), date(2025, 8, 8), cfg_arch
    )
    check(archived, f"乾淨目錄的 retire 應成功：{arch_msg}")
    nav_after = dataio.load_nav("524288", cfg=cfg_arch)
    check(
        len(nav_after) == len(d_new),
        f"歸檔後 load_nav 應從 retired 取到 {len(d_new)} 筆，實際 {len(nav_after)}",
    )
    check(
        list(nav_after.columns) == ["nav", "ret", "log_nav"],
        f"retired 備援的欄位不對：{list(nav_after.columns)}",
    )
    check(dataio.find_raw("524288", cfg=cfg_arch) is None, "歸檔後 find_raw 應回 None")
    print(f"[7b] load_nav 從 retired 備援: {len(nav_after)} 筆")

    # 7d-3. 同秒撞名：第二次歸檔同一窗口時檔名要加流水號，不覆蓋既有歸檔
    write_nav(raw_dir / "024973_20250801_20250808.csv", d_new)
    write_labels(
        lp,
        [("2025-08-01", "2025-08-06", "manual"), ("2025-08-07", "2025-08-08", "manual")],
    )
    deleted2, message2 = dataio.retire_raw("024973", date(2025, 8, 1), date(2025, 8, 8), cfg)
    check(deleted2, f"第二次歸檔也該成功：{message2}")
    retire_dir = Path(cfg["data"]["retired_dir"])
    retired_names = sorted(p.name for p in retire_dir.glob("024973_20250801_20250808*.csv"))
    check(
        retired_names == ["024973_20250801_20250808.csv", "024973_20250801_20250808_1.csv"],
        f"撞名應加流水號：{retired_names}",
    )
    entries = dataio.list_retired_entries(cfg)
    check(
        sorted((e.fund, e.start, e.end) for e in entries if e.fund == "024973")
        == [
            ("024973", date(2025, 8, 1), date(2025, 8, 8)),
            ("024973", date(2025, 8, 1), date(2025, 8, 8)),
        ],
        f"list_retired_entries 應認得流水號檔名：{entries}",
    )
    check(
        all(e.path.exists() for e in entries),
        "list_retired_entries 的 path 必須指向真的存在的歸檔檔",
    )
    print(f"[7c] retire 撞名: {retired_names}")

    # 7e. 有 error 時由呼叫端負責不刪（post_label_retire 的契約）
    write_nav(raw_dir / "024973_20250801_20250808.csv", d_new)
    deleted, message = dataio.post_label_retire(
        "024973", date(2025, 8, 1), date(2025, 8, 8), lp, 1, cfg
    )
    check(not deleted, f"有 error 時不該刪：{message}")
    check("驗證有 1 個 error" in message, f"error 訊息不對：{message}")
    check((raw_dir / "024973_20250801_20250808.csv").exists(), "有 error 時 raw 檔應保留")
    # 驗證結果無法解析（errors=None）也保留
    deleted, message = dataio.post_label_retire(
        "024973", date(2025, 8, 1), date(2025, 8, 8), lp, None, cfg
    )
    check(not deleted and "無法解析" in message, f"errors=None 應保留：{message}")
    print(f"[7b] post_label_retire: {message}")

    # 7f. 標注的是別的窗口 → 該窗口的 raw 檔不動
    write_nav(raw_dir / "024973_20240102_20240109.csv", business_days(date(2024, 1, 2), 6))
    deleted, _message = dataio.retire_raw(
        "024973", date(2024, 1, 2), date(2024, 1, 9), cfg
    )
    check(not deleted, "別的窗口的標注檔不該拿來刪這個窗口")

    # 7h. 這個窗口已經歸檔過（raw 沒有精確檔、retired 有）→ 不是 blocker，
    #     retire_raw / post_label_retire 都回「先前完成」，且不會搬同基金的其他窗口。
    #     7e 為了測 error 契約又把 raw 寫回來，這裡移掉它模擬「已歸檔後」的狀態。
    (raw_dir / "024973_20250801_20250808.csv").unlink()
    check(
        dataio.retire_blockers("024973", date(2025, 8, 1), date(2025, 8, 8), cfg) == [],
        "窗口已歸檔過時 retire_blockers 應回空 list（不是 blocker）",
    )
    again, again_msg = dataio.post_label_retire(
        "024973", date(2025, 8, 1), date(2025, 8, 8), lp, 0, cfg
    )
    check(again, f"已歸檔過的窗口重按完成應算成功：{again_msg}")
    check(
        "先前完成" in again_msg and "retired_raw" in again_msg,
        f"已歸檔過的訊息要說明先前完成：{again_msg}",
    )
    check(
        (raw_dir / "024973_20240102_20240109.csv").exists(),
        "重按完成不該搬同基金的其他窗口",
    )

    # 7h-2. 既沒有精確 raw、也沒有 retired、find_entry 命中別的窗口 → 真正的異常
    blockers = dataio.retire_blockers("024973", date(2025, 3, 3), date(2025, 3, 7), cfg)
    check(
        blockers == ["找到的原始檔 024973_20240102_20240109.csv 不是這個窗口"],
        f"既沒 raw 也沒 retired 時才該報不是這個窗口：{blockers}",
    )
    skipped, skip_msg = dataio.retire_raw("024973", date(2025, 3, 3), date(2025, 3, 7), cfg)
    check(not skipped and skip_msg.startswith("未歸檔："), f"真異常時不該歸檔：{skip_msg}")

    # 7h-3. 完全沒有原始檔（也沒有 retired）→ True +「略過歸檔」，不是失敗
    nothing, nothing_msg = dataio.retire_raw("999999", date(2025, 3, 3), date(2025, 3, 7), cfg)
    check(nothing, f"沒有原始檔時應算成功（略過）：{nothing_msg}")
    check("略過歸檔" in nothing_msg, f"沒有原始檔時的訊息不對：{nothing_msg}")
    # 後面第 8/9 節要用 2025-08 的 raw 檔，補回來
    write_nav(raw_dir / "024973_20250801_20250808.csv", d_new)
    print(f"[7d] 已完成歸檔的重按: {again_msg}")

    # 7g. load_nav 備援：raw 與 retired 都沒有時，讀 data/.cache 的全歷史 CSV
    from trendseg import fetch as _fetch

    cache_tmp = Path(tempfile.mkdtemp(prefix="dataio_cache_"))
    write_nav(cache_tmp / "888888_cumulative.csv", business_days(date(2024, 1, 2), 8))
    saved_cache_dir = _fetch.CACHE_DIR
    try:
        _fetch.CACHE_DIR = cache_tmp
        cfg_empty = make_cfg(Path(tempfile.mkdtemp(prefix="dataio_empty_")))
        nav_cached = dataio.load_nav("888888")
        check(len(nav_cached) == 8, f"load_nav 應從 data/.cache 取到 8 筆，實際 {len(nav_cached)}")
        check(
            list(nav_cached.columns) == ["nav", "ret", "log_nav"],
            f"cache 備援的欄位不對：{list(nav_cached.columns)}",
        )
        check(
            dataio.find_raw("888888", cfg=cfg_empty) is None,
            "cache 備援不該讓 find_raw() 看到東西",
        )
        # raw / retired / cache 都沒有 → 仍然 FileNotFoundError（行為不變）
        try:
            dataio.load_nav("777777")
        except FileNotFoundError as exc:
            check("找不到淨值檔" in str(exc), f"錯誤訊息不對：{exc}")
        else:
            check(False, "全都找不到時應該 FileNotFoundError")
    finally:
        _fetch.CACHE_DIR = saved_cache_dir
    print(f"[7d] load_nav 備援: cache 8 筆 / 找不到時 FileNotFoundError")

    # ---- 8. load_raw 的窗口裁切 ------------------------------------------ #
    df = dataio.load_raw("024973", cfg=cfg, start=date(2025, 8, 1), end=date(2025, 8, 4))
    check(len(df) == 2, f"load_raw 應裁到窗口 2 筆，實際 {len(df)}")
    df_all = dataio.load_raw("024973", cfg=cfg)
    check(len(df_all) >= len(df), "不給窗口時讀整個窗口")
    print(f"[8] load_raw window: {len(df)} / {len(df_all)} 筆")

    # ---- 9. 舊呼叫端相容 -------------------------------------------------- #
    legacy = dataio.nav_csv_path("000369")
    check(legacy.name == "000369_daily_nav.csv", f"nav_csv_path 語意被改壞：{legacy}")
    check(
        dataio.nav_csv_path("000369", dataio.DEFAULT_OUTPUT_DIR) == legacy,
        "nav_csv_path(fund, output_dir) 必須與預設路徑一致",
    )
    # 真資料的標注 / 候選檔一定指得到檔案（不管新舊命名）。
    # 代碼不硬編，原因同第 3 節：raw retire 之後 000369 只剩候選檔。
    lab_entries = dataio.list_label_entries(cfg_real)
    cand_files = sorted(dataio.get_candidate_dir(cfg_real).glob("*.csv"))
    check(bool(lab_entries), "labelled 目錄不該是空的（清單要讀得到）")
    check(bool(cand_files), "candidates 目錄不該是空的（清單要讀得到）")
    check(all(e.path.exists() for e in lab_entries), "list_label_entries 指向不存在的檔")
    check(all(p.exists() for p in cand_files), "candidate 檔必須存在")
    # 相容 shim 指向「該檔最新窗口」
    raw_shim = dataio.raw_csv_path("024973", cfg=cfg)
    check(raw_shim.name == "024973_20250801_20250808.csv",
          f"raw_csv_path 應指向最新窗口：{raw_shim}")
    check(dataio.find_raw("024973", cfg=cfg) == raw_shim, "raw_csv_path 與 find_raw 不一致")
    print(f"[9] legacy compat: {legacy.name} / {raw_shim.name}")

    # ---- 10. in_progress：命名、清單、find -------------------------------- #
    tmp_prog = Path(tempfile.mkdtemp(prefix="dataio_prog_"))
    cfg_prog = make_cfg(tmp_prog)
    ip_dir = Path(cfg_prog["data"]["in_progress_dir"])
    check(dataio.get_in_progress_dir(cfg_prog) == ip_dir, "in_progress 目錄解析不對")
    check(ip_dir.is_absolute(), f"in_progress 目錄必須是絕對路徑：{ip_dir}")
    check(ip_dir.name == "in_progress", f"in_progress 目錄結尾必須是 in_progress：{ip_dir}")
    # 缺目錄 → 空 list／None，不拋錯
    check(dataio.list_in_progress_entries(cfg_prog) == [], "缺目錄時應回空 list")
    check(dataio.find_in_progress("024973", cfg=cfg_prog) is None, "缺目錄時 find 應回 None")
    # create=False 只算路徑、不建目錄（判斷「有沒有進度」不該留下空目錄）
    lazy = dataio.in_progress_path(
        "024973", date(2025, 8, 1), date(2025, 8, 8), cfg_prog, create=False
    )
    check(not ip_dir.exists(), f"create=False 時不該建立目錄：{ip_dir}")
    check(lazy.name == "024973_20250801_20250808.csv", f"進度檔名不對：{lazy.name}")
    check(lazy.parent == ip_dir, f"進度檔應落在 in_progress：{lazy.parent}")
    # 預設 create=True：真的要寫檔時把目錄建起來
    p = dataio.in_progress_path("024973", date(2025, 8, 1), date(2025, 8, 8), cfg_prog)
    check(ip_dir.is_dir() and p == lazy, f"預設應建立目錄並回同一路徑：{p}")
    # 兩份進度 + 一個不合命名 + 一個壞檔
    write_labels(p, [("2025-08-01", "2025-08-04", "human"), ("2025-08-05", "2025-08-08", "human")])
    write_labels(
        dataio.in_progress_path("000369", date(2024, 1, 2), date(2024, 1, 9), cfg_prog),
        [("2024-01-02", "2024-01-09", "manual")],
    )
    write_labels(ip_dir / "note.csv", [("2025-01-02", "2025-01-03", "human")])
    (ip_dir / "024973_20250901_20250902.csv").write_text("fund,start_date\n壞,檔", encoding="utf-8")
    entries = dataio.list_in_progress_entries(cfg_prog)
    names = [e.path.name for e in entries]
    check(len(entries) == 2, f"應解析 2 份進度（壞檔與不合命名要略過），實際 {len(entries)}：{names}")
    check("note.csv" not in names, f"不合窗口命名的不該列進來：{names}")
    check("024973_20250901_20250902.csv" not in names, f"壞檔應該略過：{names}")
    check(entries == sorted(entries, key=lambda e: (e.fund, e.start)), "進度清單要依 (fund, start) 排序")
    prog = [e for e in entries if e.fund == "024973"][0]
    check(prog.days == 2, f"days 應為段數 2，實際 {prog.days}")
    check((prog.start, prog.end) == (date(2025, 8, 1), date(2025, 8, 8)), f"窗口解析不對：{prog}")
    check(all(e.path.is_absolute() for e in entries), "進度清單路徑必須是絕對路徑")
    # find_in_progress：精確窗口命中；不給窗口取該檔的進度；範圍不符回 None
    hit = dataio.find_in_progress("024973", date(2025, 8, 1), date(2025, 8, 8), cfg_prog)
    check(hit == p, f"find_in_progress 沒命中：{hit}")
    check(dataio.find_in_progress("024973", cfg=cfg_prog) == p, "不給窗口時應回該檔的進度檔")
    check(dataio.find_in_progress("999999", cfg=cfg_prog) is None, "沒這檔應回 None")
    check(
        dataio.find_in_progress("024973", date(2025, 1, 1), date(2025, 1, 5), cfg_prog) is None,
        "窗口不符時不該拿別的進度",
    )
    # in_progress 不可混進 raw / labelled 的清單
    check(
        all(e.path.parent != ip_dir for e in dataio.list_raw_entries(cfg_prog)),
        "list_raw_entries 不該列出 in_progress",
    )
    check(
        all(e.path.parent != ip_dir for e in dataio.list_label_entries(cfg_prog)),
        "list_label_entries 不該列出 in_progress",
    )
    print(f"[10] in_progress: {len(entries)} 筆 / find={hit.name if hit else None}")

    # ---- 11. raw_data_span / retire_blockers：用「實際資料」判斷能不能退休 -- #
    # 真實案例（161725）：檔名 161725_20240901_20261204.csv 用的是「請求區間」，
    # 2024-09-01 是星期日，第一筆淨值其實是 2024-09-02。舊 retire_raw 拿檔名
    # 跟標注首段比 → 永遠擋；新的一律用檔案裡實際的首尾日比，才比得對。
    tmp_span = Path(tempfile.mkdtemp(prefix="dataio_span_"))
    cfg_span = make_cfg(tmp_span)
    raw_span_dir = Path(cfg_span["data"]["raw_dir"])
    FUND = "161725"
    win_start, win_end = date(2024, 9, 1), date(2024, 9, 27)  # 09-01 是星期日
    span_days = business_days(date(2024, 9, 2), 20)  # 實際資料從 09-02 起
    raw_span = raw_span_dir / "161725_20240901_20240927.csv"
    write_nav(raw_span, span_days)
    lp_span = dataio.label_path_for(FUND, win_start, win_end, cfg_span)

    span = dataio.raw_data_span(FUND, win_start, win_end, cfg_span)
    check(
        span == (date(2024, 9, 2), date(2024, 9, 27)),
        f"raw_data_span 要回檔案裡實際的首尾日（不是檔名）：{span}",
    )
    check(
        dataio.raw_data_span("999999", win_start, win_end, cfg_span) is None,
        "沒有原始檔時 raw_data_span 應回 None",
    )

    # (1) 找不到 raw 檔 → 不算 blocker（只從 labelled 開檔的窗口也要能完成）
    check(
        dataio.retire_blockers("999999", win_start, win_end, cfg_span) == [],
        "沒有原始檔時 retire_blockers 應回空 list（不是 blocker）",
    )

    # (2) 找不到 labelled → blocker
    blockers = dataio.retire_blockers(FUND, win_start, win_end, cfg_span)
    check(
        blockers == ["找不到標注檔 labelled/161725_20240901_20240927.csv"],
        f"沒有標注檔時的 blocker 不對：{blockers}",
    )

    # (3) 段數 < 2 → blocker
    write_labels(lp_span, [("2024-09-02", "2024-09-27", "human")])
    blockers = dataio.retire_blockers(FUND, win_start, win_end, cfg_span)
    check(
        blockers == ["標注只有 1 段（至少需 2 段）"],
        f"只有 1 段時的 blocker 不對：{blockers}",
    )

    # (4) 標注首尾＝資料實際首尾（檔名首日 09-01 仍對不上）→ 可以退休
    write_labels(
        lp_span,
        [("2024-09-02", "2024-09-13", "human"), ("2024-09-16", "2024-09-27", "human")],
    )
    check(
        dataio.retire_blockers(FUND, win_start, win_end, cfg_span) == [],
        "改名前的舊行為不該再擋：檔名 20240901、資料從 20240902 開始也要能退休",
    )
    deleted, message = dataio.retire_raw(FUND, win_start, win_end, cfg_span)
    check(deleted, f"實際首尾對得上時 retire_raw 應該歸檔得掉：{message}")
    check(
        "已歸檔" in message and "retired_raw" in message,
        f"成功訊息語感要保留（歸檔）：{message}",
    )
    check(
        dataio.retired_path(FUND, win_start, win_end, cfg_span).exists(),
        "retire_raw 之後歸檔檔應該存在",
    )

    # (5) raw 已被歸檔 → 沒有原始檔可退休，blockers 為空（完成流程照常）
    check(
        dataio.raw_data_span(FUND, win_start, win_end, cfg_span) is None,
        "raw 已歸檔後 raw_data_span 應回 None",
    )
    check(
        dataio.retire_blockers(FUND, win_start, win_end, cfg_span) == [],
        "raw 已歸檔後 retire_blockers 應回空 list",
    )
    check(
        not (raw_span).exists() and dataio.find_raw(FUND, cfg=cfg_span) is None,
        "歸檔後 non_labelled 不該還有這個檔",
    )

    # (6) 首段起日晚於資料首日 → blocker（訊息要指出「原始資料首日」）
    write_nav(raw_span, span_days)
    write_labels(
        lp_span,
        [("2024-09-03", "2024-09-13", "human"), ("2024-09-16", "2024-09-27", "human")],
    )
    blockers = dataio.retire_blockers(FUND, win_start, win_end, cfg_span)
    check(len(blockers) == 1, f"首段起日太晚應只有 1 條 blocker：{blockers}")
    check(
        "晚於原始資料首日 2024-09-02" in blockers[0],
        f"首段起日 blocker 文字不對：{blockers[0]}",
    )

    # (7) 末段迄日早於資料末日 → blocker，且 retire_raw 只回原因、不動檔案
    write_labels(
        lp_span,
        [("2024-09-02", "2024-09-13", "human"), ("2024-09-16", "2024-09-26", "human")],
    )
    blockers = dataio.retire_blockers(FUND, win_start, win_end, cfg_span)
    check(len(blockers) == 1, f"末段迄日太早應只有 1 條 blocker：{blockers}")
    check(
        "早於原始資料末日 2024-09-27" in blockers[0],
        f"末段迄日 blocker 文字不對：{blockers[0]}",
    )
    deleted, message = dataio.retire_raw(FUND, win_start, win_end, cfg_span)
    check(not deleted and message.startswith("未歸檔："), f"有 blocker 時不該歸檔：{message}")
    check("早於原始資料末日" in message, f"未歸檔訊息要帶原因：{message}")
    check(raw_span.exists(), "有 blocker 時 raw 檔必須留著")

    # (8) segments= 直接拿「即將寫入的段」判斷（finish() 寫檔前的預檢走這條）
    covering = [
        ("2024-09-02", "2024-09-20"),
        ("2024-09-23", "2024-09-27"),
    ]
    check(
        dataio.retire_blockers(FUND, win_start, win_end, cfg_span, segments=covering) == [],
        "segments= 蓋住實際首尾時應回空 list",
    )
    partial = [("2024-09-02", "2024-09-20"), ("2024-09-23", "2024-09-25")]
    blockers = dataio.retire_blockers(FUND, win_start, win_end, cfg_span, segments=partial)
    check(
        len(blockers) == 1 and "早於原始資料末日" in blockers[0],
        f"segments= 沒蓋住末日時應回 blocker：{blockers}",
    )

    # (9) 命中的原始檔不是這個窗口 → blocker（不誤刪覆蓋多個窗口的檔）
    blockers = dataio.retire_blockers(
        FUND, date(2024, 10, 1), date(2024, 10, 31), cfg_span
    )
    check(
        blockers == ["找到的原始檔 161725_20240901_20240927.csv 不是這個窗口"],
        f"命中別的窗口時的 blocker 不對：{blockers}",
    )
    print(f"[11] raw_data_span: {span} / blockers: {blockers}")

    # ---- 12. 前綴式代碼（指數）：SH000001 等要能當一般代碼解析 ------------- #
    # 資料層只認「檔名長相」，不該分基金或指數；改動只放寬代碼格式，
    # 純數字基金的解析與排序必須完全不變。
    tmp_idx = Path(tempfile.mkdtemp(prefix="dataio_index_"))
    cfg_idx = make_cfg(tmp_idx)
    idx_raw = Path(cfg_idx["data"]["raw_dir"])
    idx_days = business_days(date(2010, 1, 4), 10)
    write_nav(idx_raw / "SH000001_20100104_20111230.csv", idx_days)
    write_nav(idx_raw / "399006_20100104_20111230.csv", idx_days)
    idx_entries = dataio.list_raw_entries(cfg_idx)
    idx_names = [e.path.name for e in idx_entries]
    check(
        "SH000001_20100104_20111230.csv" in idx_names,
        f"前綴式代碼的窗口沒被列出：{idx_names}",
    )
    check(
        dataio.list_raw_funds(cfg=cfg_idx) == ["399006", "SH000001"],
        f"前綴式代碼應轉大寫且排序：{dataio.list_raw_funds(cfg=cfg_idx)}",
    )
    hit_idx = dataio.find_raw("SH000001", cfg=cfg_idx)
    check(
        hit_idx is not None and hit_idx.name == "SH000001_20100104_20111230.csv",
        f"find_raw('SH000001') 沒命中：{hit_idx}",
    )
    check(
        dataio.find_raw("SH000001", date(2010, 1, 4), date(2011, 12, 30), cfg_idx)
        == hit_idx,
        "find_raw 精確窗口應命中同一個檔",
    )
    check(
        dataio.window_from_stem("sh000001_20100104_20111230")[0] == "SH000001",
        "window_from_stem 應接受小寫並轉大寫",
    )
    check(
        dataio.raw_filename("SH000001", date(2010, 1, 4), date(2011, 12, 30))
        == "SH000001_20100104_20111230.csv",
        f"raw_filename 對前綴代碼不對：{dataio.raw_filename('SH000001', date(2010, 1, 4), date(2011, 12, 30))}",
    )
    lp_idx = dataio.label_path_for(
        "SH000001", date(2010, 1, 4), date(2011, 12, 30), cfg_idx
    )
    check(
        lp_idx.name == "SH000001_20100104_20111230.csv",
        f"label 檔名不對：{lp_idx.name}",
    )
    check(
        lp_idx.parent == Path(cfg_idx["data"]["label_dir"]),
        f"label 目錄不對：{lp_idx.parent}",
    )
    check(
        dataio.candidate_filename("SZ399006", date(2010, 1, 4), date(2011, 12, 30))
        == "SZ399006_20100104_20111230.csv",
        "candidate_filename 對前綴代碼不對",
    )
    # 純數字代碼行為不變（同一個 cfg 的第 4 節已經驗過清單，這裡再驗解析）
    check(
        dataio.window_from_stem("024973_20250801_20250808")[0] == "024973",
        "純數字代碼的 window_from_stem 被改壞",
    )
    check(
        dataio.fund_code_from_name("024973_daily_nav.csv") == "024973",
        "純數字舊命名的 fund_code_from_name 被改壞",
    )
    # 純數字窗口在「同一個目錄」裡跟前綴式代碼並存時仍正常（互不干擾）
    write_nav(idx_raw / "024973_20100104_20111230.csv", idx_days)
    check(
        dataio.list_raw_funds(cfg=cfg_idx) == ["024973", "399006", "SH000001"],
        f"純數字＋前綴式混排的排序不對：{dataio.list_raw_funds(cfg=cfg_idx)}",
    )
    check(
        dataio.find_raw("024973", cfg=cfg_idx) is not None
        and dataio.window_from_stem("024973_20100104_20111230")[0] == "024973",
        "純數字代碼在混排目錄中被改壞",
    )
    print(f"[12] prefix codes: {idx_names}")

    # ---- 13. 美股／海外 ETF ticker：窗口要能被列出來 ---------------------- #
    # 2026-12-10 修過的真實 bug：`_WINDOW_FUND` 只認純數字與「兩字母＋6 位數字」，
    # `USO_20200102_20201231.csv` 解析不出 fund 就整筆被丟掉，annotate／
    # annotate_gui 的清單完全看不到（檔在磁碟上卻無法標注）。
    tick_raw = tmp / "raw_ticker"
    tick_raw.mkdir()
    tick_days = [date(2020, 1, 2) + timedelta(days=i) for i in range(8)]
    for name in (
        "USO_20200102_20200113.csv",
        "KWEB_20200102_20200113.csv",
        "kweb_20200102_20200113.csv",  # 小寫也要認（解析時轉大寫）
        "readme.csv",  # 說明檔不該被當成窗口
    ):
        write_nav(tick_raw / name, tick_days)
    cfg_tick = {"data": {"raw_dir": str(tick_raw), "label_dir": str(tmp / "lab_ticker")}}
    tick_entries = dataio.list_raw_entries(cfg_tick)
    tick_funds = sorted({e.fund for e in tick_entries})
    check(
        tick_funds == ["KWEB", "USO"],
        f"ticker 窗口沒被列出來（readme.csv 也不該混進來）：{tick_funds}",
    )
    check(
        all(e.start == date(2020, 1, 2) for e in tick_entries),
        f"ticker 窗口的首日應取自檔名：{[(e.fund, e.start) for e in tick_entries]}",
    )
    check(
        dataio.window_from_stem("USO_20200102_20201231")[:1] == ("USO",)
        and dataio.window_from_stem("arkk_20220103_20221230")[0] == "ARKK",
        "window_from_stem 應認得 ticker 並轉大寫",
    )
    check(
        dataio.fund_code_from_name("GLD_daily_nav.csv") == "GLD"
        and dataio.raw_filename("USO", date(2020, 1, 2), date(2020, 12, 31))
        == "USO_20200102_20201231.csv",
        "ticker 的舊命名解析／新命名產生不對",
    )
    check(
        dataio.fund_code_from_name("readme.csv") is None,
        "普通小寫檔名不該被當成 ticker 代碼",
    )
    check(
        dataio.find_raw("USO", cfg=cfg_tick) is not None,
        "find_raw('USO') 應命中 ticker 窗口",
    )
    print(f"[13] ticker windows: {tick_funds}")

    # [14] review #22：跨磁碟（EXDEV）時 retire_raw 要「複製→fsync→rename→刪來源」，
    # 而不是回報失敗或留下半份檔。用假 os.replace 模擬第一次 rename 就 EXDEV。
    exdev_src = tmp / "non_labelled_exdev"
    exdev_dst = tmp / "retired_exdev"
    exdev_src.mkdir()
    exdev_dst.mkdir()
    exdev_file = exdev_src / "002910_20220101_20221231.csv"
    exdev_file.write_text("fund,start_date,end_date,label,scale,source,note\n", encoding="utf-8")
    exdev_target = exdev_dst / exdev_file.name

    class _Entry:  # retire_raw 只用到 .path
        path = exdev_file

    saved = (
        dataio.retire_blockers,
        dataio.find_entry,
        dataio.retired_path,
        dataio._unique_retired_path,
        os.replace,
    )
    first = {"flag": True}

    def _fake_replace(src, dst):
        if first["flag"]:
            first["flag"] = False
            raise OSError(errno.EXDEV, "cross-device link")
        return saved[4](src, dst)

    dataio.retire_blockers = lambda *a, **k: []
    dataio.find_entry = lambda *a, **k: _Entry()
    dataio.retired_path = lambda *a, **k: exdev_target
    dataio._unique_retired_path = lambda p: p
    os.replace = _fake_replace
    try:
        ok, msg = dataio.retire_raw("002910", "2022-01-01", "2022-12-31")
    finally:
        os.replace = saved[4]
        (
            dataio.retire_blockers,
            dataio.find_entry,
            dataio.retired_path,
            dataio._unique_retired_path,
        ) = saved[:4]
    check(ok, f"EXDEV 回退應成功：{msg}")
    check(exdev_target.exists(), "EXDEV 回退後目標檔不存在")
    check(
        exdev_target.read_text(encoding="utf-8")
        == "fund,start_date,end_date,label,scale,source,note\n",
        "EXDEV 回退後內容不一致",
    )
    check(not exdev_file.exists(), "EXDEV 回退後來源檔應刪除")
    check(not list(exdev_dst.glob("*.part")), "EXDEV 回退殘留 .part 半成品")
    print("[14] retire_raw EXDEV fallback")

    # 15. TRENDSEG_CONFIG 覆寫（實驗用替代 config；未設定時行為不變）
    with tempfile.TemporaryDirectory() as td:
        alt = Path(td) / "alt.toml"
        alt.write_text('[data]\nlabel_dir = "data/.tmp/X"\n', encoding="utf-8")
        old = os.environ.get("TRENDSEG_CONFIG")
        os.environ["TRENDSEG_CONFIG"] = str(alt)
        try:
            cfg_alt = dataio.load_config()
        finally:
            if old is None:
                os.environ.pop("TRENDSEG_CONFIG", None)
            else:
                os.environ["TRENDSEG_CONFIG"] = old
        check(cfg_alt.get("data", {}).get("label_dir") == "data/.tmp/X",
              "TRENDSEG_CONFIG 未生效")
        check(dataio.load_config().get("data", {}).get("label_dir") != "data/.tmp/X",
              "未設 TRENDSEG_CONFIG 時不應讀到替代檔")
    print("[15] TRENDSEG_CONFIG override")

    print(f"PASS: {CHECKS} checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
