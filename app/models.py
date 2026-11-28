"""领域逻辑：标注解析与校验、时间轴切片、裁决、换表保留、金标导出。

时间轴约定：区间均为 [start_ms, end_ms)，含起点、不含终点。
同一标注员的区间互不重叠，未被区间覆盖的位置即该标注员「缺标」。

切片（slice）：把两侧所有区间端点（含 0 与录音时长）排序后，相邻端点构成
的最小单元。每个切片内 A/B 两侧标签恒定，状态只有三种：
- agreed   两侧都标了且标签一致 -> 直接采用
- conflict 两侧都标了但标签不同 -> 需审核员裁决
- missing  至少一侧缺标        -> 仍算缺标，不能当成无人声
"""
from __future__ import annotations

import csv
import io
import sqlite3

from dataclasses import dataclass
from typing import Optional

VOICE = "voice"
SILENCE = "silence"
LABELS = (VOICE, SILENCE)
LABEL_CN = {VOICE: "有人声", SILENCE: "无人声"}
CN_TO_LABEL = {"有人声": VOICE, "无人声": SILENCE,
               "voice": VOICE, "silence": SILENCE}

AGREED = "agreed"
CONFLICT = "conflict"
MISSING = "missing"
STATE_CN = {AGREED: "双方一致", CONFLICT: "有分歧", MISSING: "缺标"}


class ValidationError(ValueError):
    """输入数据不合法（无效的表不应改动任何既有数据）。"""


class StaleVersionError(Exception):
    """页面基于旧版本提交：表已换新，旧页面的裁决/换表提交一律退回。"""


# --------------------------------------------------------------------------- #
# CSV 解析与校验
# --------------------------------------------------------------------------- #
def parse_label(raw: str) -> str:
    key = raw.strip()
    if key not in CN_TO_LABEL:
        raise ValidationError(f"标签只能是「有人声/无人声」（或 voice/silence），收到：{raw!r}")
    return CN_TO_LABEL[key]


def parse_csv_text(text: str) -> list[tuple[int, int, str]]:
    """解析标注 CSV。允许带表头 start_ms,end_ms,label，也允许不带表头。"""
    rows: list[tuple[int, int, str]] = []
    reader = csv.reader(io.StringIO(text))
    header_seen = False
    for line_no, raw in enumerate(reader, start=1):
        if not raw or all(not cell.strip() for cell in raw):
            continue  # 跳过空行
        cells = [cell.strip() for cell in raw]
        if not header_seen and cells == ["start_ms", "end_ms", "label"]:
            header_seen = True
            continue
        header_seen = True
        if len(cells) != 3:
            raise ValidationError(f"第 {line_no} 行应有 3 列 start_ms,end_ms,label，实际 {len(cells)} 列")
        try:
            start_ms = int(cells[0])
            end_ms = int(cells[1])
        except ValueError as exc:
            raise ValidationError(f"第 {line_no} 行起止毫秒必须是整数") from exc
        rows.append((start_ms, end_ms, parse_label(cells[2])))
    return rows


def validate_rows(rows: list[tuple[int, int, str]], duration_ms: int) -> list[tuple[int, int, str]]:
    """校验：边界合法（含起点不含终点、不超出录音）且同人区间不重叠。"""
    if not isinstance(duration_ms, int) or duration_ms <= 0:
        raise ValidationError("录音时长必须是正整数毫秒")
    ordered = sorted(rows, key=lambda r: (r[0], r[1]))
    prev_end = 0
    for start_ms, end_ms, label in ordered:
        if label not in LABELS:
            raise ValidationError(f"非法标签 {label!r}")
        if start_ms < 0:
            raise ValidationError(f"区间 [{start_ms}, {end_ms}) 起点不能为负")
        if end_ms <= start_ms:
            raise ValidationError(f"区间 [{start_ms}, {end_ms}) 必须满足 起点 < 终点")
        if end_ms > duration_ms:
            raise ValidationError(
                f"区间 [{start_ms}, {end_ms}) 超出录音时长 {duration_ms}ms"
            )
        if start_ms < prev_end:
            raise ValidationError(
                f"同一标注员的区间重叠：[{start_ms}, {end_ms}) 与前一区间（终点 {prev_end}）相交"
            )
        prev_end = end_ms
    return ordered


def decode_upload(file_storage) -> str:
    try:
        return file_storage.read().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError("CSV 文件必须是 UTF-8 编码") from exc


# --------------------------------------------------------------------------- #
# 时间轴切片
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Interval:
    start_ms: int
    end_ms: int
    label: str


def _probe_axis(
    conn: sqlite3.Connection,
    job: sqlite3.Row,
    annotator: str,
    start_ms: int,
    end_ms: int,
) -> tuple[Optional[str], bool, bool, bool]:
    """定点查询目标区间在该侧的情况，不读取整张标注表。

    每条子查询都能走 (job_id, annotator, version, start_ms) 或 end_ms 索引，
    耗时不随录音长度增长。返回 (覆盖 start_ms 的标签, start_ms 是否端点,
    end_ms 是否端点, 区间内是否还有端点)。
    """
    version = job["version_a"] if annotator == "A" else job["version_b"]
    params = {"job": job["id"], "ann": annotator, "ver": version,
              "s": start_ms, "e": end_ms}

    def before_col(column: str, point: str) -> str:
        return (
            f"(SELECT {column} FROM annotation WHERE job_id = :job"
            f" AND annotator = :ann AND version = :ver"
            f" AND start_ms <= :{point} ORDER BY start_ms DESC LIMIT 1)"
        )

    row = conn.execute(
        "SELECT"
        f" {before_col('label', 's')} AS cover_label,"
        f" {before_col('start_ms', 's')} AS cover_start,"
        f" {before_col('end_ms', 's')} AS cover_end,"
        f" {before_col('start_ms', 'e')} AS end_cover_start,"
        f" {before_col('end_ms', 'e')} AS end_cover_end,"
        " (SELECT MIN(start_ms) FROM annotation WHERE job_id = :job"
        "   AND annotator = :ann AND version = :ver AND start_ms > :s) AS next_start,"
        " (SELECT MIN(end_ms) FROM annotation WHERE job_id = :job"
        "   AND annotator = :ann AND version = :ver AND end_ms > :s) AS next_end",
        params,
    ).fetchone()

    duration_ms = job["duration_ms"]
    at_start = (
        start_ms in (0, duration_ms)
        or row["cover_start"] == start_ms
        or row["cover_end"] == start_ms
    )
    at_end = (
        end_ms in (0, duration_ms)
        or row["end_cover_start"] == end_ms
        or row["end_cover_end"] == end_ms
    )
    label = row["cover_label"] if row["cover_end"] is not None and row["cover_end"] > start_ms else None
    has_inner = any(
        point is not None and start_ms < point < end_ms
        for point in (row["next_start"], row["next_end"])
    )
    return label, at_start, at_end, has_inner


def build_slices(
    intervals_a: list[Interval],
    intervals_b: list[Interval],
    duration_ms: int,
) -> list[dict]:
    boundaries = {0, duration_ms}
    for iv in (*intervals_a, *intervals_b):
        boundaries.add(iv.start_ms)
        boundaries.add(iv.end_ms)
    points = sorted(boundaries)

    # 两个游标线性推进：端点已排序，无需为每个切片二分/重建起点列表
    slices: list[dict] = []
    idx_a = idx_b = 0
    for start_ms, end_ms in zip(points, points[1:]):
        while idx_a < len(intervals_a) and intervals_a[idx_a].end_ms <= start_ms:
            idx_a += 1
        while idx_b < len(intervals_b) and intervals_b[idx_b].end_ms <= start_ms:
            idx_b += 1
        iv_a = intervals_a[idx_a] if idx_a < len(intervals_a) else None
        iv_b = intervals_b[idx_b] if idx_b < len(intervals_b) else None
        label_a = iv_a.label if iv_a is not None and iv_a.start_ms <= start_ms else None
        label_b = iv_b.label if iv_b is not None and iv_b.start_ms <= start_ms else None
        if label_a is not None and label_b is not None:
            if label_a == label_b:
                state, result = AGREED, label_a
            else:
                state, result = CONFLICT, None
        else:
            state, result = MISSING, None
        slices.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "label_a": label_a,
                "label_b": label_b,
                "state": state,
                "result": result,  # 已定标签；None 表示尚无确定标签
            }
        )
    return slices


# --------------------------------------------------------------------------- #
# 数据存取辅助
# --------------------------------------------------------------------------- #
def _intervals(rows) -> list[Interval]:
    return [Interval(r["start_ms"], r["end_ms"], r["label"]) for r in rows]


def get_job(conn: sqlite3.Connection, job_id: int) -> sqlite3.Row:
    job = conn.execute("SELECT * FROM job WHERE id = ?", (job_id,)).fetchone()
    if job is None:
        raise ValidationError(f"任务 #{job_id} 不存在")
    return job


def _current_annotations(conn: sqlite3.Connection, job: sqlite3.Row, annotator: str):
    version = job["version_a"] if annotator == "A" else job["version_b"]
    return conn.execute(
        "SELECT * FROM annotation WHERE job_id = ? AND annotator = ? AND version = ?"
        " ORDER BY start_ms",
        (job["id"], annotator, version),
    ).fetchall()


def build_view(conn: sqlite3.Connection, job: sqlite3.Row) -> list[dict]:
    """构造当前版本下的时间轴视图，并挂上有效裁决。"""
    rows_a = _current_annotations(conn, job, "A")
    rows_b = _current_annotations(conn, job, "B")
    slices = build_slices(_intervals(rows_a), _intervals(rows_b), job["duration_ms"])

    active = conn.execute(
        "SELECT * FROM adjudication WHERE job_id = ? AND active = 1"
        " ORDER BY start_ms",
        (job["id"],),
    ).fetchall()

    for sl in slices:
        if sl["state"] != CONFLICT:
            continue
        for adj in active:
            # 换表保留的裁决可能恰好覆盖多个相邻切片（同标签同依据被合并），
            # 只要完整覆盖该切片就应采用，而不是要求起止完全相等。
            if adj["start_ms"] <= sl["start_ms"] and adj["end_ms"] >= sl["end_ms"]:
                sl["result"] = adj["label"]
                sl["adjudication_id"] = adj["id"]
                break
    return slices


def gold_ready(slices: list[dict]) -> bool:
    """由切片视图判断全段是否都有确定标签（页面展示用）。"""
    return all(sl["result"] is not None for sl in slices)


def gold_csv(slices: list[dict]) -> str:
    """由切片视图直接生成金标（测试/诊断用；下载链路走缓存）。"""
    if not gold_ready(slices):
        raise ValidationError("仍有切片没有确定标签（分歧未裁决或存在缺标），不能生成金标")
    segments = _merge_segments(
        (sl["start_ms"], sl["end_ms"], sl["result"])
        for sl in slices
        if sl["result"] is not None
    )
    return _csv_from_segments(segments)


def _csv_from_segments(segments) -> str:
    """把已合并的连续标签段写成金标 CSV（带表头，无 BOM，由路由加 BOM）。"""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["start_ms", "end_ms", "label"])
    for start_ms, end_ms, label in segments:
        writer.writerow([start_ms, end_ms, LABEL_CN[label]])
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 金标连续段缓存
#
# 下载链路不重算时间轴：把「相邻且同标签的确定切片」预先合并进
# gold_segment 表，下载时直接顺序读出。缓存按 job 上的 A/B 版本号标记，
# 只有版本一致时才是当前状态的导出数据。
#
# - 首次准备（建任务）与换表：允许全段重算一次；
# - 单段裁决：只替换受影响区间并尝试与左右相邻同标签段合并；
# - 旧库（无缓存）：首次下载/裁决时补建一次。
# --------------------------------------------------------------------------- #
def _merge_segments(pieces) -> list[list]:
    merged: list[list] = []
    for start_ms, end_ms, label in sorted(pieces):
        if merged and merged[-1][2] == label and merged[-1][1] == start_ms:
            merged[-1][1] = end_ms
        else:
            merged.append([start_ms, end_ms, label])
    return merged


def _determined_segments(slices: list[dict]) -> list[list]:
    return _merge_segments(
        (sl["start_ms"], sl["end_ms"], sl["result"])
        for sl in slices
        if sl["result"] is not None
    )


def _uncertain_counts(slices: list[dict]) -> tuple[int, int]:
    missing = sum(sl["state"] == MISSING for sl in slices)
    pending = sum(sl["state"] == CONFLICT and sl["result"] is None for sl in slices)
    return missing, pending


def _store_gold_full(
    conn: sqlite3.Connection,
    job_id: int,
    version_a: int,
    version_b: int,
    slices: list[dict],
) -> None:
    """全段写入缓存（仅建任务/换表/旧库首次准备时使用）。"""
    segments = _determined_segments(slices)
    conn.execute("DELETE FROM gold_segment WHERE job_id = ?", (job_id,))
    conn.executemany(
        "INSERT INTO gold_segment (job_id, version_a, version_b, start_ms, end_ms, label)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [(job_id, version_a, version_b, s, e, lab) for s, e, lab in segments],
    )
    conn.execute(
        "UPDATE job SET gold_version_a = ?, gold_version_b = ? WHERE id = ?",
        (version_a, version_b, job_id),
    )
    # 只保留当前版本标记的缓存行，避免历史版本的行无限累积
    conn.execute(
        "DELETE FROM gold_segment WHERE job_id = ?"
        " AND (version_a <> ? OR version_b <> ?)",
        (job_id, version_a, version_b),
    )


def gold_cache_current(job: sqlite3.Row) -> bool:
    return (
        job["gold_version_a"] == job["version_a"]
        and job["gold_version_b"] == job["version_b"]
    )


def ensure_gold_cache(conn: sqlite3.Connection, job: sqlite3.Row) -> sqlite3.Row:
    """缓存缺失或版本不匹配时全段补建一次。

    只在旧库首次准备时发生；建任务/换表已提前写好缓存。
    """
    if gold_cache_current(job):
        return job
    slices = build_view(conn, job)
    _store_gold_full(
        conn, job["id"], job["version_a"], job["version_b"], slices
    )
    return get_job(conn, job["id"])


def _apply_gold_edit(
    conn: sqlite3.Connection,
    job: sqlite3.Row,
    start_ms: int,
    end_ms: int,
    label: str,
) -> None:
    """裁决落地后只改动受影响的标签段，并合并左右同标签的相邻段。

    长段被改判切开时自然得到多段；新标签与两侧相同则合成一段。
    """
    # 连续段互不重叠，与目标起点/终点相交或紧邻的至多几条；
    # 用 (start_ms, end_ms) 两个有界查询定位，避免随历史段数增长而全表扫描。
    version = {"job": job["id"], "va": job["version_a"], "vb": job["version_b"]}
    around = conn.execute(
        "SELECT * FROM gold_segment WHERE job_id = :job"
        " AND version_a = :va AND version_b = :vb"
        " AND end_ms >= :s AND start_ms < :e"
        " UNION ALL "
        "SELECT * FROM gold_segment WHERE job_id = :job"
        " AND version_a = :va AND version_b = :vb"
        " AND start_ms = :e AND label = :lab"
        " ORDER BY start_ms LIMIT 4",
        {**version, "s": start_ms, "e": end_ms, "lab": label},
    ).fetchall()

    pieces: list[tuple[int, int, str]] = [(start_ms, end_ms, label)]
    delete_ids: list[int] = []
    for row in around:
        overlaps = row["start_ms"] < end_ms and row["end_ms"] > start_ms
        touches = (
            row["end_ms"] == start_ms or row["start_ms"] == end_ms
        ) and row["label"] == label
        if overlaps:
            delete_ids.append(row["id"])
            if row["start_ms"] < start_ms:
                pieces.append((row["start_ms"], start_ms, row["label"]))
            if row["end_ms"] > end_ms:
                pieces.append((end_ms, row["end_ms"], row["label"]))
        elif touches:
            delete_ids.append(row["id"])
            pieces.append((row["start_ms"], row["end_ms"], row["label"]))

    if delete_ids:
        conn.executemany(
            "DELETE FROM gold_segment WHERE id = ?", [(i,) for i in delete_ids]
        )
    conn.executemany(
        "INSERT INTO gold_segment (job_id, version_a, version_b, start_ms, end_ms, label)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [
            (job["id"], job["version_a"], job["version_b"], s, e, lab)
            for s, e, lab in _merge_segments(pieces)
        ],
    )


def _read_cached_gold(conn: sqlite3.Connection, job: sqlite3.Row) -> str:
    """从已合并的连续段生成 CSV；资格与内容都来自同一快照。

    资格只认「缓存版本 = 当前版本 + 连续段正好铺满全段」：换表后若出现
    缺标或待裁，连续段会有缺口，旧缓存自然被拒绝；版本不符的旧缓存也
    绝不会被当作可下载数据。
    """
    if not gold_cache_current(job):
        raise ValidationError("表已换新，旧的金标数据已失效，请刷新页面后重试")
    rows = conn.execute(
        "SELECT start_ms, end_ms, label FROM gold_segment"
        " WHERE job_id = ? AND version_a = ? AND version_b = ? ORDER BY start_ms",
        (job["id"], job["version_a"], job["version_b"]),
    ).fetchall()
    segments = [(r["start_ms"], r["end_ms"], r["label"]) for r in rows]
    expected = 0
    for start, end, _ in segments:
        if start != expected or end <= start:
            break
        expected = end
    if expected != job["duration_ms"]:
        raise ValidationError("仍有切片没有确定标签（分歧未裁决或存在缺标），不能生成金标")
    return _csv_from_segments(segments)


def _prepare_gold(conn: sqlite3.Connection, job: sqlite3.Row):
    """为当前版本全段构建一次导出数据，返回 (slices, missing, pending)。

    写入失败时回滚并按写入前状态返回，不影响本次输出。
    """
    slices = build_view(conn, job)
    missing, pending = _uncertain_counts(slices)
    try:
        _store_gold_full(conn, job["id"], job["version_a"], job["version_b"], slices)
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
    return slices, missing, pending


def gold_availability(conn: sqlite3.Connection, job: sqlite3.Row) -> bool:
    """是否可下载：缓存版本对应当前表，且连续段正好铺满全段。

    只看已提交的缓存内容，不重算时间轴；列表/详情页与下载接口共用同一判定。
    """
    if not gold_cache_current(job):
        return False
    rows = conn.execute(
        "SELECT start_ms, end_ms FROM gold_segment"
        " WHERE job_id = ? AND version_a = ? AND version_b = ? ORDER BY start_ms",
        (job["id"], job["version_a"], job["version_b"]),
    ).fetchall()
    expected = 0
    for row in rows:
        if row["start_ms"] != expected:
            return False
        expected = row["end_ms"]
    return expected == job["duration_ms"]


def gold_csv_for_job(conn: sqlite3.Connection, job_id: int) -> tuple[sqlite3.Row, str]:
    """下载链路：同一快照内校验资格、版本并读取连续段。

    首次为旧库准备导出数据（或换表后的第一次下载，正常情况下换表时已备好）
    允许全段重算一次；此后直接按已合并的连续段供数。
    """
    if not conn.in_transaction:
        conn.execute("BEGIN")  # 资格、版本与内容读取同一快照
    try:
        job = get_job(conn, job_id)
        if gold_cache_current(job):
            body = _read_cached_gold(conn, job)
            conn.commit()
            return job, body

        # 尚未为当前版本准备过导出数据：全段构建一次
        slices, missing, pending = _prepare_gold(conn, job)
        if missing or pending:
            raise ValidationError("仍有切片没有确定标签（分歧未裁决或存在缺标），不能生成金标")
        return job, _csv_from_segments(_determined_segments(slices))
    except Exception:
        # 校验失败不留下半提交状态；资格与内容始终来自同一快照
        conn.rollback()
        raise


# --------------------------------------------------------------------------- #
# 建任务
# --------------------------------------------------------------------------- #
def create_job(
    conn: sqlite3.Connection,
    name: str,
    duration_ms: int,
    rows_a: list[tuple[int, int, str]],
    rows_b: list[tuple[int, int, str]],
) -> int:
    name = (name or "").strip() or "未命名录音"
    # 两张表都先校验通过，再写库；任一非法则不产生任何改动
    rows_a = validate_rows(rows_a, duration_ms)
    rows_b = validate_rows(rows_b, duration_ms)
    cur = conn.execute(
        "INSERT INTO job (name, duration_ms, version_a, version_b) VALUES (?, ?, 1, 1)",
        (name, duration_ms),
    )
    job_id = cur.lastrowid
    conn.executemany(
        "INSERT INTO annotation (job_id, annotator, version, start_ms, end_ms, label)"
        " VALUES (?, 'A', 1, ?, ?, ?)",
        [(job_id, s, e, lab) for s, e, lab in rows_a],
    )
    conn.executemany(
        "INSERT INTO annotation (job_id, annotator, version, start_ms, end_ms, label)"
        " VALUES (?, 'B', 1, ?, ?, ?)",
        [(job_id, s, e, lab) for s, e, lab in rows_b],
    )
    # 建任务时全段构建一次导出数据；此后下载直接读已合并的连续标签段
    job = get_job(conn, job_id)
    _store_gold_full(conn, job_id, job["version_a"], job["version_b"],
                     build_view(conn, job))
    return job_id


# --------------------------------------------------------------------------- #
# 换表：保留原判未变部分的裁决；作废部分永不恢复
# --------------------------------------------------------------------------- #
def _merge_pieces(pieces: list[tuple[int, int, str, Optional[str], Optional[str]]]):
    """把相邻且标签/原判依据完全相同的保留片段合并回一个裁决区间。"""
    merged: list[list] = []
    for s, e, label, basis_a, basis_b in sorted(pieces):
        if (
            merged
            and merged[-1][1] == s
            and merged[-1][2] == label
            and merged[-1][3] == basis_a
            and merged[-1][4] == basis_b
        ):
            merged[-1][1] = e
        else:
            merged.append([s, e, label, basis_a, basis_b])
    return merged


def replace_table(
    conn: sqlite3.Connection,
    job_id: int,
    annotator: str,
    new_rows: list[tuple[int, int, str]],
    expected_version_a: int,
    expected_version_b: int,
) -> None:
    if annotator not in ("A", "B"):
        raise ValidationError("标注员只能是 A 或 B")
    job = get_job(conn, job_id)
    if job["version_a"] != expected_version_a or job["version_b"] != expected_version_b:
        raise StaleVersionError("表已换新，旧页面的提交已退回，请刷新后再操作")

    # 先校验新表；非法则直接抛错，库内原标注与裁决保持不变
    new_rows = validate_rows(new_rows, job["duration_ms"])

    other = "B" if annotator == "A" else "A"
    other_rows = _current_annotations(conn, job, other)
    new_intervals = [Interval(s, e, lab) for s, e, lab in new_rows]
    new_slices = build_slices(
        new_intervals if annotator == "A" else _intervals(other_rows),
        new_intervals if annotator == "B" else _intervals(other_rows),
        job["duration_ms"],
    )

    old_active = conn.execute(
        "SELECT * FROM adjudication WHERE job_id = ? AND active = 1",
        (job_id,),
    ).fetchall()

    # 在新时间轴上找出「双方原判都没变」且被旧裁决覆盖的部分
    kept_pieces: list[tuple[int, int, str, Optional[str], Optional[str]]] = []
    for sl in new_slices:
        if sl["state"] != CONFLICT:
            continue
        for old in old_active:
            inter_s = max(sl["start_ms"], old["start_ms"])
            inter_e = min(sl["end_ms"], old["end_ms"])
            if (
                inter_s < inter_e
                and old["basis_a"] == sl["label_a"]
                and old["basis_b"] == sl["label_b"]
            ):
                kept_pieces.append(
                    (inter_s, inter_e, old["label"], sl["label_a"], sl["label_b"])
                )
    kept = _merge_pieces(kept_pieces)

    # 旧有效裁决一律标记作废（作废记录不会随原判改回而恢复）；
    # 能保留的部分以新裁决区间重新落库。
    conn.execute(
        "UPDATE adjudication SET active = 0, void_reason = ?, voided_at = datetime('now')"
        " WHERE job_id = ? AND active = 1",
        (f"table_replaced_{annotator}", job_id),
    )
    conn.executemany(
        "INSERT INTO adjudication (job_id, start_ms, end_ms, label, basis_a, basis_b, active)"
        " VALUES (?, ?, ?, ?, ?, ?, 1)",
        [(job_id, s, e, label, ba, bb) for s, e, label, ba, bb in kept],
    )

    side_version_col = "version_a" if annotator == "A" else "version_b"
    old_version = job[side_version_col]
    new_version = old_version + 1
    conn.execute(
        "DELETE FROM annotation WHERE job_id = ? AND annotator = ? AND version = ?",
        (job_id, annotator, old_version),
    )
    conn.executemany(
        "INSERT INTO annotation (job_id, annotator, version, start_ms, end_ms, label)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [(job_id, annotator, new_version, s, e, lab) for s, e, lab in new_rows],
    )
    conn.execute(
        f"UPDATE job SET {side_version_col} = ? WHERE id = ?",
        (new_version, job_id),
    )
    # 换表后在新版本上全段重算一次导出数据（此后下载仍直接读缓存）
    new_job = get_job(conn, job_id)
    _store_gold_full(conn, job_id, new_job["version_a"], new_job["version_b"],
                     build_view(conn, new_job))


# --------------------------------------------------------------------------- #
# 裁决
# --------------------------------------------------------------------------- #
def adjudicate(
    conn: sqlite3.Connection,
    job_id: int,
    start_ms: int,
    end_ms: int,
    label: str,
    expected_version_a: int,
    expected_version_b: int,
) -> None:
    job = get_job(conn, job_id)
    if job["version_a"] != expected_version_a or job["version_b"] != expected_version_b:
        raise StaleVersionError("表已换新，旧页面的裁决提交已退回，请刷新后再裁决")
    if label not in LABELS:
        raise ValidationError("裁决标签只能是「有人声」或「无人声」")
    cache_current = gold_cache_current(job)

    # 只做目标区间附近的定点查询，不读取整表、也不重建整条时间轴。
    # 合法目标必须是合并时间轴上的一个切片：两端至少是一侧的端点，
    # 且两侧在区间内部都没有别的端点。
    if not (0 <= start_ms < end_ms <= job["duration_ms"]):
        raise ValidationError(
            f"[{start_ms}, {end_ms}) 不是当前版本上的待裁决分歧区间，请刷新页面"
        )
    points = []
    labels = {}
    inner = False
    for annotator in ("A", "B"):
        side_label, start_is_point, end_is_point, has_inner = _probe_axis(
            conn, job, annotator, start_ms, end_ms
        )
        points.append((start_is_point, end_is_point))
        labels[annotator] = side_label
        inner = inner or has_inner
    label_a, label_b = labels["A"], labels["B"]
    if (
        not any(p[0] for p in points)
        or not any(p[1] for p in points)
        or inner
        or label_a is None
        or label_b is None
        or label_a == label_b
    ):
        raise ValidationError(
            f"[{start_ms}, {end_ms}) 不是当前版本上的待裁决分歧区间，请刷新页面"
        )
    target = {"start_ms": start_ms, "end_ms": end_ms,
              "label_a": label_a, "label_b": label_b}

    # 缓存落后于当前版本（旧库首次裁决）时，先按严格时间轴全段补建一次
    if not cache_current:
        slices = build_view(conn, job)
        if not any(
            sl["start_ms"] == start_ms and sl["end_ms"] == end_ms
            and sl["state"] == CONFLICT
            for sl in slices
        ):
            raise ValidationError(
                f"[{start_ms}, {end_ms}) 不是当前版本上的待裁决分歧区间，请刷新页面"
            )
        _store_gold_full(conn, job_id, job["version_a"], job["version_b"], slices)
        job = get_job(conn, job_id)

    # 只处理与目标区间重叠的有效裁决；其余裁决不读也不重写。
    overlapping = conn.execute(
        "SELECT * FROM adjudication WHERE job_id = ? AND active = 1"
        " AND end_ms > ? AND start_ms < ? ORDER BY start_ms",
        (job_id, start_ms, end_ms),
    ).fetchall()
    # 通用拆分：重叠裁决的中间段被新裁决替换，两侧保留
    rebuilt: list[tuple[int, int, str, Optional[str], Optional[str]]] = []
    for old in overlapping:
        if old["start_ms"] < start_ms:
            rebuilt.append((old["start_ms"], start_ms, old["label"],
                            old["basis_a"], old["basis_b"]))
        if old["end_ms"] > end_ms:
            rebuilt.append((end_ms, old["end_ms"], old["label"],
                            old["basis_a"], old["basis_b"]))
    if rebuilt:
        conn.executemany(
            "DELETE FROM adjudication WHERE id = ?",
            [(old["id"],) for old in overlapping],
        )
        conn.executemany(
            "INSERT INTO adjudication"
            " (job_id, start_ms, end_ms, label, basis_a, basis_b, active)"
            " VALUES (?, ?, ?, ?, ?, ?, 1)",
            [(job_id, s, e, lab, ba, bb) for s, e, lab, ba, bb in rebuilt],
        )
    elif overlapping:
        conn.executemany(
            "DELETE FROM adjudication WHERE id = ?",
            [(old["id"],) for old in overlapping],
        )
    conn.execute(
        "INSERT INTO adjudication (job_id, start_ms, end_ms, label, basis_a, basis_b, active)"
        " VALUES (?, ?, ?, ?, ?, ?, 1)",
        (job_id, start_ms, end_ms, label, target["label_a"], target["label_b"]),
    )

    # 导出只短查询目标区间附近的标签段，并合并左右同标签相邻段
    _apply_gold_edit(conn, job, start_ms, end_ms, label)
