"""
traffic_source.py —— 外部真实流量（阿里云 PTS 等 CSV 导出）的解析、校验与重采样。

职责边界（全部集中在这里，避免与 traffic_generator 出现两套实现）：

1. **列识别**：表头关键字优先，内容兜底；支持中文/英文列名、无表头导出；
2. **校验**：重复时间、时间倒序、负值、长缺口一律在导入期报错，禁止静默通过；
3. **重采样**：源粒度小于控制周期 → 按真实时间分箱取均值；源粒度大于控制周期
   → 上采样插值（10s 数据喂 5s 周期不会被压成 1 行）；
4. **溯源**：返回 `source_meta`，记录用了哪一列、源粒度、重采样方向、跳过行数，
   由调用方写进 `TrafficScenario.source_meta` / `to_manifest()`。

本模块不导入 traffic_generator，避免循环导入。
"""

from __future__ import annotations

import csv
import math
import os
import re
import unicodedata
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# 列名候选
# --------------------------------------------------------------------------- #
_RATE_COLUMNS = ("arrival_rps", "rps", "qps", "tps", "请求数/s", "请求速率",
                 "平均rps", "throughput", "requests/s", "request/s", "req/s")
_COUNT_COLUMNS = ("请求数", "总请求数", "请求总数", "requests", "request_count", "count")
_TIME_COLUMNS = ("timestamp", "datetime", "time", "ts", "时间", "采样时间", "时间点")
_NULL_TOKENS = {"", "-", "--", "null", "none", "n/a", "nan", "na"}

# 时间轴合理区间与缺口判定（缺口默认 2×：1s 源缺 1 个点可插值，缺 2 个点即报错）
_MIN_SRC_STEP = 0.2
_MAX_SRC_STEP = 3600.0
DEFAULT_GAP_FACTOR = 2.0


# --------------------------------------------------------------------------- #
# 单元格解析
# --------------------------------------------------------------------------- #
def _norm_cell(cell: object) -> str:
    """归一化单元格：NFKC（全角转半角）+ 去 BOM/引号/空白 + 小写。"""
    text = str(cell if cell is not None else "")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufeff", "").strip().strip('"').strip("'")
    return text.replace("（", "(").replace("）", ")").lower()


def _contains(haystack: str, needle: str) -> bool:
    """ASCII 列名按词边界匹配，避免 'ts' 命中 'requests' 这类误判。"""
    if re.search(r"[a-z]", needle):
        pattern = rf"(^|[^a-z]){re.escape(needle)}([^a-z]|$)"
        return re.search(pattern, haystack) is not None
    return needle in haystack


def _to_float(cell: object) -> Optional[float]:
    """解析数值单元格；只接受完整数值或带单位后缀的数值，绝不按前缀截断。"""
    raw = _norm_cell(cell).replace(",", "").replace(" ", "")
    if raw in _NULL_TOKENS:
        return None
    try:
        return float(raw)
    except ValueError:
        matched = re.fullmatch(r"([-+]?\d+(?:\.\d+)?)([a-z%/]+|次|个|条)?", raw)
        return float(matched.group(1)) if matched else None


def _to_epoch_seconds(cell: object) -> Optional[float]:
    """时间列 → 秒（毫秒时间戳自动折算）。仅用于建立时间轴。"""
    text = str(cell if cell is not None else "").strip().strip('"').strip("'")
    if not text or _norm_cell(text) in _NULL_TOKENS:
        return None
    try:
        value = float(text.replace(",", ""))
        return value / 1000.0 if abs(value) > 1e11 else value
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("/", "-").replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    parts = text.split(":")
    if len(parts) >= 2:
        try:
            seconds = float(parts[-1])
            minutes = float(parts[-2])
            hours = float(parts[-3]) if len(parts) >= 3 else 0.0
            return hours * 3600.0 + minutes * 60.0 + seconds
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- #
# 表头与列定位
# --------------------------------------------------------------------------- #
def _pick_column(header: Sequence[str], candidates: Sequence[str],
                 exclude: Sequence[str] = ()) -> Optional[str]:
    """按候选名挑列：先精确匹配，再按词边界模糊匹配。"""
    pairs = [(_norm_cell(name), name) for name in header]
    pairs = [(norm, name) for norm, name in pairs
             if not any(hint in norm for hint in exclude)]
    for candidate in candidates:
        for norm, name in pairs:
            if norm == candidate:
                return name
    for candidate in candidates:
        for norm, name in pairs:
            if _contains(norm, candidate):
                return name
    return None


def match_column(header: Sequence[str], name: str) -> Optional[str]:
    """按用户显式给出的列名匹配表头（精确优先，其次词边界包含）。"""
    target = _norm_cell(name)
    for candidate in header:
        if _norm_cell(candidate) == target:
            return candidate
    for candidate in header:
        if _contains(_norm_cell(candidate), target):
            return candidate
    return None


def _is_data_row(row: Sequence[str]) -> bool:
    """一行是否就是数据行：每个单元格要么是数值，要么是可解析的时间。"""
    cells = [cell for cell in row if str(cell or "").strip()]
    if not cells:
        return False
    for cell in cells:
        if _to_float(cell) is None and _to_epoch_seconds(cell) is None:
            return False
    return True


def _locate_header(rows: Sequence[Sequence[str]], scan: int = 20) -> Optional[int]:
    """定位表头行；整表没有表头（首行即数据）时返回 None。"""
    keywords = _RATE_COLUMNS + _COUNT_COLUMNS + _TIME_COLUMNS
    fallback: Optional[int] = None
    for index, row in enumerate(rows[:scan]):
        cells = [_norm_cell(cell) for cell in row if str(cell or "").strip()]
        if len(cells) < 2:
            continue
        hits = sum(1 for cell in cells if any(_contains(cell, k) for k in keywords))
        if hits >= 2:
            return index
        if hits >= 1 and fallback is None:
            fallback = index
    if fallback is not None:
        return fallback
    return None if _is_data_row(rows[0]) else 0


# --------------------------------------------------------------------------- #
# 内容兜底：数值列 / 文本时间列 / epoch 时间列
# --------------------------------------------------------------------------- #
def _numeric_columns(header: Sequence[str], body: Sequence[Sequence[str]],
                     exclude: Sequence[int] = ()) -> Dict[int, List[str]]:
    found: Dict[int, List[str]] = {}
    for index in range(len(header)):
        if index in exclude:
            continue
        cells = [row[index] for row in body
                 if index < len(row) and str(row[index] or "").strip()]
        if len(cells) < 2:
            continue
        parsed = sum(1 for cell in cells if _to_float(cell) is not None)
        if parsed / len(cells) >= 0.9:
            found[index] = cells
    return found


def _is_epoch_column(cells: Sequence[str]) -> bool:
    numbers = [value for value in (_to_float(cell) for cell in cells) if value is not None]
    if len(numbers) < 2:
        return False
    return min(numbers) >= 1e6 and all(b >= a for a, b in zip(numbers, numbers[1:]))


def _string_time_columns(header: Sequence[str], body: Sequence[Sequence[str]],
                         exclude: Sequence[int] = ()) -> Dict[int, List[str]]:
    found: Dict[int, List[str]] = {}
    for index in range(len(header)):
        if index in exclude:
            continue
        cells = [row[index] for row in body
                 if index < len(row) and str(row[index] or "").strip()]
        if len(cells) < 2:
            continue
        as_time = sum(1 for cell in cells if _to_epoch_seconds(cell) is not None)
        as_number = sum(1 for cell in cells if _to_float(cell) is not None)
        if as_time / len(cells) >= 0.9 and as_number / len(cells) < 0.5:
            found[index] = cells
    return found


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def _read_text(path: str) -> str:
    """按 BOM/编码探测读文本；xlsx / HTML 给出明确提示而不是解析成垃圾。"""
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith(b"PK\x03\x04"):
        raise ValueError(f"{path} 是 xlsx/zip 文件，请在 PTS 或 Excel 中另存为 CSV 后再试。")
    probe = raw[:2048].lstrip().lower()
    if probe.startswith(b"<html") or b"<table" in probe:
        raise ValueError(f"{path} 是 HTML 报表，请导出为 CSV 后再试。")
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _sniff_delimiter(text: str) -> str:
    sample = [line for line in text.splitlines()[:50] if line.strip()][:20]
    if not sample:
        return ","
    best, best_score = ",", -1
    for delimiter in (",", ";", "\t", "|"):
        score = sum(line.count(delimiter) for line in sample)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _read_rows(path: str) -> List[List[str]]:
    text = _read_text(path)
    delimiter = _sniff_delimiter(text)
    return [[cell.strip() for cell in row]
            for row in csv.reader(text.splitlines(), delimiter=delimiter)]


def _collect(body: Sequence[Sequence[str]], idx_value: int,
             idx_time: Optional[int]) -> Tuple[List[float], List[Optional[float]], int]:
    """逐行取值；返回 (values, times, skipped)。"""
    values: List[float] = []
    times: List[Optional[float]] = []
    skipped = 0
    for row in body:
        if not any(str(cell or "").strip() for cell in row):
            continue
        value = _to_float(row[idx_value]) if idx_value < len(row) else None
        if value is None:
            skipped += 1
            continue
        values.append(value)
        if idx_time is not None:
            times.append(_to_epoch_seconds(row[idx_time]) if idx_time < len(row) else None)
    return values, times, skipped


# --------------------------------------------------------------------------- #
# 校验（不允许静默通过）
# --------------------------------------------------------------------------- #
def check_values(values: Sequence[float], path: str) -> None:
    """流量不允许为负或非有限值。"""
    for index, value in enumerate(values, start=1):
        if not math.isfinite(value):
            raise ValueError(f"{path} 第 {index} 个数据点不是有限数值: {value!r}")
        if value < 0:
            raise ValueError(f"{path} 第 {index} 个数据点为负数 {value}，流量不能为负。")


def check_time_axis(times: Sequence[Optional[float]], path: str) -> None:
    """时间轴必须可解析、严格递增：重复或倒序都要报错。"""
    previous: Optional[float] = None
    for index, stamp in enumerate(times, start=1):
        if stamp is None:
            raise ValueError(f"{path} 第 {index} 个数据点的时间无法解析，无法建立时间轴。")
        if previous is not None:
            if stamp == previous:
                raise ValueError(
                    f"{path} 第 {index} 个数据点时间重复（{stamp}），"
                    f"重复时间会让聚合口径不唯一。")
            if stamp < previous:
                raise ValueError(
                    f"{path} 第 {index} 个数据点时间倒序（{stamp} < {previous}），"
                    f"请按时间升序导出。")
        previous = stamp


def check_gaps(times: Sequence[float], src_dt: float, gap_factor: float,
               path: str) -> None:
    """相邻样本间隔不得超过 src_dt × gap_factor，否则判定为长缺口。"""
    limit = src_dt * float(gap_factor)
    for index in range(1, len(times)):
        delta = times[index] - times[index - 1]
        if delta > limit + 1e-9:
            raise ValueError(
                f"{path} 第 {index + 1} 个数据点与上一点间隔 {delta:.1f}s，"
                f"超过 src_dt={src_dt:.1f}s × {gap_factor} 的上限（长缺口）。"
                f"若确属业务停摆，请显式放宽 gap_factor（如 float('inf')）。")


# --------------------------------------------------------------------------- #
# 重采样
# --------------------------------------------------------------------------- #
def infer_step(times: Sequence[Optional[float]]) -> Optional[float]:
    """由时间列中位间隔推断源采样粒度（秒）。"""
    if len(times) < 2 or any(t is None for t in times):
        return None
    stamps = [float(t) for t in times if t is not None]
    deltas = sorted(b - a for a, b in zip(stamps, stamps[1:]) if b - a > 0)
    return deltas[len(deltas) // 2] if deltas else None


def counts_to_rps(values: Sequence[float], src_dt: float) -> List[float]:
    """把“请求数”列换算成 rps：累计型先差分，区间型直接除以采样间隔。

    累计型首行是**基线**（读数是累计起点，不代表一个区间），因此不做首差分复制；
    差分后尾部沿用最后一个速率补齐，使速率序列与原行数一一对齐（末窗口不被截断）。
    """
    inc = [b - a for a, b in zip(values, values[1:])]
    mean_inc = (sum(inc) / len(inc)) if inc else 0.0
    looks_cumulative = bool(inc) and min(inc) >= 0 and values[-1] > 5 * (mean_inc + 1e-9)
    if looks_cumulative:
        counts = list(inc)
        if counts:
            counts.append(counts[-1])
    else:
        counts = list(values)
    dt = src_dt if src_dt and src_dt > 0 else 1.0
    return [count / dt for count in counts]


def regularize(times: Sequence[float], values: Sequence[float],
               src_dt: float) -> Tuple[List[float], List[float], int]:
    """把非均匀时间轴上的缺失点**线性插值**补齐（不做 forward-fill）。

    仅用于间隔不超过 gap_factor×src_dt 的缺口；超过阈值的缺口在 `check_gaps` 里
    已经报错，不会走到这里。返回 (均匀时间轴, 插值后的序列, 补齐点数)。
    """
    if len(times) < 2 or src_dt <= 0:
        return list(times), list(values), 0
    expected = int(round((times[-1] - times[0]) / src_dt)) + 1
    if expected <= len(times):
        return list(times), list(values), 0
    grid = [times[0] + index * src_dt for index in range(expected)]
    interp = np.interp(np.asarray(grid, dtype=float),
                       np.asarray(times, dtype=float),
                       np.asarray(values, dtype=float))
    return grid, [float(x) for x in interp], expected - len(times)


def _bin_mean(values: Sequence[float], times: Sequence[float],
              step_seconds: float) -> List[float]:
    """按真实时间分箱取均值：输出长度由时间跨度决定，不会因个别行缺失而缩短。

    空箱用相邻箱做**线性插值**补齐，而不是沿用上一个值。
    """
    origin = times[0]
    bins = [int((stamp - origin) // step_seconds) for stamp in times]
    size = max(bins) + 1
    sums = [0.0] * size
    counts = [0] * size
    for bucket, value in zip(bins, values):
        sums[bucket] += value
        counts[bucket] += 1
    out = [0.0] * size
    for index in range(size):
        if counts[index]:
            out[index] = sums[index] / counts[index]
    known = [index for index in range(size) if counts[index]]
    if len(known) < size and known:
        centers = [origin + (index + 0.5) * step_seconds for index in range(size)]
        known_centers = [centers[index] for index in known]
        known_values = [out[index] for index in known]
        for index in range(size):
            if not counts[index]:
                out[index] = float(np.interp(centers[index], known_centers, known_values))
    return out


def _upsample(values: Sequence[float], src_dt: float,
              step_seconds: float) -> List[float]:
    """源粒度比控制周期粗时插值展开（10s 数据 + 5s 周期 → 每个源点展开成 2 行）。"""
    if len(values) < 2:
        return list(values)
    factor = src_dt / step_seconds
    size = int(round((len(values) - 1) * factor)) + 1
    src_axis = np.arange(len(values), dtype=float) * src_dt
    dst_axis = np.arange(size, dtype=float) * step_seconds
    return [float(x) for x in np.interp(dst_axis, src_axis,
                                        np.asarray(values, dtype=float))]


def resample(values: Sequence[float], times: Sequence[float],
             src_dt: Optional[float],
             step_seconds: float) -> Tuple[List[float], str]:
    """把任意源粒度对齐到控制周期，返回 (values, 重采样方式说明)。"""
    if src_dt is None or src_dt <= 0:
        return list(values), "none"
    ratio = step_seconds / src_dt
    if abs(ratio - 1.0) < 1e-9:
        return list(values), "none"
    if ratio > 1.0:
        if times:
            return _bin_mean(values, times, step_seconds), f"downsample x{ratio:.4g}"
        return _bin_mean(values, list(range(len(values))), step_seconds), \
            f"downsample x{ratio:.4g}"
    return _upsample(values, src_dt, step_seconds), f"upsample x{1.0 / ratio:.4g}"


# --------------------------------------------------------------------------- #
# 对外入口
# --------------------------------------------------------------------------- #
def load_series(path: str, step_seconds: float = 5.0,
                src_step_seconds: Optional[float] = None,
                value_column: Optional[str] = None,
                time_column: Optional[str] = None,
                gap_factor: float = DEFAULT_GAP_FACTOR,
                source: str = "external_csv") -> Tuple[List[float], Dict[str, object]]:
    """读取外部流量 CSV，返回 (每控制周期 rps 序列, source_meta)。"""
    rows = [row for row in _read_rows(path)
            if any(str(cell or "").strip() for cell in row)]
    if not rows:
        raise ValueError(f"流量文件为空: {path}")

    head = _locate_header(rows)
    if head is None:
        width = max(len(row) for row in rows)
        header = [f"col{index}" for index in range(width)]
        body = rows
    else:
        header = [str(cell).strip() for cell in rows[head]]
        body = rows[head + 1:]

    meta: Dict[str, object] = {
        "source": source,
        "path": os.path.abspath(path),
        "rows": len(body),
        "value_column": None,
        "time_column": None,
        "unit": "rps",
        "src_step_seconds": None,
        "step_seconds": float(step_seconds),
        "resample": "none",
        "skipped_rows": 0,
        "interpolated_points": 0,
    }

    # 0) 显式列名优先
    forced = match_column(header, value_column) if value_column else None
    if value_column and forced is None:
        raise ValueError(f"指定的流量列 {value_column!r} 不存在: {path}\n表头={header}")

    # 1) 内部格式：一行一个控制周期，不做重采样
    if forced is None:
        internal = _pick_column(header, ("arrival_rps",))
        if internal is not None:
            values, _, skipped = _collect(body, header.index(internal), None)
            if not values:
                raise ValueError(f"流量文件没有可用的 arrival_rps 数据: {path}")
            check_values(values, path)
            meta.update({"value_column": internal, "unit": "rps",
                         "skipped_rows": skipped})
            return values, meta

    # 2) 时间列：显式 > 列名 > 文本时间列内容
    idx_time: Optional[int] = None
    if time_column:
        matched_time = match_column(header, time_column)
        if matched_time is None:
            raise ValueError(f"指定的时间列 {time_column!r} 不存在: {path}\n表头={header}")
        idx_time = header.index(matched_time)
    if idx_time is None:
        picked_time = _pick_column(header, _TIME_COLUMNS,
                                   exclude=("latency", "响应", "延迟", "耗时"))
        idx_time = header.index(picked_time) if picked_time is not None else None
    if idx_time is None:
        string_times = _string_time_columns(header, body)
        if len(string_times) == 1:
            idx_time = next(iter(string_times))

    # 3) 流量列：显式 > 列名 > 内容兜底
    rate_col = forced
    mode = "rate"
    if rate_col is None:
        rate_col = _pick_column(header, _RATE_COLUMNS)
    if rate_col is None:
        rate_col = _pick_column(header, _COUNT_COLUMNS)
        mode = "count"
    if rate_col is None:
        numeric = _numeric_columns(header, body)
        epoch_ids = [i for i, cells in numeric.items() if _is_epoch_column(cells)]
        if idx_time is None and len(epoch_ids) == 1:
            idx_time = epoch_ids[0]
        candidates = {i: cells for i, cells in numeric.items() if i != idx_time}
        if len(candidates) == 1:
            rate_col, mode = header[next(iter(candidates))], "rate"
        elif candidates:
            names = [header[i] for i in candidates]
            raise ValueError(
                f"无法确定流量列: {path}\n表头={header}\n候选数值列={names}\n"
                f"请把流量列改名为 RPS / 请求数 之一。")
        else:
            raise ValueError(
                f"无法识别流量列: {path}\n表头={header}\n"
                f"期望包含 arrival_rps / RPS / QPS / TPS / 请求数 之一。")

    values, times, skipped = _collect(body, header.index(rate_col), idx_time)
    meta.update({
        "value_column": rate_col,
        "time_column": header[idx_time] if idx_time is not None else None,
        "unit": "count" if mode == "count" else "rps",
        "skipped_rows": skipped,
    })
    if not values:
        raise ValueError(f"流量文件解析后没有任何有效数值: {path}")
    if body and len(values) / len(body) < 0.5:
        raise ValueError(
            f"只解析出 {len(values)}/{len(body)} 行数值，分隔符或列选择可能有误: {path}")

    # 4) 校验：负值 / 重复时间 / 倒序 / 长缺口
    check_values(values, path)
    if idx_time is not None:
        check_time_axis(times, path)
        src_dt = infer_step(times)
        if src_dt is None:
            raise ValueError(f"{path} 依据时间列无法推断采样间隔，请用 src_step_seconds 指定。")
        if not (_MIN_SRC_STEP <= src_dt <= _MAX_SRC_STEP):
            raise ValueError(
                f"{path} 推断出的采样间隔 {src_dt:.4g}s 不在 "
                f"[{_MIN_SRC_STEP}, {_MAX_SRC_STEP}] 内，请用 src_step_seconds 指定。")
        check_gaps([float(t) for t in times], src_dt, gap_factor, path)
        # 缺口在阈值内（如 1s 源缺 1 个点）：线性插值补齐，供后续分箱使用
        times, values, filled = regularize([float(t) for t in times], values, src_dt)
        meta["interpolated_points"] = filled
    else:
        src_dt = float(src_step_seconds) if src_step_seconds else None

    if src_dt is not None:
        meta["src_step_seconds"] = float(src_dt)

    # 5) 计数 → rps，再对齐到控制周期
    if mode == "count":
        values = counts_to_rps(values, src_dt if src_dt else step_seconds)
        check_values(values, path)

    aligned, how = resample(values, [float(t) for t in times] if times else [],
                            src_dt, step_seconds)
    meta["resample"] = how
    meta["out_steps"] = len(aligned)
    return aligned, meta
