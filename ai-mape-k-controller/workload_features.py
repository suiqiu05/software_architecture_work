"""
workload_features.py —— 确定性的流量特征提取（LLM 离线策略搜索的输入）。

两种模式（互斥，语义必须区分清楚）：

- ``full``   ：用整段轨迹算特征。**只允许离线分析**，因为它看到了未来；
- ``causal`` ：只用前导窗口（默认前 20% 或显式 `prefix_steps`）算特征。只有在
  causal 模式下，才允许声称"该决策在 t=0 即可获得"。

所有统计量都是纯 numpy 确定性计算，不含随机数、不依赖时间，同样输入必得同样输出。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

FEATURE_VERSION = 1
MODE_FULL = "full"
MODE_CAUSAL = "causal"
DEFAULT_CAUSAL_RATIO = 0.2


def _quantile(series: np.ndarray, q: float) -> float:
    return float(np.percentile(series, q)) if series.size else 0.0


def _autocorrelation(series: np.ndarray) -> Dict[str, float]:
    """返回主周期滞后与周期性强度（归一化自相关最大值）。"""
    n = int(series.size)
    if n < 8:
        return {"dominant_period": 0.0, "periodicity_strength": 0.0}
    centered = series - float(series.mean())
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        return {"dominant_period": 0.0, "periodicity_strength": 0.0}
    max_lag = min(n // 2, 200)
    best_lag, best_value = 0, 0.0
    for lag in range(2, max_lag + 1):
        value = float(np.dot(centered[:-lag], centered[lag:]) / denom)
        if value > best_value:
            best_lag, best_value = lag, value
    if best_value <= 0.0:
        return {"dominant_period": 0.0, "periodicity_strength": 0.0}
    return {"dominant_period": float(best_lag),
            "periodicity_strength": float(min(1.0, best_value))}


def _change_points(series: np.ndarray, window: int = 10) -> int:
    """滑动前后窗均值相对变化超过 25% 记为一次变化点（确定性，无随机）。"""
    n = int(series.size)
    if n < 2 * window:
        return 0
    count = 0
    last = -window
    for t in range(window, n - window + 1):
        left = float(series[t - window:t].mean())
        right = float(series[t:t + window].mean())
        if abs(right - left) / max(abs(left), 1e-9) > 0.25 and t - last >= window:
            count += 1
            last = t
    return count


def resolve_prefix(total_steps: int, prefix_steps: Optional[int],
                   ratio: float = DEFAULT_CAUSAL_RATIO) -> int:
    """causal 前缀长度：显式值优先，否则取轨迹的前 ratio 比例（至少 1 步）。"""
    total = max(1, int(total_steps))
    if prefix_steps is None:
        return max(1, min(total, int(math.ceil(total * ratio))))
    return max(1, min(total, int(prefix_steps)))


def extract_features(values: Sequence[float], mode: str = MODE_FULL,
                     prefix_steps: Optional[int] = None) -> Dict[str, object]:
    """提取流量特征。causal 模式只读取 `values[:prefix]`，绝不触碰未来数据。"""
    array = np.asarray(list(values), dtype=float)
    total = int(array.size)
    if total == 0:
        raise ValueError("流量为空，无法提取特征")

    normalized_mode = MODE_CAUSAL if str(mode).lower().startswith("causal") else MODE_FULL
    if normalized_mode == MODE_CAUSAL:
        window_steps = resolve_prefix(total, prefix_steps)
        window = array[:window_steps]
    else:
        window_steps = total
        window = array

    mean = float(window.mean())
    std = float(window.std())
    peak = float(window.max())
    trough = float(window.min())
    scale = max(abs(mean), 1e-9)

    diffs = np.diff(window) if window.size >= 2 else np.zeros(1, dtype=float)
    volatility = float(np.mean(np.abs(diffs)) / scale)
    if window.size >= 2:
        slope = float(np.polyfit(np.arange(window.size), window, 1)[0])
        trend = float(slope * window.size / scale)
    else:
        trend = 0.0

    burst_ratio = float(np.mean(window > mean + 2.0 * std)) if std > 1e-9 else 0.0
    period = _autocorrelation(window)

    features: Dict[str, object] = {
        "feature_version": FEATURE_VERSION,
        "mode": normalized_mode,
        "window_steps": int(window_steps),
        "total_steps": total,
        "mean": mean,
        "p50": _quantile(window, 50),
        "p95": _quantile(window, 95),
        "p99": _quantile(window, 99),
        "max": peak,
        "min": trough,
        "std": std,
        "cv": float(std / scale),
        "peak_ratio": float(peak / scale),
        "trend": trend,
        "volatility": volatility,
        "change_points": int(_change_points(window)),
        "dominant_period": period["dominant_period"],
        "periodicity_strength": period["periodicity_strength"],
        "burst_ratio": burst_ratio,
    }
    return features
