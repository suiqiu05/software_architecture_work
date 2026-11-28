"""
strategy_card.py —— 结构化策略卡（LLM 离线搜索的输出契约）。

设计约束：
- `strategy_id` 是**固定枚举**，模型不得自造策略名；
- `margin` / `target_util` / `horizon` 一律复用 `AdaptivePlanner.param_spec()` 的
  安全边界做校验与钳制，越界值被夹回而不是被静默接受或直接丢弃；
- 解析失败返回结构化错误，不抛异常——调用方据此回退到默认 AI-MAPE。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

STRATEGY_IDS: Tuple[str, ...] = (
    "steady_conservative",
    "periodic_follow",
    "burst_guard",
    "conservative_fallback",
)
MIN_CANDIDATES = 2
MAX_CANDIDATES = 4

# 可选先验：只允许 4 个基预测器；季节周期限制在安全整数区间
ENSEMBLE_MODELS: Tuple[str, ...] = ("last", "ewma", "holt", "fourier_rls")
SEASON_MIN, SEASON_MAX = 8, 720

# 兜底卡：与 AdaptivePlanner 的出厂默认参数一致
DEFAULT_MARGIN = 1.05
DEFAULT_TARGET_UTIL = 0.92
DEFAULT_HORIZON = 3


def param_spec() -> Dict[str, Dict[str, float]]:
    """参数安全边界：唯一来源是 AdaptivePlanner.param_spec()。"""
    try:
        from plan import AdaptivePlanner
        return AdaptivePlanner.param_spec()
    except Exception:                       # noqa: BLE001 - 供离线测试独立使用
        return {
            "margin": {"min": 0.95, "max": 1.35},
            "target_util": {"min": 0.82, "max": 0.97},
            "horizon": {"min": 1.0, "max": 5.0},
        }


def _clamp(value: Any, low: float, high: float, default: float) -> Tuple[float, bool]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default, False
    if number != number:                    # NaN
        return default, False
    clamped = max(low, min(high, number))
    return clamped, abs(clamped - number) > 1e-12


@dataclass(frozen=True)
class StrategyCard:
    strategy_id: str
    margin: float = DEFAULT_MARGIN
    target_util: float = DEFAULT_TARGET_UTIL
    horizon: int = DEFAULT_HORIZON
    rationale: str = ""
    risk_flags: Tuple[str, ...] = field(default_factory=tuple)
    # 可选：影响在线集成预测器的**初始先验**（不锁定后续 Hedge 学习）
    ensemble_prior: Optional[Dict[str, float]] = None
    season_period: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "strategy_id": self.strategy_id,
            "margin": round(float(self.margin), 4),
            "target_util": round(float(self.target_util), 4),
            "horizon": int(self.horizon),
            "rationale": self.rationale,
            "risk_flags": list(self.risk_flags),
        }
        if self.ensemble_prior:
            payload["ensemble_prior"] = dict(self.ensemble_prior)
        if self.season_period:
            payload["season_period"] = int(self.season_period)
        return payload

    def to_hints(self) -> Dict[str, Any]:
        """转成控制器 `apply_hints()` 接受的形式。"""
        hints: Dict[str, Any] = {"margin": float(self.margin),
                                 "target_util": float(self.target_util),
                                 "horizon": int(self.horizon)}
        if self.ensemble_prior:
            hints["ensemble_prior"] = dict(self.ensemble_prior)
        if self.season_period:
            hints["season_period"] = int(self.season_period)
        return hints


def default_card() -> StrategyCard:
    return StrategyCard(strategy_id="conservative_fallback",
                        margin=DEFAULT_MARGIN,
                        target_util=DEFAULT_TARGET_UTIL,
                        horizon=DEFAULT_HORIZON,
                        rationale="默认兜底策略（未启用 LLM 或 LLM 输出不可用）")


def normalize_prior(raw: Any) -> Tuple[Optional[Dict[str, float]], List[str]]:
    """校验并归一化集成先验权重；非法输入被忽略并给出提示。"""
    notes: List[str] = []
    if raw is None:
        return None, notes
    if not isinstance(raw, dict):
        return None, ["ensemble_prior 不是对象，已忽略"]

    cleaned: Dict[str, float] = {}
    for key, value in raw.items():
        name = str(key).strip().lower()
        if name not in ENSEMBLE_MODELS:
            notes.append(f"ensemble_prior 忽略未知模型 {key!r}")
            continue
        try:
            weight = float(value)
        except (TypeError, ValueError):
            notes.append(f"ensemble_prior 忽略非数值权重 {key!r}")
            continue
        if not math.isfinite(weight) or weight < 0:
            notes.append(f"ensemble_prior 忽略非法权重 {key!r}")
            continue
        cleaned[name] = weight

    total = sum(cleaned.values())
    if total <= 0:
        notes.append("ensemble_prior 权重总和为 0，已忽略")
        return None, notes
    normalized = {name: round(weight / total, 6) for name, weight in cleaned.items()}
    return normalized, notes


def normalize_season(raw: Any) -> Tuple[Optional[int], List[str]]:
    """季节周期钳制到 [SEASON_MIN, SEASON_MAX]；非整数/非法值忽略。"""
    if raw is None:
        return None, []
    try:
        period = int(round(float(raw)))
    except (TypeError, ValueError):
        return None, ["season_period 不是数值，已忽略"]
    if period < SEASON_MIN or period > SEASON_MAX:
        clamped = max(SEASON_MIN, min(SEASON_MAX, period))
        return clamped, [f"season_period {period} 超出 [{SEASON_MIN}, {SEASON_MAX}]，"
                         f"已钳制到 {clamped}"]
    return period, []


def parse_card(raw: Any) -> Tuple[Optional[StrategyCard], List[str]]:
    """把单个候选解析成 StrategyCard；返回 (card, notices)。

    card 为 None 表示**致命错误**（notices[0] 是原因）；card 非 None 时 notices
    只包含"越界已钳制"这类非致命提示。
    """
    if not isinstance(raw, dict):
        return None, ["候选不是 JSON 对象"]

    strategy_id = str(raw.get("strategy_id", "")).strip()
    if strategy_id not in STRATEGY_IDS:
        return None, [f"strategy_id 不在固定枚举内: {strategy_id!r}"]

    notices: List[str] = []
    spec = param_spec()
    margin, margin_clamped = _clamp(raw.get("margin"), spec["margin"]["min"],
                                    spec["margin"]["max"], DEFAULT_MARGIN)
    target_util, util_clamped = _clamp(raw.get("target_util"),
                                       spec["target_util"]["min"],
                                       spec["target_util"]["max"],
                                       DEFAULT_TARGET_UTIL)
    horizon_f, horizon_clamped = _clamp(raw.get("horizon"), spec["horizon"]["min"],
                                        spec["horizon"]["max"], DEFAULT_HORIZON)
    horizon = int(round(horizon_f))

    for name, clamped in (("margin", margin_clamped),
                          ("target_util", util_clamped),
                          ("horizon", horizon_clamped)):
        if clamped:
            notices.append(f"{name} 越界，已钳制到安全区间")

    rationale = str(raw.get("rationale", ""))[:200]
    flags_raw = raw.get("risk_flags") or []
    if isinstance(flags_raw, str):
        flags_raw = [flags_raw]
    risk_flags: Tuple[str, ...] = tuple(
        str(item)[:40] for item in list(flags_raw)[:6]) if isinstance(flags_raw, list) else ()

    prior, prior_notes = normalize_prior(raw.get("ensemble_prior"))
    season, season_notes = normalize_season(raw.get("season_period"))
    notices.extend(prior_notes + season_notes)

    card = StrategyCard(strategy_id=strategy_id,
                        margin=margin,
                        target_util=target_util,
                        horizon=horizon,
                        rationale=rationale,
                        risk_flags=risk_flags,
                        ensemble_prior=prior,
                        season_period=season)
    return card, notices


def parse_candidates(payload: Any, expected: int = 3) -> Tuple[bool, List[StrategyCard], List[str]]:
    """解析 LLM 返回的候选集合，返回 (ok, cards, notices)。

    合法条件：候选数在 [MIN_CANDIDATES, MAX_CANDIDATES] 内，且每个候选都能解析。
    只要有一个候选非法，整体判定为失败（避免"部分生效"导致不可复现）。
    越界被钳制属于 notice，不影响可用性。
    """
    notices: List[str] = []
    expected = int(max(MIN_CANDIDATES, min(MAX_CANDIDATES, int(expected))))

    items: Any = payload
    if isinstance(payload, dict):
        items = payload.get("strategies", payload.get("candidates"))
    if not isinstance(items, list):
        return False, [], ["返回值里没有 strategies 数组"]

    if not (MIN_CANDIDATES <= len(items) <= MAX_CANDIDATES):
        notices.append(f"候选数 {len(items)} 不在 [{MIN_CANDIDATES}, {MAX_CANDIDATES}] 内")
        return False, [], notices

    cards: List[StrategyCard] = []
    for index, item in enumerate(items):
        card, card_notices = parse_card(item)
        if card is None:
            notices.extend(f"候选#{index}: {msg}" for msg in card_notices)
            return False, [], notices
        notices.extend(f"候选#{index}: {msg}" for msg in card_notices)
        cards.append(card)

    _ = expected                          # 数量期望只用于提示，不作硬性等值校验
    return True, cards, notices


def dedupe_candidates(cards: Sequence[Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """按 margin(4 位) / target_util(4 位) / horizon 去重，返回 (unique, 重复的 strategy_id)。"""
    seen = set()
    unique: List[Dict[str, Any]] = []
    duplicates: List[str] = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        try:
            key = (round(float(card.get("margin")), 4),
                   round(float(card.get("target_util")), 4),
                   int(float(card.get("horizon"))))
        except (TypeError, ValueError):
            continue
        if key in seen:
            duplicates.append(str(card.get("strategy_id", "?")))
            continue
        seen.add(key)
        unique.append(card)
    return unique, duplicates


def select_best(trials: Sequence[Dict[str, Any]],
                slo_budget_pct: float = 5.0) -> Tuple[Optional[StrategyCard], Dict[str, Any]]:
    """按「SLO 预算硬约束优先，其次综合分、再成本」挑出最优候选。

    trials 每项形如 {"strategy": {...}, "metrics": {...}}。
    """
    if not trials:
        return None, {"basis": "none", "reason": "没有可用的试验结果"}

    def metrics(trial: Dict[str, Any]) -> Dict[str, float]:
        return trial.get("metrics", {}) or {}

    compliant = [t for t in trials
                 if metrics(t).get("slo_violation_rate_pct", float("inf")) <= slo_budget_pct]
    if not compliant:
        # SLO 预算是**硬约束**：没有候选达标时不得退而求其次选一个违反候选。
        return None, {
            "basis": "no_compliant_candidate",
            "slo_budget_pct": float(slo_budget_pct),
            "compliant_count": 0,
            "total_count": len(trials),
            "reason": "没有任何候选满足 SLO 预算，不选择违反候选，回退默认 AI-MAPE",
        }

    def key(trial: Dict[str, Any]):
        m = metrics(trial)
        return (m.get("composite_score", float("-inf")),
                -m.get("cost_per_1k_requests", float("inf")))

    best = max(compliant, key=key)
    card, _ = parse_card(best.get("strategy"))
    if card is None:
        return None, {"basis": "unparsable_candidate",
                      "reason": "最优试验的策略卡无法解析"}

    reason = {
        "basis": "slo_compliant",
        "slo_budget_pct": float(slo_budget_pct),
        "compliant_count": len(compliant),
        "total_count": len(trials),
        "chosen_metrics": metrics(best),
        "reason": "在满足 SLO 预算的候选内按综合分、再按成本取优",
    }
    return card, reason
