"""
main_exp.py —— 实验总调度。

实验设计（控制变量法）：
1. **固定流量**：先用 `traffic_generator` 预生成一段多形态负载时序并落盘，
   四组控制器回放**完全相同**的流量与随机噪声，排除输入差异；
2. **并行执行**：四组控制器各自拥有独立的 Plant / Monitor / Knowledge 实例，
   通过进程池并行仿真，互不干扰；
3. **统一评估**：`Evaluator` 同时采集四组的服务质量、资源成本与预测误差；
4. **自动出图**：`visual_compare` 产出叠加对比图与预测误差专项图。

用法示例：
    python main_exp.py                                  # 默认：复合形态 720 步（60 分钟）
    python main_exp.py --profile burst --steps 600      # 单一形态
    python main_exp.py --seed 7 --outdir results/run7   # 换随机种子
    python main_exp.py --sequential                     # 关闭并行（便于调试）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence

# --------------------------------------------------------------------------- #
# 启动预检（可移植性基石）：
#   - 注入 sys.path，保证任意工作目录 / 进程池子进程都能 import 本地模块；
#   - 检查 numpy / matplotlib，缺失时给出修复指引而非裸 traceback。
# 必须在 import 任何本地模块之前执行。
# --------------------------------------------------------------------------- #
from bootstrap import HERE, ensure_ready  # noqa: E402

ensure_ready(entry="main_exp.py")

DEFAULT_OUTDIR = os.path.join(HERE, "results")

import json
import statistics
import numpy as np  # noqa: E402

from analyze import forecast_report
from controller_pool import (DEFAULT_CONTROLLER_KEYS, build_controller_pool,
                             describe_pool)
from evaluator import Evaluator
from execute import SimulatedExecutor
from knowledge import ControlStep, SystemConfig
from llm_advisor import (ENV_KEY, PROVIDER_PRESETS, LLMAdvisor, mask_key)
from monitor import ApplicationPlant, Monitor
from strategy_card import (StrategyCard, default_card, dedupe_candidates,
                           parse_card)
from traffic_generator import TRAFFIC_KINDS, make_scenario
from visual_compare import plot_all
from workload_features import extract_features


# --------------------------------------------------------------------------- #
# 单组实验（供进程池调用，必须可 pickle 的模块级函数）
# --------------------------------------------------------------------------- #
def run_single_controller(key: str, traffic: Sequence[float], cfg_dict: Dict,
                          seed: int = 42, static_replicas: Optional[int] = None,
                          hints: Optional[Dict[str, Any]] = None
                          ) -> Dict[str, object]:
    """在给定流量上完整回放一个控制器，返回轨迹与统计样本。

    hints: LLM 顾问（或人工）给出的初始参数建议，仅对具备学习能力的控制器生效。
    """
    cfg = SystemConfig(**cfg_dict)
    controller = build_controller_pool(cfg, static_replicas=static_replicas)[key]
    applied = {}
    if hints and hasattr(controller, "apply_hints"):
        applied = controller.apply_hints(hints)

    plant = ApplicationPlant(cfg, seed=seed)
    monitor = Monitor(plant, knowledge=controller.knowledge, config=cfg, seed=seed + 1)
    executor = SimulatedExecutor(plant, cfg)

    steps: List[Dict[str, object]] = []
    values = np.asarray(traffic, dtype=float)

    for t in range(values.shape[0]):
        arrival = float(values[t])

        # --- M: 采样 ---
        obs = monitor.sample(t, arrival)
        # --- A: 学习 + 预测误差对齐 ---
        controller.observe(obs)
        # --- A + P: 分析并规划 ---
        decision = controller.decide(obs)
        # --- E: 执行 ---
        res = executor.apply(decision, t, obs.replicas)

        steps.append(ControlStep(
            t=t,
            arrival_rps=arrival,
            observed_rps=obs.observed_rps,
            forecast_rps=decision.forecast_rps,
            replicas=obs.replicas,
            ready_replicas=obs.ready_replicas,
            cpu_util=obs.cpu_util,
            p95_latency_ms=obs.p95_latency_ms,
            error_rate=obs.error_rate,
            decision_reason=res.reason,
            pod_cost=res.pod_cost,
            scale_cost=res.scale_cost,
        ).to_dict())

    meta = controller.describe()
    if applied:
        meta["llm_hints_applied"] = applied

    return {
        "key": key,
        "label": controller.label,
        "meta": meta,
        "steps": steps,
        "forecast_pairs": controller.forecast_pairs,
        "forecast_errors": controller.forecast_errors,
        "forecast_pairs_h1": controller.forecast_pairs_h1,
        "forecast_errors_h1": controller.forecast_errors_h1,
        "scale_events": plant.scale_events,
    }


# --------------------------------------------------------------------------- #
# LLM 策略搜索（离线，绝不进入 5s 控制环）
# --------------------------------------------------------------------------- #
def _build_advisor(args: argparse.Namespace) -> LLMAdvisor:
    """按 CLI 参数构造顾问客户端（Key 只从环境变量/Web 注入，CLI 不收明文）。"""
    advisor = LLMAdvisor.from_env()
    if args.llm_provider and args.llm_provider in PROVIDER_PRESETS:
        preset = PROVIDER_PRESETS[args.llm_provider]
        advisor.cfg.base_url = args.llm_base_url or preset["base_url"]
        advisor.cfg.model = args.llm_model or preset["model"]
    else:
        if args.llm_base_url:
            advisor.cfg.base_url = args.llm_base_url
        if args.llm_model:
            advisor.cfg.model = args.llm_model
    return advisor


def _strategy_hints(card: Dict[str, Any]) -> Dict[str, Any]:
    """策略卡 → apply_hints 接受的形式（三个数值参数 + 可选集成先验/季节周期）。"""
    hints: Dict[str, Any] = {"margin": float(card["margin"]),
                             "target_util": float(card["target_util"]),
                             "horizon": int(card["horizon"])}
    prior = card.get("ensemble_prior")
    if isinstance(prior, dict) and prior:
        hints["ensemble_prior"] = {str(k): float(v) for k, v in prior.items()}
    period = card.get("season_period")
    if period:
        hints["season_period"] = int(period)
    return hints


def _eval_seeds(base_seed: int, count: int) -> List[int]:
    """K 个噪声种子：base、base+1000、base+2000…（流量不变，只换 plant/monitor 噪声）。"""
    k = max(1, min(5, int(count)))
    return [int(base_seed) + 1000 * index for index in range(k)]


def _median_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """逐指标取中位数（只对数值型、且在全部 replicate 中都存在的键）。"""
    if not rows:
        return {}
    medians: Dict[str, float] = {}
    for key in rows[0]:
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float)):
                values.append(float(value))
        if len(values) == len(rows) and values:
            medians[key] = float(statistics.median(values))
    return medians


def _replicate_at(trial: Dict[str, Any], seed: int) -> Optional[Dict[str, float]]:
    """取出某个 trial 中指定种子的复本指标（最终实验只跑 base seed，必须单独校验）。"""
    for replicate in trial.get("replicates", []):
        if int(replicate.get("seed", -1)) == int(seed):
            return dict(replicate.get("metrics", {}))
    return None


def _run_strategy_trials(cards: Sequence[Dict[str, Any]], values: Sequence[float],
                         cfg: SystemConfig, cfg_dict: Dict,
                         args: argparse.Namespace,
                         static_replicas: Optional[int]) -> List[Dict[str, object]]:
    """默认基线 + LLM 候选，各自用 K 个噪声种子评估。

    - 默认基线（origin=default）**每次都进候选池**，作为"不劣于默认"的参照；
    - 同一 Evaluator 统一归一化，保证候选之间成本/分数口径一致；
    - 返回逐候选的 replicates、中位数与 SLO 合规次数。
    """
    seeds = _eval_seeds(getattr(args, "seed", 42), getattr(args, "llm_eval_seeds", 3))
    jobs: List[Dict[str, Any]] = [{
        "job_id": "default",
        "origin": "default",
        "strategy": default_card().to_dict(),
        "hints": None,
    }]
    for index, card in enumerate(cards):
        jobs.append({"job_id": f"llm{index}",
                     "origin": "llm",
                     "strategy": card,
                     "hints": _strategy_hints(card)})

    trial_eval = Evaluator(cfg, slo_budget_pct=args.slo_budget,
                           w_quality=args.w_quality, w_cost=args.w_cost)
    runs: List[tuple] = []
    for job in jobs:
        for seed in seeds:
            key = f"{job['job_id']}_s{seed}"
            result = run_single_controller("ai_mape", values, cfg_dict, seed,
                                           static_replicas, job["hints"])
            trial_eval.begin_run(key, key, meta={"origin": job["origin"],
                                                 "strategy_id": job["strategy"]["strategy_id"]})
            for step in result["steps"]:  # type: ignore[union-attr]
                trial_eval.record(key, ControlStep(**step))  # type: ignore[arg-type]
            trial_eval.attach_forecast(key, result["forecast_pairs"],  # type: ignore[arg-type]
                                       result["forecast_pairs_h1"])   # type: ignore[arg-type]
            runs.append((key, job, seed))

    summary = trial_eval.summary()
    grouped: Dict[str, Dict[str, Any]] = {}
    for key, job, seed in runs:
        bucket = grouped.setdefault(job["job_id"], {"job": job, "replicates": []})
        bucket["replicates"].append({"seed": int(seed),
                                     "metrics": dict(summary.get(key, {}))})

    required = int(math.ceil(len(seeds) * 2.0 / 3.0))
    trials: List[Dict[str, object]] = []
    for bucket in grouped.values():
        replicates = sorted(bucket["replicates"], key=lambda item: item["seed"])
        metrics_rows = [dict(item["metrics"]) for item in replicates]
        median = _median_metrics(metrics_rows)
        compliant = sum(1 for row in metrics_rows
                        if row.get("slo_violation_rate_pct", float("inf")) <= args.slo_budget)
        trials.append({
            "origin": bucket["job"]["origin"],
            "strategy": bucket["job"]["strategy"],
            "seeds": [item["seed"] for item in replicates],
            "replicates": replicates,
            "median": median,
            "compliance": {
                "count": int(compliant),
                "runs": len(replicates),
                "required": int(required),
                "rate": round(compliant / max(1, len(replicates)), 4),
            },
        })
    return trials


def _select_with_gates(trials: Sequence[Dict[str, Any]],
                       args: argparse.Namespace
                       ) -> tuple:
    """不劣于默认的接受门槛。

    返回 (selected_trial | None, acceptance, baseline_trial | None)。只有某个 LLM
    候选同时满足「SLO 合规次数 ≥ 2/3」「中位综合分 ≥ 基线 + min_uplift」「中位成本
    增幅 ≤ 上限」时才会被返回；否则一律回退默认（不选"最不差的 LLM"）。
    """
    baseline = next((trial for trial in trials if trial["origin"] == "default"), None)
    acceptance: Dict[str, Any] = {
        "accepted": False,
        "min_uplift": float(args.llm_min_uplift),
        "max_cost_increase_pct": float(args.llm_max_cost_increase_pct),
        "candidates": [],
    }
    if baseline is None:
        acceptance["reason"] = "缺少默认基线候选"
        return None, acceptance, None

    base_median = baseline["median"]
    base_score = float(base_median.get("composite_score", float("-inf")))
    base_cost = float(base_median.get("cost_per_1k_requests", float("inf")))
    base_seed = int(getattr(args, "seed", 42))

    # 最终四控制器实验只跑 base seed，所以必须单独校验 base seed 复本：
    # 中位数达标但 base seed 变差，等于"评估通过、上线劣化"。
    default_base = _replicate_at(baseline, base_seed)
    default_scores_by_seed = {int(rep["seed"]): float(
        rep.get("metrics", {}).get("composite_score", float("nan")))
        for rep in baseline.get("replicates", [])}

    best = None
    best_key = (float("-inf"), float("-inf"))
    for trial in trials:
        if trial["origin"] != "llm":
            continue
        median = trial["median"]
        compliance = trial["compliance"]
        reasons: List[str] = []

        if compliance["count"] < compliance["required"]:
            reasons.append(f"SLO 达标 {compliance['count']}/{compliance['runs']}，"
                           f"低于要求 {compliance['required']}")

        base_rep = _replicate_at(trial, base_seed)
        if base_rep is None or default_base is None:
            reasons.append(f"缺少 base seed={base_seed} 的复本，无法判定最终运行")
            base_uplift = float("-inf")
            base_cost_pct = float("inf")
        else:
            base_uplift = float(base_rep.get("composite_score", float("-inf"))) - \
                float(default_base.get("composite_score", float("-inf")))
            base_cost = float(base_rep.get("cost_per_1k_requests", float("inf")))
            base_ref_cost = float(default_base.get("cost_per_1k_requests", float("inf")))
            base_cost_pct = ((base_cost / base_ref_cost - 1.0) * 100.0
                             if base_ref_cost > 0 else float("inf"))
            if base_uplift + 1e-9 < float(args.llm_min_uplift):
                reasons.append(f"base seed 综合分提升 {base_uplift:.2f} < 门槛 "
                               f"{args.llm_min_uplift:.2f}")
            if base_cost_pct > float(args.llm_max_cost_increase_pct) + 1e-9:
                reasons.append(f"base seed 成本增幅 {base_cost_pct:.2f}% > 上限 "
                               f"{args.llm_max_cost_increase_pct:.2f}%")

        median_uplift = float(median.get("composite_score", float("-inf"))) - base_score
        if median_uplift + 1e-9 < float(args.llm_min_uplift):
            reasons.append(f"中位综合分提升 {median_uplift:.2f} < 门槛 "
                           f"{args.llm_min_uplift:.2f}")

        cost = float(median.get("cost_per_1k_requests", float("inf")))
        median_cost_pct = (cost / base_cost - 1.0) * 100.0 if base_cost > 0 else float("inf")
        if median_cost_pct > float(args.llm_max_cost_increase_pct) + 1e-9:
            reasons.append(f"中位成本增幅 {median_cost_pct:.2f}% > 上限 "
                           f"{args.llm_max_cost_increase_pct:.2f}%")

        per_seed_uplift = {}
        for rep in trial.get("replicates", []):
            seed = int(rep["seed"])
            score = float(rep.get("metrics", {}).get("composite_score", float("nan")))
            ref = default_scores_by_seed.get(seed, float("nan"))
            per_seed_uplift[str(seed)] = round(score - ref, 4)

        record = {
            "strategy_id": trial["strategy"]["strategy_id"],
            "strategy": trial["strategy"],
            "base_uplift_vs_default": round(base_uplift, 4),
            "median_uplift_vs_default": round(median_uplift, 4),
            "base_cost_increase_pct": round(base_cost_pct, 4),
            "median_cost_increase_pct": round(median_cost_pct, 4),
            "per_seed_uplift": per_seed_uplift,
            "compliance": compliance,
            "accepted": not reasons,
            "reason": "; ".join(reasons) if reasons else "通过全部门槛",
        }
        acceptance["candidates"].append(record)
        if not reasons and (base_uplift, median_uplift) > best_key:
            best, best_key = trial, (base_uplift, median_uplift)

    if best is None:
        acceptance["reason"] = "没有 LLM 候选通过接受门槛，回退默认 AI-MAPE"
        return None, acceptance, baseline

    acceptance["accepted"] = True
    acceptance["reason"] = "LLM 候选通过 SLO 合规、提升与成本三重门槛"
    acceptance["selected_strategy_id"] = best["strategy"]["strategy_id"]
    return best, acceptance, baseline


def _param_key(card: Dict[str, Any]) -> tuple:
    """候选参数指纹（与去重口径一致），用于跨轮防止重复候选。"""
    return (round(float(card.get("margin", 0.0)), 4),
            round(float(card.get("target_util", 0.0)), 4),
            int(float(card.get("horizon", 0))))


def _compact_features(features: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("mode", "window_steps", "mean", "p95", "cv", "peak_ratio", "trend",
            "volatility", "change_points", "dominant_period",
            "periodicity_strength", "burst_ratio")
    out: Dict[str, Any] = {}
    for key in keys:
        if key not in features:
            continue
        value = features[key]
        out[key] = round(float(value), 4) if isinstance(value, (int, float)) else value
    return out


def _build_feedback(features: Dict[str, Any], baseline_trial: Optional[Dict[str, Any]],
                    acceptance: Dict[str, Any], args: argparse.Namespace,
                    base_seed: int) -> Dict[str, Any]:
    """构造交给 LLM 的紧凑评估反馈（不含 Key / 文件内容 / 原始轨迹）。"""
    baseline: Dict[str, Any] = {}
    if baseline_trial is not None:
        median = baseline_trial.get("median", {})
        base_rep = _replicate_at(baseline_trial, base_seed) or {}
        baseline = {
            "base_seed": int(base_seed),
            "base": {"composite_score": round(float(base_rep.get("composite_score", 0.0)), 4),
                     "cost_per_1k_requests": round(float(base_rep.get("cost_per_1k_requests", 0.0)), 4)},
            "median": {"composite_score": round(float(median.get("composite_score", 0.0)), 4),
                       "cost_per_1k_requests": round(float(median.get("cost_per_1k_requests", 0.0)), 4)},
        }

    rejected = []
    for candidate in acceptance.get("candidates", []):
        if candidate.get("accepted"):
            continue
        strategy = candidate.get("strategy", {})
        rejected.append({
            "strategy_id": candidate.get("strategy_id"),
            "margin": strategy.get("margin"),
            "target_util": strategy.get("target_util"),
            "horizon": strategy.get("horizon"),
            "ensemble_prior": strategy.get("ensemble_prior"),
            "season_period": strategy.get("season_period"),
            "base_uplift_vs_default": candidate.get("base_uplift_vs_default"),
            "median_uplift_vs_default": candidate.get("median_uplift_vs_default"),
            "base_cost_increase_pct": candidate.get("base_cost_increase_pct"),
            "median_cost_increase_pct": candidate.get("median_cost_increase_pct"),
            "compliance": candidate.get("compliance"),
            "reason": candidate.get("reason"),
        })

    return {
        "features": _compact_features(features),
        "baseline": baseline,
        "thresholds": {
            "min_uplift": float(args.llm_min_uplift),
            "max_cost_increase_pct": float(args.llm_max_cost_increase_pct),
            "slo_budget_pct": float(args.slo_budget),
        },
        "rejected": rejected,
        "instructions": "上一轮候选全部未通过接受门槛；请避免重复这些参数组合，"
                        "针对拒绝原因调整 margin / target_util / horizon（可按需给出先验）。",
    }


def _write_json(path: str, payload: object) -> str:
    """落盘 JSON（numpy 标量转 python 原生类型），不写入任何凭据。"""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=float)
    return path


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AI-MAPE-K 自适应控制器对比实验（Static / HPA / NoAI-MAPE / AI-MAPE）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", default="composite",
                   help=f"流量形态：composite 或 {list(TRAFFIC_KINDS)}")
    p.add_argument("--traffic-csv", default=None,
                   help="从 CSV 载入已生成流量（优先于 --profile）；"
                        "支持内部格式 step,arrival_rps 与阿里云 PTS 导出格式")
    p.add_argument("--src-step-seconds", type=float, default=None,
                   help="外部流量 CSV 的原始采样间隔（秒）；默认由时间列自动推断，"
                        "如 PTS 的 1s 导出可传 1")
    p.add_argument("--traffic-column", default=None,
                   help="外部流量 CSV 的流量列名（自动识别有歧义时显式指定，如 RPS）")
    p.add_argument("--traffic-source", choices=("builtin", "alibaba_pts", "auto"),
                   default="auto",
                   help="流量来源：builtin 用内置形态，alibaba_pts 读 PTS 导出，"
                        "auto 按是否提供流量文件决定（默认）")
    p.add_argument("--traffic-file", default=None,
                   help="外部真实流量文件路径（与 --traffic-csv 等价，二选一）")
    p.add_argument("--steps", type=int, default=720, help="仿真周期数")
    p.add_argument("--step-seconds", type=float, default=5.0, help="单控制周期时长（秒）")
    p.add_argument("--seed", type=int, default=42, help="随机种子（流量与噪声）")
    p.add_argument("--outdir", default=DEFAULT_OUTDIR, help="结果输出目录")
    p.add_argument("--workers", type=int, default=4, help="并行进程数")
    p.add_argument("--sequential", action="store_true", help="串行执行（便于调试）")
    p.add_argument("--static-replicas", type=int, default=None,
                   help="Static 组副本数；默认按流量峰值×1.15/单副本容量估算")
    p.add_argument("--slo", type=float, default=300.0, help="p95 时延 SLO（毫秒）")
    p.add_argument("--pod-capacity", type=float, default=60.0, help="单副本可持续吞吐（req/s）")
    # ---- 综合评分口径（0-100，越高越好）----
    p.add_argument("--slo-budget", type=float, default=5.0,
                   help="SLO 违反率预算（%%）：0%% 得满分，达到该值质量分归零")
    p.add_argument("--w-quality", type=float, default=0.7,
                   help="综合得分中质量分（SLO 达标度）的权重")
    p.add_argument("--w-cost", type=float, default=0.3,
                   help="综合得分中效率分（相对成本）的权重")
    p.add_argument("--no-plot", action="store_true", help="跳过绘图")
    p.add_argument("--quiet", action="store_true", help="减少控制台输出")
    # 注意：此处**故意不提供** --api-key 参数——命令行参数会进入 shell history
    # 与进程列表，属于明文泄露。Key 请通过环境变量 AI_MAPE_LLM_API_KEY 或 Web 页面输入。
    p.add_argument("--llm", action="store_true",
                   help="启用大模型顾问（等价于 --llm-mode advise，保留以兼容旧命令）")
    p.add_argument("--llm-mode", choices=("off", "advise", "search"), default="off",
                   help="大模型介入方式：off 不调用 / advise 单次参数建议 / search 离线策略搜索")
    p.add_argument("--llm-candidates", type=int, default=3,
                   help="search 模式请求的候选策略数（会被钳制到 2~4）")
    p.add_argument("--llm-retries", type=int, default=1,
                   help="首批候选全部被拒时的再提案轮数（钳制到 0~2，总轮数 ≤ 1+retries）")
    p.add_argument("--llm-eval-seeds", type=int, default=3,
                   help="每个候选的噪声种子数（1~5，默认 3）")
    p.add_argument("--llm-min-uplift", type=float, default=0.5,
                   help="接受 LLM 策略所需的最小综合分提升（相对默认基线）")
    p.add_argument("--llm-max-cost-increase-pct", type=float, default=5.0,
                   help="接受 LLM 策略允许的最大成本增幅（%%，相对默认基线）")
    p.add_argument("--llm-feature-mode", choices=("full", "causal"), default="causal",
                   help="特征口径：full 用整段轨迹（只能离线分析）/ causal 只用前导窗口")
    p.add_argument("--llm-prefix-steps", type=int, default=None,
                   help="causal 模式的前缀步数；缺省取轨迹前 20%%")
    p.add_argument("--llm-provider", default=None,
                   help=f"服务商预设：{list(PROVIDER_PRESETS)}")
    p.add_argument("--llm-base-url", default=None, help="OpenAI 兼容端点 Base URL")
    p.add_argument("--llm-model", default=None, help="模型名称")
    args = p.parse_args(argv)

    # 流量来源互斥校验：文件参数二选一，且与 builtin / alibaba_pts 语义一致
    if args.traffic_csv and args.traffic_file:
        p.error("--traffic-csv 与 --traffic-file 只能提供一个（两者等价）")
    if args.traffic_source == "builtin" and (args.traffic_csv or args.traffic_file):
        p.error("--traffic-source builtin 不能与 --traffic-csv/--traffic-file 同时使用")
    if args.traffic_source == "alibaba_pts" and not (args.traffic_csv or args.traffic_file):
        p.error("--traffic-source alibaba_pts 需要 --traffic-file 或 --traffic-csv")
    return args


def run_experiment(args: argparse.Namespace) -> Dict[str, object]:
    t_start = time.time()

    # ---------------- 1. 预生成并落盘流量 ----------------
    scenario = make_scenario(profile=args.profile, steps=args.steps, seed=args.seed,
                             step_seconds=args.step_seconds, csv_path=args.traffic_csv,
                             src_step_seconds=args.src_step_seconds,
                             traffic_column=args.traffic_column,
                             source=args.traffic_source,
                             traffic_file=args.traffic_file)
    os.makedirs(args.outdir, exist_ok=True)
    traffic_csv = scenario.save_csv(os.path.join(args.outdir, "traffic.csv"))
    traffic_manifest = os.path.join(args.outdir, "traffic_manifest.json")
    scenario.to_manifest(traffic_manifest)
    values = scenario.values

    # ---------------- 2. 实验配置 ----------------
    cfg = SystemConfig(
        step_seconds=args.step_seconds,
        slo_latency_ms=args.slo,
        pod_capacity_rps=args.pod_capacity,
    )
    static_replicas = args.static_replicas
    if static_replicas is None:
        peak = float(np.percentile(values, 99))
        static_replicas = int(math.ceil(peak * 1.15 / cfg.pod_capacity_rps))
        static_replicas = int(max(cfg.min_replicas, min(cfg.max_replicas, static_replicas)))

    if not args.quiet:
        print("\n" + "=" * 78)
        print("  AI-MAPE-K Controller Experiment")
        print("=" * 78)
        print(f"  traffic      : {scenario.name}  steps={scenario.steps}  "
              f"duration={scenario.duration_min:.1f} min  seed={args.seed}")
        st = scenario.stats()
        print(f"                 mean={st['mean']:.0f}  p95={st['p95']:.0f}  "
              f"max={st['max']:.0f} rps")
        print(f"  config       : pod_capacity={cfg.pod_capacity_rps} rps, "
              f"SLO p95={cfg.slo_latency_ms} ms, step={cfg.step_seconds}s")
        print(f"  static group : {static_replicas} replicas (provisioned by peak×1.15)")
        print(f"  traffic file : {traffic_csv}")

    # ---------------- 3. 可选：大模型（off / advise / search） ----------------
    # 三种模式的共同约束：LLM 只在实验开始前调用一次，控制周期内绝不触网。
    cfg_dict = cfg.as_dict()
    llm_mode = args.llm_mode if args.llm_mode != "off" else ("advise" if args.llm else "off")
    advisor: Optional[LLMAdvisor] = None
    hints: Optional[Dict[str, Any]] = None
    features: Optional[Dict[str, object]] = None
    chosen_card: Optional[StrategyCard] = None
    trials: List[Dict[str, object]] = []
    acceptance: Dict[str, object] = {}
    baseline_metrics: Dict[str, float] = {}
    selected_metrics: Optional[Dict[str, float]] = None
    llm_error: Optional[str] = None
    round_records: List[Dict[str, Any]] = []
    llm_calls = 0
    max_rounds = 1

    if llm_mode != "off":
        advisor = _build_advisor(args)
        if not advisor.cfg.configured:
            llm_error = f"未配置 API Key（环境变量 {ENV_KEY}）"
            if not args.quiet:
                print(f"  [llm] {llm_error}，回退默认 AI-MAPE 参数")
            advisor = None
        elif llm_mode == "advise":
            ok, sug = advisor.suggest_params(scenario.stats(), cfg_dict, args.profile)
            if ok:
                hints = sug
                if not args.quiet:
                    print(f"  [llm] 参数建议 (model={advisor.cfg.model}, "
                          f"key={mask_key(advisor.cfg.api_key)}):")
                    print(f"        margin={sug['margin']:.3f}, "
                          f"target_util={sug['target_util']:.3f}, "
                          f"horizon={sug['horizon']}")
            else:
                llm_error = str(sug.get("error", ""))[:200]
                if not args.quiet:
                    print(f"  [llm] 参数建议失败，沿用默认参数：{llm_error[:120]}")
        else:
            # search：LLM 出候选 → 评估 → 全拒则带反馈再提案（有限轮次）
            features = extract_features(values, mode=args.llm_feature_mode,
                                        prefix_steps=args.llm_prefix_steps)
            max_rounds = 1 + max(0, min(2, int(getattr(args, "llm_retries", 1))))
            seen_params: set = set()
            feedback: Optional[Dict[str, Any]] = None
            round_records: List[Dict[str, Any]] = []
            llm_calls = 0
            selected_trial = None
            baseline_trial = None

            for round_index in range(max_rounds):
                ok, payload = advisor.suggest_strategies(
                    features, cfg_dict, args.profile, args.llm_candidates,
                    feedback=feedback)
                llm_calls += 1
                if not ok:
                    llm_error = (str(payload.get("error", payload))[:200]
                                 if isinstance(payload, dict) else str(payload)[:200])
                    round_records.append({"round": round_index + 1, "candidates": [],
                                          "trials": [], "acceptance": {},
                                          "feedback_summary": feedback,
                                          "retry_triggered": False,
                                          "error": llm_error})
                    break

                fresh = [card for card in payload if _param_key(card) not in seen_params]
                for card in fresh:
                    seen_params.add(_param_key(card))
                unique, duplicates = dedupe_candidates(fresh)
                if len(unique) < 2:
                    llm_error = (f"第 {round_index + 1} 轮去重/去旧后仅 {len(unique)} 组新参数"
                                 f"（重复 {duplicates}），低于最低多样性 2")
                    round_records.append({"round": round_index + 1, "candidates": [],
                                          "trials": [], "acceptance": {},
                                          "feedback_summary": feedback,
                                          "retry_triggered": False,
                                          "error": llm_error})
                    break

                trials = _run_strategy_trials(unique, values, cfg, cfg_dict,
                                              args, static_replicas)
                selected_trial, acceptance, baseline_trial = _select_with_gates(trials, args)
                retry_needed = (selected_trial is None and round_index + 1 < max_rounds)
                round_records.append({
                    "round": round_index + 1,
                    "candidates": [trial["strategy"] for trial in trials],
                    "trials": trials,
                    "acceptance": acceptance,
                    "feedback_summary": feedback,
                    "retry_triggered": retry_needed,
                    "error": None,
                })
                if selected_trial is not None:
                    break
                if retry_needed:
                    feedback = _build_feedback(features, baseline_trial, acceptance,
                                               args, int(args.seed))

            if baseline_trial is not None:
                baseline_metrics = dict(baseline_trial["median"])
            if selected_trial is not None:
                card, _ = parse_card(selected_trial["strategy"])
                if card is not None:
                    chosen_card = card
                    hints = card.to_hints()
                    selected_metrics = dict(selected_trial["median"])
            if chosen_card is None and not llm_error:
                llm_error = str(acceptance.get("reason", "")) or "没有候选通过接受门槛"
            trials = round_records[-1]["trials"] if round_records else []

            if not args.quiet:
                print(f"  [llm] 策略搜索 (model={advisor.cfg.model}, "
                      f"features={args.llm_feature_mode}, rounds={len(round_records)}/{max_rounds}, "
                      f"seeds={len(_eval_seeds(args.seed, args.llm_eval_seeds))}):")
                for record in round_records:
                    print(f"      round {record['round']}: "
                          f"candidates={len(record['trials'])} "
                          f"retry={record['retry_triggered']}")
                    for trial in record["trials"]:
                        m = trial.get("median", {})
                        comp = trial.get("compliance", {})
                        print(f"        {trial['origin']:<7s} "
                              f"{trial['strategy']['strategy_id']:<22s} "
                              f"cost={m.get('cost_per_1k_requests', float('nan')):6.2f} "
                              f"score={m.get('composite_score', float('nan')):6.2f} "
                              f"compliant={comp.get('count')}/{comp.get('runs')}")
                print(f"        -> {'选中 ' + chosen_card.strategy_id if chosen_card else '回退默认 AI-MAPE'}"
                      f"（{llm_error or acceptance.get('reason', '')}）")

    # ---------------- 4. 并行运行四组控制器 ----------------

    pool = build_controller_pool(cfg, static_replicas=static_replicas)
    keys = [k for k in DEFAULT_CONTROLLER_KEYS if k in pool]

    if not args.quiet:
        print("\n  controllers  :")
        for d in describe_pool(pool):
            print(f"    - {d['label']:<26s} analyzer={d['analyzer']:<12s} "
                  f"planner={d['planner']:<10s} horizon={d['horizon']}")

    results: Dict[str, Dict[str, object]] = {}
    if args.sequential or args.workers <= 1:
        for k in keys:
            results[k] = run_single_controller(k, values, cfg_dict, args.seed,
                                               static_replicas, hints)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(keys))) as ex:
            futures = {
                ex.submit(run_single_controller, k, values, cfg_dict,
                          args.seed, static_replicas, hints): k
                for k in keys
            }
            for fut in as_completed(futures):
                k = futures[fut]
                results[k] = fut.result()

    # ---------------- 5. 汇总评估 ----------------
    ev = Evaluator(cfg, slo_budget_pct=args.slo_budget,
                   w_quality=args.w_quality, w_cost=args.w_cost)
    for k in keys:
        r = results[k]
        ev.begin_run(k, str(r["label"]), meta=dict(r["meta"]))  # type: ignore[arg-type]
        for s in r["steps"]:  # type: ignore[union-attr]
            ev.record(k, ControlStep(**s))  # type: ignore[arg-type]
        ev.attach_forecast(k, r["forecast_pairs"],      # type: ignore[arg-type]
                           r["forecast_pairs_h1"])      # type: ignore[arg-type]
        ev.attach_scale_events(k, r["scale_events"])  # type: ignore[arg-type]

    summary = ev.summary()

    if not args.quiet:
        ev.print_table()

    # ---------------- 6. 落盘 ----------------
    summary_csv = ev.to_csv(os.path.join(args.outdir, "comparison.csv"))
    summary_json = ev.to_json(os.path.join(args.outdir, "comparison.json"))
    traces = ev.to_traces_csv(args.outdir)

    llm_paths: Dict[str, str] = {}
    if llm_mode != "off":
        record = {
            "mode": llm_mode,
            "feature_mode": args.llm_feature_mode,
            # 可见性口径：feature_visibility 说明 LLM 输入是否看了未来；
            # selection_visibility 说明候选是怎么比较出来的（search 一律用完整目标轨迹回放）。
            "feature_visibility": ("full_trace" if args.llm_feature_mode == "full"
                                   else "causal_prefix"),
            "selection_visibility": ("full_target_replay" if llm_mode == "search"
                                     else "single_prompt_offline"),
            "online_claim_allowed": False,
            "causal_prefix_steps": (features or {}).get("window_steps"),
            "model": (advisor.cfg.model if advisor is not None else None),
            "llm_configured": bool(advisor is not None and advisor.cfg.configured),
            "features": features or {},
            "candidates_requested": int(args.llm_candidates),
            "candidates": [t["strategy"] for t in trials],
            "selected_strategy": chosen_card.to_dict() if chosen_card else None,
            "applied_hints": hints or {},
            "baseline_metrics": baseline_metrics,
            "selected_metrics": selected_metrics,
            "uplift_vs_default": (
                round(float(selected_metrics.get("composite_score", 0.0))
                      - float(baseline_metrics.get("composite_score", 0.0)), 4)
                if selected_metrics and baseline_metrics else None),
            "acceptance": acceptance,
            "acceptance_reason": acceptance.get("reason"),
            "selection": acceptance,
            "eval_seeds": list(_eval_seeds(args.seed, args.llm_eval_seeds)),
            "rounds_used": len(round_records),
            "max_rounds": int(max_rounds),
            "total_llm_calls": int(llm_calls),
            "rounds": [{key: value for key, value in record.items() if key != "trials"}
                       for record in round_records],
            "fallback_default": chosen_card is None,
            "fallback_card": default_card().to_dict() if chosen_card is None else None,
            "error": llm_error,
        }
        llm_paths["llm_strategy"] = _write_json(
            os.path.join(args.outdir, "llm_strategy.json"), record)
        llm_paths["llm_trials"] = _write_json(
            os.path.join(args.outdir, "llm_trials.json"),
            {"mode": llm_mode, "feature_mode": args.llm_feature_mode,
             "model": record["model"], "slo_budget_pct": args.slo_budget,
             "rounds": round_records,
             "trials": trials})

    paths: Dict[str, str] = {
        "traffic": traffic_csv,
        "manifest": traffic_manifest,
        "summary_csv": summary_csv,
        "summary_json": summary_json,
        "traces": ";".join(traces),
        **llm_paths,
    }

    # ---------------- 7. 出图 ----------------
    if not args.no_plot:
        try:
            paths.update(plot_all(ev, scenario_values=values,
                                  outdir=args.outdir, config=cfg, scenario=scenario))
        except Exception as exc:  # 绘图失败不应中断实验结论
            print(f"  [warn] 绘图失败：{exc}")

    # ---------------- 8. 可选：大模型结论报告 ----------------
    if advisor is not None and advisor.cfg.configured:
        ok, report = advisor.explain_results(summary, cfg.as_dict(), args.profile)
        if ok:
            rp = os.path.join(args.outdir, "report.md")
            with open(rp, "w", encoding="utf-8") as f:
                f.write(report if report.endswith("\n") else report + "\n")
            paths["report"] = rp
            if not args.quiet:
                print("\n  [llm] 结论报告：")
                for line in report.strip().splitlines():
                    print("    " + line)
        elif not args.quiet:
            print(f"  [llm] 报告生成失败：{str(report)[:160]}")

    elapsed = time.time() - t_start

    if not args.quiet:
        print(f"  elapsed      : {elapsed:.2f}s")
        print("  artifacts    :")
        for name, p in paths.items():
            if name == "traces":
                print(f"    - traces   : {len(traces)} files under {args.outdir}")
            else:
                print(f"    - {name:<12s}: {p}")
        _print_conclusion(summary, args.slo_budget, args.w_quality, args.w_cost)

    return {"evaluator": ev, "summary": summary, "paths": paths,
            "scenario": scenario, "config": cfg}


def _print_conclusion(summary: Dict[str, Dict[str, float]],
                      slo_budget_pct: float = 5.0,
                      w_quality: float = 0.7, w_cost: float = 0.3) -> None:
    """自动生成结论摘要：AI-MAPE 相对各组基线的改进幅度 + 综合排名。"""
    if "ai_mape" not in summary:
        return
    ai = summary["ai_mape"]
    ai_v, ai_c = ai["slo_violation_rate_pct"], ai["cost_per_1k_requests"]
    print("\n  conclusion   :  (AI-MAPE vs baselines; negative = AI-MAPE better)")
    for key in ("static", "hpa", "noai_mape"):
        if key not in summary:
            continue
        base = summary[key]
        bv, bc = base["slo_violation_rate_pct"], base["cost_per_1k_requests"]
        dv = ai_v - bv                       # 正 = AI 违反更多（更差）
        rel_c = (ai_c - bc) / bc * 100.0 if bc > 1e-9 else 0.0
        print(f"    vs {key:<10s}: SLO violation {bv:6.2f}% -> {ai_v:6.2f}% "
              f"({dv:+6.2f} pp) | cost/1k req {bc:6.2f} -> {ai_c:6.2f} ({rel_c:+6.1f}%)")

    # 预测精度：统一在 h=1 视界下比较，避免“视界越长误差越大”的口径偏差
    ai_rmse = ai.get("rmse_h1", float("nan"))
    ai_mape = ai.get("mape_h1_pct", float("nan"))
    print(f"    AI-MAPE   forecast @h=1: RMSE={ai_rmse:.2f} rps, MAPE={ai_mape:.2f}% "
          f"(decision horizon h={ai.get('forecast_horizon', float('nan')):.0f})")
    if "noai_mape" in summary:
        nb = summary["noai_mape"]
        n_rmse, n_mape = nb.get("rmse_h1", float("nan")), nb.get("mape_h1_pct", float("nan"))
        print(f"    NoAI-MAPE forecast @h=1: RMSE={n_rmse:.2f} rps, MAPE={n_mape:.2f}%")
        if n_rmse == n_rmse and ai_rmse == ai_rmse and n_rmse > 1e-9:
            print(f"    -> same-horizon RMSE reduction: "
                  f"{(n_rmse - ai_rmse) / n_rmse * 100:.1f}%")

    # ---- 综合得分（0-100，越高越好）：质量 + 效率的显式加权 ----
    print(f"\n  composite    :  (0-100, higher is better; "
          f"quality {w_quality:.2f} / efficiency {w_cost:.2f}, "
          f"SLO budget {slo_budget_pct:.1f}%)")
    order = sorted(summary, key=lambda k: -summary[k].get("composite_score", float("-inf")))
    for k in order:
        m = summary[k]
        mark = " [pareto]" if m.get("pareto_optimal", 0) >= 0.5 else ""
        print(f"    #{int(m.get('rank', 0))} {k:<10s} score {m['composite_score']:6.2f}  "
              f"(quality {m['quality_score']:5.1f} / efficiency {m['efficiency_score']:5.1f}, "
              f"cost {m['cost_per_1k_requests']:6.2f}{mark})")

    pareto = [k for k in order if summary[k].get("pareto_optimal", 0) >= 0.5]
    ok = [k for k in order if summary[k].get("slo_compliant", 0) >= 0.5]
    if len(pareto) == len(order):
        print(f"    pareto front : all {len(order)} controllers are mutually non-dominated "
              f"(i.e. they trace a quality-cost trade-off curve)")
    else:
        dominated = [k for k in order if k not in pareto]
        print(f"    pareto front : {', '.join(pareto)}   | dominated: {', '.join(dominated)}")
    print(f"    budget-pass  : {', '.join(ok) if ok else '(none)'}"
          f"  —— SLO 预算 {slo_budget_pct:.1f}% 内共 {len(ok)}/{len(order)} 组达标")
    if ok:
        cheapest = min(ok, key=lambda k: summary[k]["cost_per_1k_requests"])
        print(f"    best-in-budget: {cheapest} "
              f"(达标组中成本最低 = {summary[cheapest]['cost_per_1k_requests']:.2f} / 1k req)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
