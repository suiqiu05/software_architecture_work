"""tests/test_llm_strategy.py —— LLM 离线策略搜索的验收用例（全程不访问网络）。

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import unittest
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main_exp                                                    # noqa: E402
from knowledge import SystemConfig                                 # noqa: E402
from llm_advisor import LLMAdvisor, LLMConfig                      # noqa: E402
from strategy_card import (STRATEGY_IDS, default_card,             # noqa: E402
                           dedupe_candidates, parse_card,
                           parse_candidates, select_best)
from workload_features import extract_features                     # noqa: E402

FIXTURE_DIR = tempfile.mkdtemp(prefix="llm_tests_")


def _card(strategy_id: str, margin: float = 1.1, util: float = 0.9,
          horizon: int = 3) -> Dict[str, Any]:
    return {"strategy_id": strategy_id, "margin": margin, "target_util": util,
            "horizon": horizon, "rationale": "test", "risk_flags": ["unit"]}


class FakeAdvisor(LLMAdvisor):
    """不发网络请求的假顾问：按轮次返回预置候选。"""

    def __init__(self, cards: List[Dict[str, Any]], configured: bool = True,
                 rounds: List[List[Dict[str, Any]]] = None):
        super().__init__(LLMConfig(api_key="test-key" if configured else "",
                                   model="fake-model"))
        self.cards = cards
        self.rounds = rounds
        self.calls = 0
        self.feedback_seen: List[Any] = []
        self.seen_features: Dict[str, Any] = {}

    def suggest_strategies(self, features, config, profile="composite",
                           n_candidates=3, feedback=None):
        self.calls += 1
        self.feedback_seen.append(feedback)
        self.seen_features = dict(features)
        if not self.cfg.configured:
            return False, {"error": "未配置 API Key"}
        if self.rounds is not None:
            index = min(self.calls - 1, len(self.rounds) - 1)
            return True, [dict(card) for card in self.rounds[index]]
        return True, [dict(card) for card in self.cards]


class TestWorkloadFeatures(unittest.TestCase):
    def test_feature_keys_present(self):
        values = [100 + 20 * (i % 12) for i in range(240)]
        features = extract_features(values, mode="full")
        for key in ("mean", "p50", "p95", "p99", "std", "peak_ratio", "trend",
                    "volatility", "change_points", "dominant_period",
                    "periodicity_strength", "burst_ratio", "mode"):
            self.assertIn(key, features)
        self.assertEqual(features["mode"], "full")
        self.assertEqual(features["window_steps"], 240)

    def test_causal_prefix_never_sees_future(self):
        base = [100 + (i % 30) * 5 for i in range(200)]
        mutated = list(base)
        for i in range(40, 200):
            mutated[i] *= 7.0                     # 只改"未来"
        first = extract_features(base, mode="causal", prefix_steps=40)
        second = extract_features(mutated, mode="causal", prefix_steps=40)
        self.assertEqual(first, second)
        self.assertEqual(first["window_steps"], 40)
        self.assertEqual(first["total_steps"], 200)

    def test_full_mode_does_see_whole_trace(self):
        base = [100.0] * 100
        mutated = list(base)
        mutated[50:] = [900.0] * 50
        self.assertNotEqual(extract_features(base, mode="full")["mean"],
                            extract_features(mutated, mode="full")["mean"])

    def test_default_causal_prefix_is_leading_window(self):
        values = [float(i) for i in range(100)]
        features = extract_features(values, mode="causal")
        self.assertEqual(features["window_steps"], 20)
        self.assertLess(features["window_steps"], features["total_steps"])


class TestStrategySchema(unittest.TestCase):
    def test_unknown_strategy_id_rejected(self):
        card, notices = parse_card({"strategy_id": "made_up", "margin": 1.1})
        self.assertIsNone(card)
        self.assertTrue(notices)

    def test_out_of_range_values_are_clamped(self):
        card, notices = parse_card({"strategy_id": "burst_guard", "margin": 9.0,
                                    "target_util": 0.1, "horizon": 99})
        self.assertIsNotNone(card)
        self.assertAlmostEqual(card.margin, 1.35, places=6)
        self.assertAlmostEqual(card.target_util, 0.82, places=6)
        self.assertEqual(card.horizon, 5)
        self.assertTrue(any("钳制" in note for note in notices))

    def test_candidate_count_bounds(self):
        ok, cards, notices = parse_candidates({"strategies": [_card("burst_guard")]}, 3)
        self.assertFalse(ok)
        self.assertTrue(notices)

    def test_valid_candidates_parse(self):
        payload = {"strategies": [_card("steady_conservative"),
                                  _card("periodic_follow"),
                                  _card("burst_guard")]}
        ok, cards, notices = parse_candidates(payload, 3)
        self.assertTrue(ok)
        self.assertEqual(len(cards), 3)
        self.assertFalse(notices)
        self.assertTrue(all(card.strategy_id in STRATEGY_IDS for card in cards))


class TestSelection(unittest.TestCase):
    def test_prefers_slo_compliant_then_composite(self):
        trials = [
            {"strategy": _card("burst_guard").copy(),
             "metrics": {"slo_violation_rate_pct": 9.0, "composite_score": 99.0,
                         "cost_per_1k_requests": 1.0}},
            {"strategy": _card("steady_conservative").copy(),
             "metrics": {"slo_violation_rate_pct": 1.0, "composite_score": 50.0,
                         "cost_per_1k_requests": 9.0}},
            {"strategy": _card("periodic_follow").copy(),
             "metrics": {"slo_violation_rate_pct": 2.0, "composite_score": 70.0,
                         "cost_per_1k_requests": 7.0}},
        ]
        card, reason = select_best(trials, slo_budget_pct=5.0)
        self.assertEqual(card.strategy_id, "periodic_follow")
        self.assertEqual(reason["basis"], "slo_compliant")
        self.assertEqual(reason["compliant_count"], 2)

    def test_no_compliant_candidate_returns_none(self):
        trials = [
            {"strategy": _card("burst_guard").copy(),
             "metrics": {"slo_violation_rate_pct": 30.0, "composite_score": 40.0,
                         "cost_per_1k_requests": 9.0}},
            {"strategy": _card("steady_conservative").copy(),
             "metrics": {"slo_violation_rate_pct": 20.0, "composite_score": 80.0,
                         "cost_per_1k_requests": 8.0}},
        ]
        card, reason = select_best(trials, slo_budget_pct=5.0)
        self.assertIsNone(card)
        self.assertEqual(reason["basis"], "no_compliant_candidate")
        self.assertEqual(reason["compliant_count"], 0)


class TestAdvisorContracts(unittest.TestCase):
    def test_invalid_json_returns_failure_without_raising(self):
        class BadJSON(LLMAdvisor):
            def chat(self, messages, max_tokens=800, temperature=None):
                return True, "这不是 JSON"

        ok, payload = BadJSON(LLMConfig(api_key="k")).suggest_strategies(
            {"mean": 1.0}, {}, n_candidates=3)
        self.assertFalse(ok)
        self.assertIn("error", payload)

    def test_unconfigured_advisor_fails_softly(self):
        ok, payload = LLMAdvisor(LLMConfig(api_key="")).suggest_strategies(
            {"mean": 1.0}, {}, n_candidates=3)
        self.assertFalse(ok)
        self.assertIn("error", payload)

    def test_legacy_suggest_params_still_available(self):
        self.assertTrue(hasattr(LLMAdvisor, "suggest_params"))
        self.assertTrue(hasattr(LLMAdvisor, "suggest_strategies"))

    def test_suggest_strategies_feedback_is_optional(self):
        import inspect
        params = inspect.signature(LLMAdvisor.suggest_strategies).parameters
        self.assertIn("feedback", params)
        self.assertIsNone(params["feedback"].default)
        # 旧调用（不传 feedback）仍然可用且安全失败
        ok, payload = LLMAdvisor(LLMConfig(api_key="")).suggest_strategies(
            {"mean": 1.0}, {}, "composite", 3)
        self.assertFalse(ok)


class TestAcceptanceGates(unittest.TestCase):
    """默认基线防护 + 3 种子稳健评估 + 不劣于默认的接受门槛（纯合成数据，不跑仿真）。"""

    BUDGET = 5.0

    def _trial(self, origin, sid, scores, costs, viols):
        seeds = [42 + 1000 * i for i in range(len(scores))]
        reps = [{"seed": s,
                 "metrics": {"composite_score": sc, "cost_per_1k_requests": c,
                             "slo_violation_rate_pct": v}}
                for s, sc, c, v in zip(seeds, scores, costs, viols)]
        median = {"composite_score": statistics.median(scores),
                  "cost_per_1k_requests": statistics.median(costs),
                  "slo_violation_rate_pct": statistics.median(viols)}
        count = sum(1 for v in viols if v <= self.BUDGET)
        required = int(math.ceil(len(viols) * 2.0 / 3.0))
        return {"origin": origin, "strategy": _card(sid), "seeds": seeds,
                "replicates": reps, "median": median,
                "compliance": {"count": count, "runs": len(viols),
                               "required": required, "rate": count / len(viols)}}

    def _args(self, **over):
        base = dict(llm_min_uplift=0.5, llm_max_cost_increase_pct=5.0,
                    slo_budget=self.BUDGET, seed=42)
        base.update(over)
        return argparse.Namespace(**base)

    def test_default_baseline_always_present(self):
        trials = [self._trial("default", "conservative_fallback",
                              [50, 50, 50], [10, 10, 10], [1, 1, 1])]
        selected, acceptance, baseline = main_exp._select_with_gates(
            trials, self._args())
        self.assertIsNone(selected)
        self.assertIsNotNone(baseline)
        self.assertFalse(acceptance["accepted"])

    def test_missing_baseline_refuses_to_select(self):
        trials = [self._trial("llm", "burst_guard", [90, 90, 90], [10, 10, 10], [1, 1, 1])]
        selected, acceptance, baseline = main_exp._select_with_gates(
            trials, self._args())
        self.assertIsNone(selected)
        self.assertIsNone(baseline)
        self.assertIn("默认基线", acceptance["reason"])

    def test_accepts_llm_with_uplift_and_cost_within_limit(self):
        trials = [self._trial("default", "conservative_fallback",
                              [50, 50, 50], [10, 10, 10], [1, 1, 1]),
                  self._trial("llm", "burst_guard",
                              [52, 52.2, 51.8], [10.3, 10.3, 10.3], [1, 1, 1])]
        selected, acceptance, baseline = main_exp._select_with_gates(
            trials, self._args())
        self.assertIsNotNone(selected)
        self.assertEqual(selected["strategy"]["strategy_id"], "burst_guard")
        self.assertTrue(acceptance["accepted"])

    def test_rejects_llm_when_cost_too_high(self):
        trials = [self._trial("default", "conservative_fallback",
                              [50, 50, 50], [10, 10, 10], [1, 1, 1]),
                  self._trial("llm", "burst_guard",
                              [60, 60, 60], [12, 12, 12], [1, 1, 1])]   # +20%
        selected, acceptance, _ = main_exp._select_with_gates(trials, self._args())
        self.assertIsNone(selected)
        self.assertTrue(any("成本" in c["reason"] for c in acceptance["candidates"]))

    def test_one_bad_seed_still_passes_2_of_3(self):
        trials = [self._trial("default", "conservative_fallback",
                              [50, 50, 50], [10, 10, 10], [1, 1, 1]),
                  self._trial("llm", "steady_conservative",
                              [52, 52, 52], [10.2, 10.2, 10.2], [1, 1, 6])]
        selected, _, _ = main_exp._select_with_gates(trials, self._args())
        self.assertIsNotNone(selected)

    def test_two_bad_seeds_rejected(self):
        trials = [self._trial("default", "conservative_fallback",
                              [50, 50, 50], [10, 10, 10], [1, 1, 1]),
                  self._trial("llm", "steady_conservative",
                              [52, 52, 52], [10.2, 10.2, 10.2], [1, 6, 7])]
        selected, acceptance, _ = main_exp._select_with_gates(trials, self._args())
        self.assertIsNone(selected)
        self.assertTrue(any("达标" in c["reason"] for c in acceptance["candidates"]))

    def test_duplicate_candidates_are_deduped(self):
        cards = [_card("burst_guard", margin=1.20, util=0.90, horizon=3),
                 _card("steady_conservative", margin=1.20, util=0.90, horizon=3)]
        unique, duplicates = dedupe_candidates(cards)
        self.assertEqual(len(unique), 1)
        self.assertEqual(len(duplicates), 1)

    def test_median_high_but_base_seed_drop_is_rejected(self):
        """中位数漂亮但 base seed 变差 → 拒绝（最终实验只跑 base seed）。"""
        base = self._trial("default", "conservative_fallback",
                           [50, 50, 50], [10, 10, 10], [1, 1, 1])
        llm = self._trial("llm", "burst_guard",
                          [49, 60, 60], [10.2, 10.2, 10.2], [1, 1, 1])
        self.assertEqual([r["seed"] for r in llm["replicates"]], [42, 1042, 2042])
        selected, acceptance, _ = main_exp._select_with_gates([base, llm], self._args())
        self.assertIsNone(selected)
        record = acceptance["candidates"][0]
        self.assertAlmostEqual(record["median_uplift_vs_default"], 10.0, places=4)
        self.assertAlmostEqual(record["base_uplift_vs_default"], -1.0, places=4)
        self.assertIn("base seed", record["reason"])

    def test_accepts_when_base_and_median_both_pass(self):
        base = self._trial("default", "conservative_fallback",
                           [50, 50, 50], [10, 10, 10], [1, 1, 1])
        llm = self._trial("llm", "steady_conservative",
                          [52, 52.4, 51.8], [10.2, 10.3, 10.1], [1, 1, 1])
        selected, acceptance, _ = main_exp._select_with_gates([base, llm], self._args())
        self.assertIsNotNone(selected)
        record = acceptance["candidates"][0]
        self.assertTrue(record["accepted"])
        for key in ("base_uplift_vs_default", "median_uplift_vs_default",
                    "base_cost_increase_pct", "median_cost_increase_pct",
                    "per_seed_uplift"):
            self.assertIn(key, record)
        self.assertEqual(set(record["per_seed_uplift"]), {"42", "1042", "2042"})


class TestEnsemblePrior(unittest.TestCase):
    """StrategyCard 的可选先验：只影响初始权重，不锁定在线学习。"""

    def test_prior_normalized_and_invalid_dropped(self):
        card, notices = parse_card({
            "strategy_id": "periodic_follow", "margin": 1.1, "target_util": 0.9,
            "horizon": 3, "ensemble_prior": {"ewma": 2, "holt": 2, "bogus": 9, "last": -1},
        })
        self.assertIsNotNone(card)
        self.assertEqual(set(card.ensemble_prior), {"ewma", "holt"})
        self.assertAlmostEqual(sum(card.ensemble_prior.values()), 1.0, places=6)
        self.assertAlmostEqual(card.ensemble_prior["ewma"], 0.5, places=6)
        self.assertTrue(any("未知模型" in note for note in notices))
        self.assertTrue(any("非法权重" in note for note in notices))

    def test_all_invalid_prior_is_ignored(self):
        card, notes = parse_card({"strategy_id": "burst_guard",
                                  "ensemble_prior": {"ewma": 0, "nope": 1}})
        self.assertIsNotNone(card)
        self.assertIsNone(card.ensemble_prior)
        self.assertTrue(notes)

    def test_season_period_clamped(self):
        high, _ = parse_card({"strategy_id": "periodic_follow", "season_period": 5000})
        low, _ = parse_card({"strategy_id": "periodic_follow", "season_period": 3})
        self.assertEqual(high.season_period, 720)
        self.assertEqual(low.season_period, 8)

    def test_analyzer_apply_prior_sets_weights_and_period(self):
        from analyze import EnsembleAnalyzer
        analyzer = EnsembleAnalyzer()
        applied = analyzer.apply_prior({"last": 1.0, "ewma": 3.0}, 48)
        names = [model.name for model in analyzer.models]
        weights = dict(zip(names, analyzer._weights))
        self.assertAlmostEqual(weights["last"], 0.25, places=6)
        self.assertAlmostEqual(weights["ewma"], 0.75, places=6)
        fourier = next(m for m in analyzer.models if m.name == "fourier_rls")
        self.assertAlmostEqual(fourier.period, 48.0, places=6)
        self.assertEqual(applied["season_period"], 48)

    def test_online_learning_still_updates_after_prior(self):
        from analyze import EnsembleAnalyzer
        from knowledge import KnowledgeBase
        analyzer = EnsembleAnalyzer()
        analyzer.apply_prior({"last": 1.0}, 48)
        before = analyzer._weights.copy()
        kb = KnowledgeBase()
        for value in (100, 105, 110, 400, 420):
            analyzer.observe(float(value), float(value), kb)
        self.assertFalse((analyzer._weights == before).all(),
                         "先验之后 Hedge 仍必须继续更新权重")

    def test_controller_apply_hints_records_prior(self):
        from controller_pool import AIMapeController
        controller = AIMapeController()
        applied = controller.apply_hints({
            "margin": 1.1, "target_util": 0.9, "horizon": 3,
            "ensemble_prior": {"fourier_rls": 0.75, "holt": 0.25},
            "season_period": 120,
        })
        self.assertIn("ensemble_prior", applied)
        self.assertEqual(applied["season_period"], 120)
        self.assertAlmostEqual(applied["ensemble_prior"]["fourier_rls"], 0.75, places=6)

    def test_final_run_receives_prior(self):
        """最终实验的单控制器调用确实把 prior 应用到启动器上。"""
        cfg = SystemConfig()
        result = main_exp.run_single_controller(
            "ai_mape", [120.0] * 20, cfg.as_dict(), 42, None,
            {"margin": 1.05, "target_util": 0.92, "horizon": 3,
             "ensemble_prior": {"fourier_rls": 1.0}, "season_period": 96})
        applied = result["meta"]["llm_hints_applied"]
        self.assertEqual(applied["ensemble_prior"], {"fourier_rls": 1.0})
        self.assertEqual(applied["season_period"], 96)

    def test_old_card_without_prior_is_compatible(self):
        card, notes = parse_card({"strategy_id": "steady_conservative",
                                  "margin": 1.1, "target_util": 0.9, "horizon": 3})
        self.assertIsNone(card.ensemble_prior)
        self.assertIsNone(card.season_period)
        self.assertNotIn("ensemble_prior", card.to_dict())
        self.assertNotIn("season_period", card.to_hints())
        self.assertFalse(notes)


class TestSearchModeIntegration(unittest.TestCase):
    """端到端：搜索确实影响最终实验，且可降级。"""

    def _args(self, outdir: str, mode: str = "search", extra=()):
        return main_exp.parse_args([
            "--profile", "diurnal", "--steps", "30", "--sequential",
            "--outdir", outdir, "--no-plot", "--quiet",
            "--slo-budget", "100",          # 放宽预算，确保候选可达标以验证"选优"分支
            "--llm-mode", mode, "--llm-candidates", "2", "--llm-retries", "0",
            "--llm-feature-mode", "causal", "--llm-prefix-steps", "10",
        ] + list(extra))

    def test_search_applies_selected_strategy_and_writes_artifacts(self):
        outdir = os.path.join(FIXTURE_DIR, "search_out")
        fake = FakeAdvisor([_card("burst_guard", margin=1.25, util=0.88, horizon=4),
                            _card("steady_conservative", margin=1.05, util=0.95, horizon=2)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "0",
                               "--llm-max-cost-increase-pct", "100"]))
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        with open(result["paths"]["llm_trials"], encoding="utf-8") as handle:
            trials = json.load(handle)
        self.assertEqual(record["mode"], "search")
        self.assertEqual(record["feature_mode"], "causal")
        self.assertEqual(record["causal_prefix_steps"], 10)
        self.assertFalse(record["fallback_default"])
        # 可见性口径：LLM 输入不看未来，但候选比较仍用完整目标轨迹 → 不允许在线声明
        self.assertEqual(record["feature_visibility"], "causal_prefix")
        self.assertEqual(record["selection_visibility"], "full_target_replay")
        self.assertFalse(record["online_claim_allowed"])
        self.assertEqual(len(trials["trials"]), 3)   # 默认基线 + 2 个 LLM 候选
        origins = [t["origin"] for t in trials["trials"]]
        self.assertEqual(origins.count("default"), 1)
        self.assertEqual(origins.count("llm"), 2)
        for trial in trials["trials"]:
            self.assertEqual(len(trial["replicates"]), 3)          # 3 个噪声种子
            self.assertIn("median", trial)
            self.assertEqual(trial["compliance"]["required"], 2)  # ceil(3*2/3)
        self.assertTrue(record["baseline_metrics"])
        self.assertTrue(record["selected_metrics"])
        self.assertIsNotNone(record["uplift_vs_default"])
        self.assertTrue(record["acceptance"]["accepted"])
        card = record["selected_strategy"]
        self.assertIn(card["strategy_id"], STRATEGY_IDS)
        self.assertAlmostEqual(record["applied_hints"]["margin"], card["margin"], places=4)
        self.assertAlmostEqual(record["applied_hints"]["target_util"],
                               card["target_util"], places=4)
        self.assertEqual(record["applied_hints"]["horizon"], card["horizon"])
        self.assertEqual(fake.seen_features["window_steps"], 10)

    def test_search_without_key_falls_back_and_still_finishes(self):
        outdir = os.path.join(FIXTURE_DIR, "fallback_out")
        fake = FakeAdvisor([_card("burst_guard")], configured=False)
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(outdir))
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertTrue(record["fallback_default"])
        self.assertIn("API Key", record["error"])
        self.assertIn("ai_mape", result["summary"])
        self.assertEqual(record["applied_hints"], {})
        self.assertFalse(record["online_claim_allowed"])
        self.assertEqual(record["selection_visibility"], "full_target_replay")

    def test_search_without_compliant_candidate_falls_back(self):
        """SLO 是硬约束：所有候选都不达标时不得挑违反候选。"""
        outdir = os.path.join(FIXTURE_DIR, "no_compliant_out")
        fake = FakeAdvisor([_card("burst_guard", margin=1.30, util=0.84, horizon=5),
                            _card("steady_conservative", margin=1.05, util=0.95, horizon=2)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            args = main_exp.parse_args([
                "--profile", "diurnal", "--steps", "30", "--sequential",
                "--outdir", outdir, "--no-plot", "--quiet",
                "--slo", "1",                      # SLO=1ms → 所有候选必然全部违反
                "--llm-mode", "search", "--llm-candidates", "2",
                "--llm-feature-mode", "causal", "--llm-prefix-steps", "10",
            ])
            result = main_exp.run_experiment(args)
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertTrue(record["fallback_default"])
        self.assertEqual(record["applied_hints"], {})
        self.assertIsNone(record["selected_strategy"])
        self.assertFalse(record["acceptance"]["accepted"])
        self.assertTrue(any("达标" in c["reason"]
                            for c in record["acceptance"]["candidates"]))
        self.assertIn("ai_mape", result["summary"])

    def test_llm_must_beat_default_uplift_or_fallback(self):
        """默认基线最优时：LLM 达不到提升门槛 → 回退且 applied_hints 为空。"""
        outdir = os.path.join(FIXTURE_DIR, "baseline_wins_out")
        fake = FakeAdvisor([_card("burst_guard", margin=1.30, util=0.84, horizon=5),
                            _card("steady_conservative", margin=1.05, util=0.95, horizon=2)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "999"]))
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertTrue(record["fallback_default"])
        self.assertEqual(record["applied_hints"], {})
        self.assertIsNone(record["selected_strategy"])
        self.assertFalse(record["acceptance"]["accepted"])
        self.assertTrue(any("提升" in c["reason"]
                            for c in record["acceptance"]["candidates"]))

    def test_duplicate_llm_candidates_fall_back(self):
        """LLM 返回两组相同参数 → 去重后不足 2 组 → 判失败并回退默认。"""
        outdir = os.path.join(FIXTURE_DIR, "dup_out")
        same = _card("burst_guard", margin=1.20, util=0.90, horizon=3)
        fake = FakeAdvisor([dict(same), dict(same)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-eval-seeds", "1"]))
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertTrue(record["fallback_default"])
        self.assertEqual(record["applied_hints"], {})
        self.assertIn("多样性", record["error"])

    def test_accepted_candidate_does_not_degrade_final_run(self):
        """接受后的最终 AI-MAPE（base seed）综合分不低于 off，成本不超门槛。"""
        outdir = os.path.join(FIXTURE_DIR, "no_degrade_out")
        fake = FakeAdvisor([
            _card("conservative_fallback", margin=1.05, util=0.92, horizon=3),
            _card("steady_conservative", margin=1.05, util=0.95, horizon=2),
        ])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "0",
                               "--llm-max-cost-increase-pct", "5"]))
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        off = main_exp.run_experiment(
            self._args(os.path.join(FIXTURE_DIR, "off_compare"), mode="off"))

        ai = result["summary"]["ai_mape"]
        off_ai = off["summary"]["ai_mape"]
        self.assertFalse(record["fallback_default"])
        self.assertGreaterEqual(ai["composite_score"], off_ai["composite_score"] - 1e-9)
        self.assertLessEqual(ai["cost_per_1k_requests"],
                             off_ai["cost_per_1k_requests"] * 1.05 + 1e-9)

    def test_first_round_winner_calls_llm_once(self):
        outdir = os.path.join(FIXTURE_DIR, "one_round_out")
        fake = FakeAdvisor([_card("conservative_fallback", 1.05, 0.92, 3),
                            _card("steady_conservative", 1.05, 0.95, 2)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "0", "--llm-retries", "1"]))
        finally:
            main_exp._build_advisor = original
        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertEqual(fake.calls, 1, "首轮已有获胜者时不得再调用 LLM")
        self.assertEqual(record["rounds_used"], 1)
        self.assertEqual(record["total_llm_calls"], 1)
        self.assertFalse(record["fallback_default"])

    def test_retry_round_improves_and_is_accepted(self):
        """首轮全拒 → 带反馈再提案 → 第二轮接受，且反馈含拒绝原因。"""
        outdir = os.path.join(FIXTURE_DIR, "retry_ok_out")
        round1 = [_card("burst_guard", 1.30, 0.84, 5),
                  _card("burst_guard", 1.35, 0.82, 4)]
        round2 = [_card("conservative_fallback", 1.05, 0.92, 3),
                  _card("steady_conservative", 1.05, 0.95, 2)]
        fake = FakeAdvisor([], rounds=[round1, round2])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "0", "--llm-retries", "1"]))
        finally:
            main_exp._build_advisor = original

        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        with open(result["paths"]["llm_trials"], encoding="utf-8") as handle:
            trials = json.load(handle)

        self.assertEqual(fake.calls, 2)
        self.assertEqual(record["rounds_used"], 2)
        self.assertEqual(record["total_llm_calls"], 2)
        self.assertFalse(record["fallback_default"])
        self.assertIsNotNone(record["selected_strategy"])

        # 第二轮确实带上了第一轮的拒绝反馈，且不含敏感字段
        feedback = fake.feedback_seen[1]
        self.assertIsInstance(feedback, dict)
        self.assertTrue(feedback["rejected"])
        self.assertTrue(any(item.get("reason") for item in feedback["rejected"]))
        self.assertNotIn("api_key", json.dumps(feedback).lower())

        # rounds artifact 完整
        self.assertEqual(len(record["rounds"]), 2)
        for entry in record["rounds"]:
            for key in ("round", "acceptance", "feedback_summary",
                        "retry_triggered", "candidates"):
                self.assertIn(key, entry)
        self.assertTrue(record["rounds"][0]["retry_triggered"])
        self.assertFalse(record["rounds"][1]["retry_triggered"])
        self.assertEqual(len(trials["rounds"]), 2)
        self.assertEqual(len(trials["rounds"][0]["trials"]), 3)   # 默认 + 2 候选

    def test_retries_exhausted_falls_back(self):
        outdir = os.path.join(FIXTURE_DIR, "retry_exhausted_out")
        fake = FakeAdvisor([_card("burst_guard", 1.30, 0.84, 5),
                            _card("burst_guard", 1.35, 0.82, 4)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "999", "--llm-retries", "1"]))
        finally:
            main_exp._build_advisor = original
        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertEqual(fake.calls, 2)            # 1 首轮 + 1 重试，不无限重试
        self.assertEqual(record["rounds_used"], 2)
        self.assertTrue(record["fallback_default"])
        self.assertEqual(record["applied_hints"], {})

    def test_duplicate_second_round_falls_back(self):
        """第二轮重复第一轮参数 → 去旧后不足 2 组 → 判无效并回退。"""
        outdir = os.path.join(FIXTURE_DIR, "retry_dup_out")
        same = [_card("burst_guard", 1.30, 0.84, 5),
                _card("steady_conservative", 1.05, 0.95, 2)]
        fake = FakeAdvisor([], rounds=[list(same), list(same)])
        original = main_exp._build_advisor
        main_exp._build_advisor = lambda args: fake
        try:
            result = main_exp.run_experiment(self._args(
                outdir, extra=["--llm-min-uplift", "999", "--llm-retries", "1"]))
        finally:
            main_exp._build_advisor = original
        with open(result["paths"]["llm_strategy"], encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertEqual(fake.calls, 2)
        self.assertTrue(record["fallback_default"])
        self.assertEqual(record["applied_hints"], {})
        self.assertIn("多样性", record["error"])
        self.assertEqual(record["rounds_used"], 2)

    def test_off_mode_writes_no_llm_artifacts(self):
        outdir = os.path.join(FIXTURE_DIR, "off_out")
        args = main_exp.parse_args(["--profile", "steady", "--steps", "20",
                                    "--sequential", "--outdir", outdir,
                                    "--no-plot", "--quiet"])
        result = main_exp.run_experiment(args)
        self.assertNotIn("llm_strategy", result["paths"])
        self.assertFalse(os.path.exists(os.path.join(outdir, "llm_strategy.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
