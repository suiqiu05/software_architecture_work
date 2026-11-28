"""WebUI 与 LLM 搜索参数的轻量回归测试（不启动 HTTP 服务）。"""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import webui  # noqa: E402


class TestWebUILlmPayload(unittest.TestCase):
    def test_search_payload_maps_to_experiment_namespace(self):
        captured = {}
        original_run = webui.main_exp.run_experiment

        def fake_run(ns):
            captured.update(vars(ns))
            scenario = SimpleNamespace(name="steady", steps=1, stats=lambda: {})
            return {
                "summary": {"ai_mape": {"composite_score": 1.0}},
                "paths": {},
                "scenario": scenario,
            }

        job_id = "__test_webui_llm__"
        webui.main_exp.run_experiment = fake_run
        webui._JOBS[job_id] = {"id": job_id, "status": "queued"}
        try:
            webui._run_job_inner(job_id, {
                "profile": "steady",
                "steps": 1,
                "workers": 1,
                "llm_mode": "search",
                "llm_retries": 9,
                "llm_candidates": 1,
                "llm_feature_mode": "causal",
                "llm_prefix_steps": 12,
            })
        finally:
            webui.main_exp.run_experiment = original_run
            webui._JOBS.pop(job_id, None)

        self.assertEqual(captured["llm_mode"], "search")
        self.assertEqual(captured["llm_retries"], 2)
        self.assertEqual(captured["llm_candidates"], 2)
        self.assertEqual(captured["llm_feature_mode"], "causal")
        self.assertEqual(captured["llm_prefix_steps"], 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
