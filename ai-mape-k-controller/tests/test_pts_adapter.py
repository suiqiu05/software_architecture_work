"""tests/test_pts_adapter.py —— 阿里云 PTS 真实流量接入的验收用例。

标准 unittest，可被 discover 发现：

    python -m unittest discover -s tests -v

也保留直接入口：

    python tests/test_pts_adapter.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import traffic_generator as tg                                    # noqa: E402
from traffic_generator import TrafficScenario, load_alibaba_pts    # noqa: E402

FIXTURE_DIR = tempfile.mkdtemp(prefix="pts_tests_")


def _write(name: str, text: str, encoding: str = "utf-8-sig") -> str:
    path = os.path.join(FIXTURE_DIR, name)
    with open(path, "w", encoding=encoding, newline="") as handle:
        handle.write(text)
    return path


def _stamp(seconds: float) -> str:
    """秒偏移 → 2026-11-28 HH:MM:SS（超过 1 小时自动进位）。"""
    whole = int(seconds)
    return "2026-11-28 %02d:%02d:%02d" % (
        10 + whole // 3600, (whole // 60) % 60, whole % 60)


def _cumulative_counts(rows: int = 450, per_second: int = 600) -> str:
    lines = ["时间,请求数"]
    total = 0
    for index in range(rows):
        total += per_second
        lines.append("%s,%d" % (_stamp(index), total))
    return "\n".join(lines)


class TestCsvAdapter(unittest.TestCase):
    """外部流量接入的主路径。"""

    def test_count_1s_yields_90_periods(self):
        """count_1s：450 行 1s 累计计数 → 90 个 5s 控制周期（约定值 90）。"""
        scenario = TrafficScenario.load_alibaba_pts(
            _write("count_1s.csv", _cumulative_counts()))
        self.assertEqual(scenario.steps, 90)
        self.assertAlmostEqual(float(scenario.values.mean()), 600.0, places=6)

    def test_cumulative_first_window_is_90(self):
        """累计请求数：首行是基线，首窗口应为 90（不是 70）。"""
        text = "\n".join([
            "时间,请求数",
            "2026-01-01 00:00:00,100",
            "2026-01-01 00:00:01,110",
            "2026-01-01 00:00:02,220",
            "2026-01-01 00:00:03,330",
            "2026-01-01 00:00:04,440",
            "2026-01-01 00:00:05,550",
        ])
        scenario = load_alibaba_pts(_write("cum_6rows.csv", text), step_seconds=5.0)
        self.assertEqual([round(float(v), 6) for v in scenario.values], [90.0, 110.0])

    def test_rate_1s_downsampled_to_5s(self):
        lines = ["时间,RPS"] + ["%s,%d" % (_stamp(i), 100 + i // 5) for i in range(50)]
        scenario = TrafficScenario.load_alibaba_pts(
            _write("rate_1s.csv", "\n".join(lines)))
        self.assertEqual(scenario.steps, 10)
        self.assertTrue(scenario.source_meta["resample"].startswith("downsample"))

    def test_10s_source_upsampled_to_5s(self):
        """10s 采样喂 5s 控制周期必须上采样，不能被压成一半长度。"""
        lines = ["timestamp,rps"] + ["%s,%d" % (_stamp(i * 10), 100 + i)
                                     for i in range(30)]
        scenario = TrafficScenario.load_alibaba_pts(
            _write("coarse_10s.csv", "\n".join(lines)))
        self.assertEqual(scenario.steps, 59)
        self.assertTrue(scenario.source_meta["resample"].startswith("upsample"))
        self.assertAlmostEqual(float(scenario.values[0]), 100.0, places=6)
        self.assertAlmostEqual(float(scenario.values[1]), 100.5, places=6)

    def test_internal_format_unchanged(self):
        lines = ["step,arrival_rps"] + ["%d,%d" % (i, 100 + i) for i in range(20)]
        scenario = TrafficScenario.load_csv(
            _write("internal.csv", "\n".join(lines)))
        self.assertEqual(scenario.steps, 20)
        self.assertEqual(scenario.source_meta["value_column"], "arrival_rps")
        self.assertEqual(scenario.source_meta["resample"], "none")

    def test_public_api_exists(self):
        self.assertTrue(callable(tg.load_alibaba_pts))
        self.assertTrue(callable(TrafficScenario.load_alibaba_pts))
        self.assertTrue(callable(TrafficScenario.to_manifest))

    def test_source_meta_populated(self):
        lines = ["时间,RPS"] + ["%s,%d" % (_stamp(i), 100) for i in range(20)]
        scenario = load_alibaba_pts(_write("meta.csv", "\n".join(lines)))
        meta = scenario.source_meta
        self.assertTrue(meta)
        self.assertEqual(meta["source"], "alibaba_pts")
        self.assertEqual(meta["value_column"], "RPS")
        self.assertEqual(meta["time_column"], "时间")
        self.assertAlmostEqual(float(meta["src_step_seconds"]), 1.0, places=9)
        self.assertEqual(meta["out_steps"], scenario.steps)

    def test_to_manifest_roundtrip(self):
        lines = ["时间,RPS"] + ["%s,%d" % (_stamp(i), 100) for i in range(40)]
        scenario = load_alibaba_pts(_write("manifest_src.csv", "\n".join(lines)))
        manifest = scenario.to_manifest()
        self.assertEqual(manifest["manifest_version"], 1)
        self.assertEqual(manifest["steps"], 8)
        self.assertEqual(manifest["source"]["source"], "alibaba_pts")

        target = os.path.join(FIXTURE_DIR, "manifest.json")
        scenario.to_manifest(target)
        with open(target, encoding="utf-8") as handle:
            dumped = json.load(handle)
        self.assertEqual(dumped["source"]["value_column"], "RPS")
        self.assertGreater(dumped["stats"]["mean"], 0)

    def test_synthetic_profile_has_source_meta(self):
        scenario = tg.make_scenario(profile="steady", steps=30, seed=1)
        self.assertEqual(scenario.source_meta["source"], "generator")
        self.assertEqual(scenario.to_manifest()["steps"], 30)

    def test_make_scenario_source_switch(self):
        lines = ["时间,RPS"] + ["%s,%d" % (_stamp(i), 100) for i in range(20)]
        path = _write("switch.csv", "\n".join(lines))

        builtin = tg.make_scenario(profile="steady", steps=12, seed=1, source="builtin")
        self.assertEqual(builtin.steps, 12)

        with self.assertRaises(ValueError):
            tg.make_scenario(source="builtin", traffic_file=path)
        with self.assertRaises(ValueError):
            tg.make_scenario(source="alibaba_pts")
        with self.assertRaises(ValueError):
            tg.make_scenario(traffic_file=path, csv_path=path)

        auto = tg.make_scenario(traffic_file=path)
        self.assertEqual(auto.source_meta["value_column"], "RPS")
        explicit = tg.make_scenario(source="alibaba_pts", traffic_file=path)
        self.assertEqual(explicit.steps, auto.steps)


class TestValidation(unittest.TestCase):
    """导入期校验：不允许静默通过。"""

    def test_single_missing_point_interpolated(self):
        """1s 源相差 2s（缺 1 个点）：线性插值补齐，不报错、不 forward-fill。"""
        lines = ["时间,RPS"] + ["%s,%d" % (_stamp(t), v)
                                for t, v in ((0, 10), (1, 20), (3, 40), (4, 50))]
        scenario = load_alibaba_pts(_write("gap_2s.csv", "\n".join(lines)))
        self.assertEqual(scenario.source_meta["interpolated_points"], 1)
        self.assertEqual([round(float(v), 6) for v in scenario.values], [30.0])

    def test_gap_over_two_seconds_rejected(self):
        """相差超过 2× 源间隔才判定为长缺口。"""
        stamps = [(0, 10), (1, 20), (2, 30), (3, 40), (7, 80), (8, 90)]
        lines = ["时间,RPS"] + ["%s,%d" % (_stamp(t), v) for t, v in stamps]
        with self.assertRaises(ValueError) as ctx:
            load_alibaba_pts(_write("gap_5s.csv", "\n".join(lines)))
        self.assertIn("长缺口", str(ctx.exception))

    def test_duplicate_time_rejected(self):
        lines = ["时间,RPS", "%s,100" % _stamp(0), "%s,120" % _stamp(0)]
        with self.assertRaises(ValueError) as ctx:
            load_alibaba_pts(_write("dup.csv", "\n".join(lines)))
        self.assertIn("重复", str(ctx.exception))

    def test_negative_value_rejected(self):
        lines = ["时间,RPS", "%s,100" % _stamp(0), "%s,-5" % _stamp(1)]
        with self.assertRaises(ValueError) as ctx:
            load_alibaba_pts(_write("negative.csv", "\n".join(lines)))
        self.assertIn("负数", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
