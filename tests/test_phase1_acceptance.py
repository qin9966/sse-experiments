"""阶段 1 验收：docs/phase0/01-environment-interface.md §6 的十条断言。

前九条是硬性验收；第 10 条（头寸）是进入阶段 2 的准入门槛。
"""

from __future__ import annotations

import unittest

from sse.agents.sse_agent import train_adaptive
from sse.config import load_env_config
from sse.environment.task_generator import TaskGenerator
from sse.experiments.smoke import run_all
from sse.structure.capability_space import Structure

HARD_CHECKS = [
    "1_determinism",
    "2_task_hash",
    "3_oracle_dominates",
    "4_accounting",
    "5_no_leakage",
    "6_fixed_structure",
    "7_metric_recompute",
    "8_nonstationarity",
    "9_throughput",
]


class TestAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_all(quick=True)

    def test_hard_checks_pass(self):
        for key in HARD_CHECKS:
            with self.subTest(check=key):
                result = self.report["checks"][key]
                self.assertTrue(result.get("ok"), f"{key} 未通过: {result}")

    def test_headroom_gate(self):
        result = self.report["checks"]["10_headroom"]
        self.assertGreater(result["lo"], 0.0,
                           f"头寸下界 {result['lo']:.3f} ≤ 0：按 SSE_THEORY §8 不得进入阶段 2")
        self.assertGreater(result["H_SR"], 0.0)

    def test_adaptive_training_runs(self):
        cfg = load_env_config()
        structure = Structure.from_config(cfg)
        tasks = TaskGenerator(cfg).sample_many("val", n=20)
        policy = train_adaptive(cfg, structure, tasks, episodes=40, seed=0,
                                learning_rate=0.1, l2=0.0, max_depth=2)
        from sse.scheduling.adaptive import FEATURE_NAMES

        self.assertEqual(policy.theta.size, len(FEATURE_NAMES))
        self.assertAlmostEqual(policy.l2, 0.0, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
