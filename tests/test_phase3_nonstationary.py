"""阶段 3 的契约测试：在线/冻结孪生、序列指标、留出漂移模式、预注册结构。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import yaml

from sse.agents.sse_agent import train_adaptive
from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity
from sse.environment.task import EpisodeRecord
from sse.environment.task_generator import TaskGenerator
from sse.evaluation.nonstationary import summarize_sequence
from sse.experiments.sequence import run_sequence
from sse.scheduling.adaptive import AdaptivePolicy
from sse.structure.capability_space import Structure

ROOT = Path(__file__).resolve().parents[1]


class TestFrozenTwin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_env_config()
        cls.structure = Structure.from_config(cls.cfg)
        cls.gen = TaskGenerator(cls.cfg)
        val = cls.gen.sample_many("val", n=40, offset=200)
        cls.initial = train_adaptive(cls.cfg, cls.structure, val, episodes=20, seed=0,
                                     learning_rate=0.1, l2=0.0, max_depth=2)

    def test_clone_starts_from_identical_theta(self):
        a = self.initial.clone(online=True)
        b = self.initial.clone(online=False)
        np.testing.assert_array_equal(a.theta, b.theta)
        np.testing.assert_array_equal(a.theta, self.initial.theta)
        self.assertTrue(a.online)
        self.assertFalse(b.online)

    def test_online_updates_and_frozen_does_not(self):
        tasks = self.gen.sample_many("dev", n=5)
        online = self.initial.clone(online=True)
        frozen = self.initial.clone(online=False)
        before = online.theta.copy()
        run_sequence(online, tasks, self.structure, self.cfg, seed=0, policy_name="online")
        run_sequence(frozen, tasks, self.structure, self.cfg, seed=0, policy_name="frozen")
        self.assertFalse(np.array_equal(online.theta, before))
        np.testing.assert_array_equal(frozen.theta, self.initial.theta)


class TestSequenceMetrics(unittest.TestCase):
    def _records(self, success: list[int]) -> list[EpisodeRecord]:
        return [EpisodeRecord(policy="synthetic", seed=0, split="test", task_id=i,
                              difficulty=1, chain_len=1, success=s, partial=float(s),
                              compute=1, latency=1, steps=1, violations=0,
                              budget_utilization=1 / 12, ticks=1)
                for i, s in enumerate(success)]

    def test_loss_and_recovery(self):
        success: list[int] = []
        for cycle in range(4):
            success.extend([1] * 20)
            if cycle < 3:
                success.extend([0] * 5 + [1] * 15)
        stats = summarize_sequence(self._records(success[:80]), load_env_config().utility,
                                   switch_every=20, ref=10, window=5, eps=0.02,
                                   recovery_window=5, step=5)
        self.assertEqual(stats["n_switches"], 3)
        self.assertGreater(stats["mean_loss"], 0.4)
        self.assertGreater(stats["mean_post"], 0.0)
        self.assertLessEqual(stats["censoring_rate"], 1.0)

    def test_censoring_is_reported(self):
        success = [1] * 20 + [0] * 60
        stats = summarize_sequence(self._records(success), load_env_config().utility,
                                   switch_every=20, ref=10, window=5, eps=0.02,
                                   recovery_window=5, step=5)
        self.assertGreater(stats["censoring_rate"], 0.0)


class TestHeldOutPattern(unittest.TestCase):
    def test_development_and_confirmatory_patterns_differ(self):
        exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
        design = exp["experiments"]["phase3_nonstationary"]["design"]
        dev, conf = design["development_pattern"], design["confirmatory_pattern"]
        self.assertNotEqual(dev["drift"], conf["drift"])
        self.assertNotEqual(dev["switch_every_tasks"], conf["switch_every_tasks"])

    def test_variant_config_has_different_hash(self):
        cfg = load_env_config()
        variant = with_nonstationarity(cfg, NonstationaritySpec("periodic_switch", 40,
                                                                "difficulty_shift", 1), "test")
        self.assertNotEqual(cfg.hash, variant.hash)
        self.assertEqual(variant.nonstationarity.drift, "difficulty_shift")


class TestPhase3Prereg(unittest.TestCase):
    def test_prereg_fields_consistent(self):
        exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
        phase3 = exp["experiments"]["phase3_nonstationary"]
        prereg = phase3["preregistration"]
        contrasts = {c["name"] for c in phase3["contrasts"]}
        self.assertIn(prereg["primary_contrast"], contrasts)
        self.assertEqual(prereg["primary_endpoint"], "mean_J")
        self.assertEqual(phase3["primary_endpoint"], "mean_J")
        self.assertEqual(prereg["n_seeds"], len(prereg["seeds"]))
        self.assertEqual(sum(len(e["outcomes"]) for e in phase3["family"]), 1)
        # 冻结状态必须自洽：冻结则必须有 status/frozen_at/note；未冻结则状态是草案
        if prereg.get("frozen"):
            self.assertEqual(prereg.get("status"), "frozen")
            self.assertTrue(prereg.get("frozen_at"))
            self.assertTrue(prereg.get("freeze_note"))
        else:
            self.assertEqual(prereg.get("status"), "draft_pending_pilot")


class TestAdaptiveOnlineDisclosure(unittest.TestCase):
    def test_online_flag_and_clone_do_not_mutate_source(self):
        policy = AdaptivePolicy(learning_rate=0.1, l2=0.0, max_depth=2, online=True)
        twin = policy.clone(online=False)
        policy.theta[:] = 1.0
        self.assertTrue(np.all(twin.theta == 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
