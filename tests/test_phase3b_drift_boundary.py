"""阶段 3b 的契约测试：漂移类型、预算漂移、任务配对、预注册结构。"""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from sse.config import NonstationaritySpec, load_env_config, with_observation_mask, with_split
from sse.environment.task_generator import TaskGenerator
from sse.environment.task_env import TaskEnv
from sse.structure.capability_space import Structure

ROOT = Path(__file__).resolve().parents[1]


def _pattern(drift: str, **kwargs) -> NonstationaritySpec:
    base = dict(mode="periodic_switch", switch_every_tasks=40, drift=drift,
                difficulty_shift=kwargs.pop("difficulty_shift", 0),
                budget_factor=kwargs.pop("budget_factor", 1.0))
    return NonstationaritySpec(**base)


class TestPhase3bDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_env_config()
        cls.cfg = with_split(cls.base, "test3", 500, 440000)
        cls.structure = Structure.from_config(cls.cfg)
        cls.cue = _pattern("cue_permutation")
        cls.diff = _pattern("difficulty_shift", difficulty_shift=1)
        cls.budget = _pattern("budget_shift", budget_factor=0.5)

    def test_new_split_is_paired(self):
        """cue/budget 漂移不改变需求链（同一 task_id 是同一任务）。"""
        gen_base = TaskGenerator(self.cfg)
        gen_cue = TaskGenerator(self.cfg, pattern=self.cue)
        gen_budget = TaskGenerator(self.cfg, pattern=self.budget)
        for index in (0, 7, 41, 99, 250):
            t0, tc, tb = gen_base.sample("test3", index), gen_cue.sample("test3", index), gen_budget.sample("test3", index)
            self.assertEqual([s.kind for s in t0.chain], [s.kind for s in tc.chain])
            self.assertEqual([s.kind for s in t0.chain], [s.kind for s in tb.chain])
            self.assertEqual(t0.difficulty, tc.difficulty)
            self.assertEqual(tc.budget_scale, 1.0)

    def test_difficulty_pattern_changes_difficulty(self):
        gen = TaskGenerator(self.cfg, pattern=self.diff)
        base = TaskGenerator(self.cfg)
        changed = 0
        for index in range(40, 80):   # 相位 1：奇数相位才施加难度位移
            a, b = base.sample("test3", index), gen.sample("test3", index)
            if b.chain[0].difficulty > a.chain[0].difficulty or b.difficulty > a.difficulty:
                changed += 1
        self.assertGreater(changed, 0, "difficulty_shift 应至少改变部分任务的难度")

    def test_budget_shift_scales_environment_budget(self):
        gen = TaskGenerator(self.cfg, pattern=self.budget)
        task_odd = gen.sample("test3", 45)     # 相位 1（>40）
        task_even = gen.sample("test3", 45 - 40)  # 相位 0
        self.assertAlmostEqual(task_odd.budget_scale, 0.5)
        self.assertAlmostEqual(task_even.budget_scale, 1.0)
        env = TaskEnv(self.cfg, self.structure)
        obs = env.reset(task_odd)
        self.assertEqual(obs.remaining_compute, round(self.cfg.budget.compute_units * 0.5))
        obs2 = TaskEnv(self.cfg, self.structure).reset(task_even)
        self.assertEqual(obs2.remaining_compute, self.cfg.budget.compute_units)

    def test_new_split_changes_hash(self):
        self.assertNotEqual(self.base.hash, self.cfg.hash)
        self.assertIn("test3", self.cfg.splits)

    def test_patterns_do_not_mutate_config(self):
        self.assertEqual(self.cfg.nonstationarity.drift, "cue_permutation")
        self.assertEqual(self.cfg.nonstationarity.mode, "stationary")


class TestPhase3bPrereg(unittest.TestCase):
    def test_prereg_fields(self):
        exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
        block = exp["experiments"]["phase3b_drift_boundary"]
        prereg = block["preregistration"]
        contrasts = {c["name"] for c in block["contrasts"]}
        self.assertEqual(set(prereg["primary_contrasts"]) - contrasts, set())
        self.assertEqual(prereg["n_seeds"], len(prereg["seeds"]))
        self.assertEqual(sum(len(e["outcomes"]) for e in block["family"]), 2)
        self.assertEqual(block["split"], "test3")
        self.assertIn("test3", block["new_split"]["name"])
        if prereg.get("frozen"):
            self.assertEqual(prereg.get("status"), "frozen")
            self.assertTrue(prereg.get("frozen_at"))
            self.assertTrue(prereg.get("freeze_note"))
        else:
            self.assertEqual(prereg.get("status"), "draft_pending_pilot")


class TestPhase3cObservability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_env_config()
        cls.cfg = with_split(cls.base, "test4", 500, 550000)
        cls.masked = with_observation_mask(cls.cfg, ("cues",))
        cls.structure = Structure.from_config(cls.cfg)

    def test_mask_does_not_change_task_hash(self):
        self.assertEqual(self.cfg.hash, self.masked.hash)
        self.assertEqual(self.masked.observation_mask, ("cues",))

    def test_masked_observation_hides_cues_only(self):
        task = TaskGenerator(self.cfg).sample("test4", 3)
        env_full = TaskEnv(self.cfg, self.structure)
        env_mask = TaskEnv(self.masked, self.structure)
        obs_full = env_full.reset(task)
        obs_mask = env_mask.reset(task)
        self.assertEqual(obs_full.cues, task.cues)
        self.assertEqual(obs_mask.cues, tuple(0 for _ in task.cues))
        self.assertEqual(obs_full.difficulty_estimate, obs_mask.difficulty_estimate)
        self.assertEqual(obs_full.remaining_compute, obs_mask.remaining_compute)

    def test_phase3c_prereg(self):
        exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
        block = exp["experiments"]["phase3c_observability"]
        prereg = block["preregistration"]
        contrasts = {c["name"] for c in block["contrasts"]}
        self.assertEqual(set(prereg["primary_contrasts"]) - contrasts, set())
        self.assertEqual(prereg["n_seeds"], len(prereg["seeds"]))
        self.assertEqual(block["split"], "test4")
        if prereg.get("frozen"):
            self.assertEqual(prereg.get("status"), "frozen")
            self.assertTrue(prereg.get("freeze_note"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
