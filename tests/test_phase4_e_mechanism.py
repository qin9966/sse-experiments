"""E 机制（任务级 verify 插入）的单元测试：阈值、能力可用性、预算、因果顺序。"""

from __future__ import annotations

import unittest

from sse.config import load_env_config
from sse.environment.task import Action, Observation
from sse.scheduling.feedback_state import FeedbackState, VerificationPlanner
from sse.structure.capability_space import Structure


def _obs(compute: int = 12) -> Observation:
    return Observation(difficulty_estimate=3, cues=(1, 0, 1, 0, 1, 0), remaining_compute=compute,
                       remaining_calls=8, remaining_tools=2, remaining_memory=4,
                       step_index=0, last_outcome=None)


class TestPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_env_config()
        cls.structure = Structure.from_config(cfg)

    def test_below_threshold_no_insert(self):
        p = VerificationPlanner(FeedbackState(init=0.2))
        p.begin(0, 0)
        self.assertIsNone(p.pre_action(_obs(), self.structure))
        self.assertEqual(p.counters.skipped.get("bias_below_threshold"), 1)
        self.assertEqual(p.counters.inserted, 0)

    def test_above_threshold_inserts_verify(self):
        p = VerificationPlanner(FeedbackState(init=0.9))
        p.begin(0, 0)
        action = p.pre_action(_obs(), self.structure)
        self.assertIsNotNone(action)
        self.assertEqual(action.kind, "invoke")
        self.assertEqual(p.counters.inserted, 1)

    def test_insufficient_budget_records_reason(self):
        p = VerificationPlanner(FeedbackState(init=0.9))
        p.begin(0, 0)
        self.assertIsNone(p.pre_action(_obs(compute=1), self.structure))
        self.assertEqual(p.counters.skipped.get("insufficient_budget"), 1)

    def test_state_updates_after_task_only(self):
        state = FeedbackState(init=0.5)
        before = state.verify_bias
        p = VerificationPlanner(state)
        p.begin(0, 0)
        p.pre_action(_obs(), self.structure)
        self.assertEqual(state.verify_bias, before, "任务开始前不得更新状态")
        p.end_task(False)
        self.assertGreater(state.verify_bias, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
