"""可行动 E（depth → reason 变体）的单元测试。"""

from __future__ import annotations

import unittest

from sse.config import load_env_config
from sse.environment.task import Action, Observation
from sse.scheduling.depth_policy import DepthPolicy, DepthState
from sse.structure.capability_space import Structure


class _Base:
    name = "base"

    def act(self, obs, structure):
        return Action.invoke("reason")

    def begin(self, tid, seed):
        pass


def _obs(step=1, check=None):
    return Observation(difficulty_estimate=3, cues=(1, 0, 1, 0, 1, 0), remaining_compute=12,
                       remaining_calls=8, remaining_tools=2, remaining_memory=4,
                       step_index=step, last_outcome=None,
                       check_result=check)


class TestDepthMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure = Structure.from_config(load_env_config())

    def test_depth_update(self):
        st = DepthState(consistency=0.5, rate=0.25)
        st.update(5, False)   # 预测难、实际失败 → 一致
        self.assertGreater(st.consistency, 0.5)
        st2 = DepthState(consistency=0.5, rate=0.25)
        st2.update(5, True)   # 预测难、实际成功 → 不一致
        self.assertLess(st2.consistency, 0.5)
        self.assertEqual(st2.depth, 0)

    def test_deep_when_depth_two(self):
        pol = DepthPolicy(_Base(), DepthState(consistency=0.9, depth=2), check_enabled=True)
        pol.begin(0, 0)
        pol.act(_obs(step=0), self.structure)      # check
        pol.check_result = 5
        action = pol.act(_obs(step=1, check=5), self.structure)
        self.assertEqual(action.capability, "reason_deep")
        self.assertEqual(pol.deep_uses, 1)

    def test_quick_when_depth_low(self):
        pol = DepthPolicy(_Base(), DepthState(consistency=0.9, depth=1), check_enabled=True)
        pol.begin(0, 0)
        pol.act(_obs(step=0), self.structure)
        pol.check_result = 3
        action = pol.act(_obs(step=1, check=3), self.structure)
        self.assertEqual(action.capability, "reason")

    def test_e0_keeps_original_capability(self):
        pol = DepthPolicy(_Base(), DepthState(depth=2), check_enabled=False)
        pol.begin(0, 0)
        action = pol.act(_obs(step=0), self.structure)
        self.assertEqual(action.capability, "reason")


if __name__ == "__main__":
    unittest.main(verbosity=2)
