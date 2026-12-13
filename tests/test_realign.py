"""反馈驱动 cue 映射重新对齐的单元测试。"""

from __future__ import annotations

import unittest

import numpy as np

from sse.scheduling.realign import RealignPolicy, RotationState


class _Base:
    name = "base"

    def __init__(self):
        self.seen = None

    def act(self, obs, structure):
        self.seen = obs.cues
        return None

    def begin(self, tid, seed):
        pass


def _obs(cues):
    from sse.environment.task import Observation
    return Observation(difficulty_estimate=3, cues=tuple(cues), remaining_compute=12,
                       remaining_calls=8, remaining_tools=2, remaining_memory=4,
                       step_index=1, last_outcome=None)


class TestRealign(unittest.TestCase):
    def test_e0_passes_cues_through(self):
        base = _Base()
        pol = RealignPolicy(base, RotationState(7), enabled=False)
        cues = (1, 0, 0, 0, 0, 0, 0)
        pol.act(_obs(cues), structure=None)
        self.assertEqual(base.seen, cues)

    def test_e1_derotates_cues(self):
        base = _Base()
        state = RotationState(7)
        state.r = 2
        pol = RealignPolicy(base, state, enabled=True)
        cues = (0, 0, 1, 0, 0, 0, 0)
        pol.act(_obs(cues), structure=None)
        self.assertEqual(base.seen, tuple(int(x) for x in np.roll(np.asarray(cues), -2)))

    def test_explores_each_hypothesis_once(self):
        state = RotationState(3)
        seen = []
        for _ in range(3):
            seen.append(state.choose())
            state.update(False)
        self.assertEqual(sorted(seen), [0, 1, 2])

    def test_exploit_best_score(self):
        state = RotationState(3)
        for _ in range(3):
            state.choose()
            state.update(state.r == 1)   # 只有 r=1 成功
        # 再跑几次，应稳定选择 r=1
        for _ in range(5):
            self.assertEqual(state.choose(), 1)
            state.update(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
