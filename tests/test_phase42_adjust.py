"""阶段 4.2 行动调整的单元测试：V1a 重试、V1b 跳过、预算不足、V2 状态链。"""

from __future__ import annotations

import unittest

from sse.scheduling.action_adjust import AdjustConfig, VerifyTrust, decide_adjustment


class TestAdjustment(unittest.TestCase):
    def test_v1a_retry_when_budget_allows(self):
        log = decide_adjustment(False, AdjustConfig(alt_capability="verify_strict"),
                                remaining_compute=8, retry_cost=3, steps_left=2)
        self.assertTrue(log.action_changed)
        self.assertEqual(log.branch, "retry_alt")
        self.assertEqual(log.detail["alt_capability"], "verify_strict")

    def test_v1a_no_change_when_budget_short(self):
        log = decide_adjustment(False, AdjustConfig(alt_capability="verify_strict"),
                                remaining_compute=1, retry_cost=3, steps_left=2)
        self.assertFalse(log.action_changed)
        self.assertIn("insufficient_budget", log.detail["reasons"])

    def test_v1b_skip_recorded(self):
        log = decide_adjustment(True, AdjustConfig(skip_steps=(1, 3)),
                                remaining_compute=8, retry_cost=3, steps_left=4)
        self.assertTrue(log.action_changed)
        self.assertEqual(log.detail["skipped"], [1, 3])

    def test_v1b_no_skip_beyond_steps(self):
        log = decide_adjustment(True, AdjustConfig(skip_steps=(5,)),
                                remaining_compute=8, retry_cost=3, steps_left=2)
        self.assertFalse(log.action_changed)

    def test_v2_trust_chain(self):
        t = VerifyTrust()
        t.update(True, block=1)
        before = t.value
        self.assertGreater(before, 0.5)
        read = t.read(threshold=0.6)
        self.assertIn("prefer_verify", read)
        self.assertEqual(t.log[0]["before"], 0.5)
        t.update(False, block=2)
        self.assertLess(t.value, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
