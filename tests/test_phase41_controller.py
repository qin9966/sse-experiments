"""阶段 4.1 验证控制器的单元测试：模式、在线匹配无未来信息泄漏、状态更新。"""

from __future__ import annotations

import unittest

from sse.scheduling.verify_controller import VerifyController


class TestController(unittest.TestCase):
    def test_mode_a_never_inserts(self):
        c = VerifyController("A")
        self.assertFalse(any(c.decide(t).insert for t in range(20)))

    def test_mode_b_fixed_rule(self):
        c = VerifyController("B", fixed_every=5)
        self.assertEqual([t for t in range(10) if c.decide(t).insert], [0, 5])

    def test_mode_d_uses_only_past_flags(self):
        # 前 10 个任务的 C 决策为 True，之后未知；D 在 t=3 只能看到前 3 个
        flags = [True] * 10
        c = VerifyController("D", reference_flags=flags)
        d = c.decide(3)
        self.assertEqual(d.target_rate, 1.0)
        # 把未来全部改成 False，不应影响 t=3 之前的决策依据
        flags2 = [True, True, True] + [False] * 7
        c2 = VerifyController("D", reference_flags=flags2, seed=0)
        self.assertEqual(c2.decide(3).target_rate, 1.0)

    def test_mode_d_no_reference_means_no_insert(self):
        c = VerifyController("D", reference_flags=[])
        self.assertFalse(c.decide(0).insert)

    def test_state_updates_only_for_learning_modes(self):
        a, c = VerifyController("A"), VerifyController("C")
        a.observe(False); c.observe(False)
        self.assertEqual(a.verify_bias, 0.5)
        self.assertGreater(c.verify_bias, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
