"""路线 A `check` 原语的机制测试：状态不变、信息区分度、成本记账。"""

from __future__ import annotations

import unittest

from sse.config import load_env_config
from sse.environment.task import Action
from sse.environment.task_env import TaskEnv
from sse.environment.task_generator import TaskGenerator
from sse.structure.capability_space import Structure


class TestCheckPrimitive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_env_config()
        cls.structure = Structure.from_config(cls.cfg)
        cls.gen = TaskGenerator(cls.cfg)

    def _env(self, index: int = 0) -> tuple[TaskEnv, object]:
        task = self.gen.sample("dev", index)
        env = TaskEnv(self.cfg, self.structure)
        env.reset(task)
        return env, task

    def test_progress_unchanged(self):
        env, task = self._env()
        before_progress = env._progress
        before_chain = task.chain
        before_calls = dict(env._calls)
        result = env.step(Action.check())
        self.assertEqual(env._progress, before_progress, "check 不得推进任务进度")
        self.assertEqual(task.chain, before_chain, "check 不得修改任务链")
        self.assertEqual(env._calls, before_calls, "check 不得占用能力调用")
        self.assertIsNotNone(result.observation.check_result)

    def test_information_discrimination(self):
        hits = total = 0
        for index in range(60):
            env, task = self._env(index)
            true_d = task.chain[0].difficulty
            for _ in range(5):
                result = env.step(Action.check())
                total += 1
                hits += int(result.observation.check_result == true_d)
        accuracy = hits / total
        # 配置 accuracy=0.8（可能被噪声稀释一点），显著高于 1/5 的随机水平
        self.assertGreater(accuracy, 0.6, f"check 信息区分度不足: {accuracy:.3f}")
        self.assertLess(accuracy, 1.0, "check 不应是完美的答案泄漏")

    def test_cost_accounting(self):
        env, _ = self._env()
        start = env._budget.compute_units
        charged = 0
        for _ in range(3):
            result = env.step(Action.check())
            charged += result.charged
        self.assertEqual(charged, 3 * self.cfg.check_cost)
        self.assertEqual(env._budget.compute_units, start - charged)
        self.assertEqual(env._checks, 3)

    def test_insufficient_budget_is_recorded(self):
        env, _ = self._env()
        while env._budget.compute_units >= self.cfg.check_cost:
            env.step(Action.check())
        result = env.step(Action.check())
        self.assertEqual(result.charged, 0)
        self.assertEqual(env._last_check_error, "insufficient_budget")
        self.assertEqual(env._violations, 0, "预算不足的 check 不应记为违规")


if __name__ == "__main__":
    unittest.main(verbosity=2)
