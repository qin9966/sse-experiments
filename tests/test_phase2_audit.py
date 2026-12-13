"""阶段 2 的审计契约测试：把「公平性/一致性」从文档承诺变成会失败的断言。

覆盖 feedback §六 的三项审查中最可自动化的部分：
- 观测字段契约与隐藏信息访问；
- 效用函数可重算；
- 调参网格与预算对齐；
- 预注册结构（主要终点 J、主/限定对照、族大小、种子数）；
- 训练预算等量（主臂 200 episode × 24 = 简单臂 24 × 200）。
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "scripts" / "phase2_audit.py"


def load_audit_module():
    spec = importlib.util.spec_from_file_location("phase2_audit", AUDIT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase2_audit"] = module
    spec.loader.exec_module(module)
    return module


class TestPhase2Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = load_audit_module()
        from sse.config import load_env_config
        from sse.structure.capability_space import Structure

        cls.cfg = load_env_config()
        cls.structure = Structure.from_config(cls.cfg)
        cls.exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
        cls.baselines = yaml.safe_load((ROOT / "configs" / "baselines.yaml").read_text(encoding="utf-8"))

    def test_observation_contract(self):
        result = self.audit.audit_observation_contract()
        self.assertTrue(result["ok"], result)

    def test_no_hidden_access(self):
        result = self.audit.audit_policy_hidden_access()
        self.assertTrue(result["ok"], result["hits"])

    def test_utility_recompute(self):
        result = self.audit.audit_utility_consistency(self.cfg, self.structure)
        self.assertTrue(result["ok"], result)

    def test_tuning_budget_aligned(self):
        result = self.audit.audit_tuning(self.exp, self.baselines)
        self.assertTrue(result["ok"], result)
        self.assertEqual(set(result["products"].values()), {24})

    def test_preregistration_structure(self):
        result = self.audit.audit_preregistration(self.exp)
        self.assertTrue(result["ok"], result["checks"])
        self.assertEqual(result["family_size"], 2)
        self.assertEqual(result["secondary_family_size"], 2)
        # 冻结状态必须自洽；frozen 与否由流程决定，测试只要求一致
        self.assertIn(result["qualifying_criterion"], {"superiority", "delta_min"})

    def test_budget_equality(self):
        result = self.audit.audit_budget_equality(self.cfg, self.structure)
        self.assertTrue(result["ok"], result)

    def test_training_budget_matched(self):
        result = self.audit.audit_training_cost(self.exp, self.baselines)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["tuning_runs_per_simple_arm"], 4800)
        self.assertEqual(result["adaptive_primary_training_runs"], 4800)
        self.assertEqual(result["adaptive_full_training_runs"], 120000)
        self.assertEqual(result["ratio_full_to_primary"], 25.0)
        self.assertTrue(result["equal_to_tuning"])

    def test_adaptive_features_from_observation_only(self):
        result = self.audit.audit_adaptive_features()
        self.assertTrue(result["ok"], result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
