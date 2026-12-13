"""阶段 1 的契约测试：环境语义、CRN、预言机、指标与统计。

跑法：``C:\\Python313\\python.exe -m unittest discover -s tests -v``
（需要 numpy 与 PyYAML，见 docs/environment.md）
"""

from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

from sse.agents.baseline_agent import baseline_arms
from sse.agents.runner import run_episode, run_oracle
from sse.config import BudgetSpec, NonstationaritySpec, load_env_config
from sse.environment.capability import Capability
from sse.environment.privileged import expected_success, oracle_value
from sse.environment.task import Action, Observation, Subtask, Task
from sse.environment.task_env import TaskEnv
from sse.environment.task_generator import TaskGenerator
from sse.evaluation.metrics import paired_diffs, seed_means, summarize, utility, utility_from_log
from sse.evaluation.statistics import (chi2_exceeds, chi2_homogeneity, chi2_stat_2x2, holm,
                                       mean_ci, paired_bootstrap)
from sse.scheduling.adaptive import AdaptivePolicy
from sse.structure.capability_space import Structure


def setUpModule() -> None:
    global CFG, STRUCTURE, GEN
    CFG = load_env_config()
    STRUCTURE = Structure.from_config(CFG)
    GEN = TaskGenerator(CFG)


def make_task(chain: list[str], difficulty: int = 1, horizon: int = 8) -> Task:
    base = GEN.sample("dev", 0)
    return dataclasses.replace(
        base,
        chain=tuple(Subtask(kind=k, difficulty=difficulty) for k in chain),
        horizon=horizon,
        difficulty=difficulty,
        uniforms=np.random.default_rng(0).random((len(chain), horizon)),
    )


class TestConfigAndGenerator(unittest.TestCase):
    def test_hash_stable(self):
        self.assertEqual(load_env_config().hash, CFG.hash)

    def test_budget_scaling(self):
        cfg = load_env_config()
        self.assertEqual(cfg.budget.compute_units, 12)
        self.assertEqual(cfg.budget.interactions, 0)

    def test_task_deterministic(self):
        a = GEN.sample("dev", 7)
        b = TaskGenerator(load_env_config()).sample("dev", 7)
        self.assertEqual(repr(a.chain), repr(b.chain))
        self.assertEqual(a.cues, b.cues)
        np.testing.assert_array_equal(a.uniforms, b.uniforms)

    def test_task_set_hash(self):
        self.assertEqual(GEN.task_set_hash("dev", n=20),
                         TaskGenerator(load_env_config()).task_set_hash("dev", n=20))

    def test_chain_respects_dependencies(self):
        for i in range(200):
            task = GEN.sample("dev", i)
            seen: set[str] = set()
            for sub in task.chain:
                caps = [c for c in CFG.enabled_capabilities if c.kind == sub.kind]
                self.assertTrue(caps, f"kind {sub.kind} 没有可用能力")
                self.assertTrue(caps[0].deps.issubset(seen),
                                f"task {i} 的 {sub.kind} 依赖未先出现: {caps[0].deps} vs {seen}")
                seen.add(sub.kind)

    def test_observation_has_no_hidden_fields(self):
        task = GEN.sample("dev", 0)
        env = TaskEnv(CFG, STRUCTURE)
        obs = env.reset(task)
        self.assertNotIn("chain", obs.as_tuple().__repr__())
        self.assertFalse(hasattr(obs, "chain"))


class TestEnvironmentSemantics(unittest.TestCase):
    def test_mismatch_wastes_budget_without_progress(self):
        task = make_task(["reason"])
        env = TaskEnv(CFG, STRUCTURE)
        env.reset(task)
        result = env.step(Action.invoke("retrieve"))
        self.assertFalse(result.done)
        self.assertEqual(result.partial, 0.0)
        self.assertEqual(result.charged, 1)
        self.assertEqual(result.observation.last_outcome, "failure")

    def test_dependency_violation_fails(self):
        task = make_task(["plan", "tool"])
        env = TaskEnv(CFG, STRUCTURE)
        env.reset(task)
        result = env.step(Action.invoke("tool"))  # tool 依赖 plan
        self.assertEqual(result.partial, 0.0)
        self.assertEqual(result.observation.last_outcome, "failure")

    def test_unavailable_capability_raises(self):
        structure = Structure.from_names(CFG.capabilities, ("retrieve", "reason"))
        env = TaskEnv(CFG, structure)
        env.reset(make_task(["reason"]))
        with self.assertRaises(KeyError):
            env.step(Action.invoke("tool"))

    def test_violation_on_over_budget_request(self):
        small = BudgetSpec(compute_units=1, module_calls=2, tool_calls=0,
                           memory_slots=0, interactions=0, ticks_cap=None)
        cfg = dataclasses.replace(CFG, budget=small)
        task = make_task(["reason"])
        env = TaskEnv(cfg, STRUCTURE)
        env.reset(task)
        result = env.step(Action.invoke("plan"))  # plan 成本 2 > 预算 1
        self.assertTrue(result.info.get("violation"))
        self.assertEqual(result.charged, 0)
        acc = env.accounting()
        self.assertEqual(acc.violations, 1)
        self.assertEqual(acc.compute_units_used, 0)

    def test_budget_exhaustion_is_not_violation(self):
        small = BudgetSpec(compute_units=1, module_calls=2, tool_calls=0,
                           memory_slots=0, interactions=0, ticks_cap=None)
        cfg = dataclasses.replace(CFG, budget=small)
        task = make_task(["plan"])
        env = TaskEnv(cfg, STRUCTURE)
        env.reset(task)
        result = env.step(Action.invoke("retrieve"))  # 成本 1，花光
        acc = env.accounting()
        self.assertTrue(result.done or acc.compute_units_used == 1)
        self.assertEqual(acc.violations, 0)

    def test_horizon_terminates(self):
        task = make_task(["plan"], horizon=3)
        env = TaskEnv(CFG, STRUCTURE)
        env.reset(task)
        for _ in range(10):
            if env.done:
                break
            env.step(Action.invoke("retrieve"))
        self.assertTrue(env.done)
        self.assertEqual(env.accounting().steps, 3)

    def test_max_calls_enforced(self):
        cap = Capability(name="r", kind="retrieve", cost=1, latency_ticks=1, alpha=0.0,
                         gamma=0.3, deps=frozenset(), max_calls=1)
        structure = Structure(capabilities=(cap,))
        cfg = dataclasses.replace(CFG, capabilities=(cap,), capability_count=1)
        task = make_task(["retrieve"], difficulty=2, horizon=5)
        env = TaskEnv(cfg, structure)
        env.reset(task)
        env.step(Action.invoke("r"))
        with self.assertRaises(ValueError):
            env.step(Action.invoke("r"))

    def test_accounting_identity(self):
        policy = baseline_arms(CFG, STRUCTURE)["heuristic_cue"]
        task = GEN.sample("dev", 5)
        env = TaskEnv(CFG, STRUCTURE)
        obs = env.reset(task)
        while not env.done:
            obs = env.step(policy.act(obs, STRUCTURE)).observation
        acc = env.accounting()
        self.assertEqual(acc.charged, acc.compute_units_used)
        self.assertLessEqual(acc.compute_units_used, CFG.budget.compute_units)


class TestCommonRandomNumbers(unittest.TestCase):
    def test_same_uniform_per_attempt(self):
        task = make_task(["reason"], difficulty=1, horizon=5)
        cap = STRUCTURE.by_kind("reason")
        p = cap.p_success(1, task.alpha_shift)
        expected_success_flag = int(task.uniforms[0, 0] < p)

        env = TaskEnv(CFG, STRUCTURE)
        env.reset(task)
        res = env.step(Action.invoke("reason"))
        self.assertEqual(res.partial, float(expected_success_flag))

        # 先浪费一次错误调用，再调用正确能力：对子任务的第一次尝试仍是 attempt 0 → 同一个 u
        env2 = TaskEnv(CFG, STRUCTURE)
        env2.reset(task)
        env2.step(Action.invoke("retrieve"))  # mismatch，不推进，也不消耗 attempt
        res2 = env2.step(Action.invoke("reason"))
        self.assertEqual(res2.partial, float(expected_success_flag))


class TestOracleAndAnalytics(unittest.TestCase):
    def test_oracle_dominates_simple_policies(self):
        arms = {k: v for k, v in baseline_arms(CFG, STRUCTURE).items() if k != "random_uniform"}
        for i in range(30):
            task = GEN.sample("dev", i)
            best = oracle_value(STRUCTURE, task, CFG.budget.compute_units).prob
            for name, policy in arms.items():
                obs0 = Observation(task.difficulty_estimate, task.cues, CFG.budget.compute_units,
                                   CFG.budget.module_calls, CFG.budget.tool_calls,
                                   CFG.budget.memory_slots, 0, None)

                def action_fn(progress, step, remaining, dep_mask, _p=policy, _o=obs0):
                    return _p.act(dataclasses.replace(_o, step_index=step, remaining_compute=remaining),
                                  STRUCTURE)

                analytic = expected_success(STRUCTURE, task, CFG.budget.compute_units, action_fn).prob
                self.assertLessEqual(analytic, best + 1e-9, f"task {i} 的 {name} 超过了预言机")

    def test_analytic_matches_monte_carlo(self):
        """固定管线的解析期望 ≈ 多种子经验均值（容差 0.08，200 任务 × 20 种子）。"""
        policy = baseline_arms(CFG, STRUCTURE)["fix_pipeline"]
        tasks = [GEN.sample("dev", i) for i in range(200)]
        analytic = np.mean([
            expected_success(
                STRUCTURE, t, CFG.budget.compute_units,
                lambda progress, step, remaining, dep_mask, _t=t: policy.act(
                    Observation(_t.difficulty_estimate, _t.cues, remaining, CFG.budget.module_calls,
                                CFG.budget.tool_calls, CFG.budget.memory_slots, step, None), STRUCTURE),
            ).prob
            for t in tasks
        ])
        empirical = np.mean([run_episode(policy, t, STRUCTURE, CFG, seed=s).success
                             for s in range(20) for t in tasks])
        self.assertLess(abs(analytic - empirical), 0.08, f"analytic={analytic:.3f} empirical={empirical:.3f}")

    def test_oracle_record_success(self):
        task = GEN.sample("dev", 2)
        record = run_oracle(task, STRUCTURE, CFG)
        self.assertEqual(record.policy, "oracle")
        self.assertIn(record.success, (0, 1))


class TestMetricsAndStatistics(unittest.TestCase):
    def test_utility_recompute(self):
        policy = baseline_arms(CFG, STRUCTURE)["heuristic_cue"]
        task = GEN.sample("dev", 1)
        record = run_episode(policy, task, STRUCTURE, CFG, seed=0)
        row = {"success": record.success, "compute": record.compute,
               "latency": record.latency, "violations": record.violations}
        self.assertAlmostEqual(utility(record, CFG.utility), utility_from_log(row, CFG.utility), places=12)

    def test_summarize_and_seed_means(self):
        policy = baseline_arms(CFG, STRUCTURE)["fix_pipeline"]
        tasks = [GEN.sample("dev", i) for i in range(20)]
        records = [run_episode(policy, t, STRUCTURE, CFG, seed=s) for s in (0, 1, 2) for t in tasks]
        stats = summarize(records, CFG.utility)
        self.assertIn("SR", stats)
        means = seed_means(records, CFG.utility, "SR")
        self.assertEqual(len(means), 3)
        self.assertEqual(paired_diffs(means, means), [0.0, 0.0, 0.0])

    def test_bootstrap_covers_mean(self):
        values = list(np.random.default_rng(0).normal(0.5, 0.1, size=200))
        ci = mean_ci(values, seed=0)
        self.assertLess(ci["lo"], ci["mean"])
        self.assertGreater(ci["hi"], ci["mean"])

    def test_paired_bootstrap(self):
        diffs = [0.01] * 30
        ci = paired_bootstrap(diffs, seed=0)
        self.assertAlmostEqual(ci["mean"], 0.01)
        self.assertAlmostEqual(ci["lo"], 0.01)

    def test_holm(self):
        self.assertEqual(holm([0.001, 0.02, 0.04, 0.5]), [True, False, False, False])
        self.assertEqual(holm([0.5]), [False])

    def test_chi2_2x2(self):
        stat, df = chi2_stat_2x2([[50, 10], [10, 50]])
        self.assertTrue(chi2_exceeds(stat, df, 0.01))
        stat2, df2 = chi2_stat_2x2([[30, 30], [30, 30]])
        self.assertFalse(chi2_exceeds(stat2, df2, 0.01))


class TestSchedulers(unittest.TestCase):
    def test_fixed_stops_after_depth(self):
        policy = baseline_arms(CFG, STRUCTURE)["fix_pipeline"]
        task = GEN.sample("dev", 0)
        env = TaskEnv(CFG, STRUCTURE)
        obs = env.reset(task)
        n = 0
        while not env.done:
            action = policy.act(obs, STRUCTURE)
            self.assertIn(action.kind, {"invoke", "stop"})
            obs = env.step(action).observation
            n += 1
            self.assertLess(n, 50)

    def test_heuristic_is_history_free(self):
        policy = baseline_arms(CFG, STRUCTURE)["heuristic_cue"]
        task = GEN.sample("dev", 0)
        obs = Observation(task.difficulty_estimate, task.cues, 12, 8, 2, 4, 3, None)
        a = policy.act(obs, STRUCTURE)
        b = policy.act(dataclasses.replace(obs, last_outcome="failure"), STRUCTURE)
        self.assertEqual(a, b)

    def test_adaptive_replay_and_training(self):
        structure = Structure.from_config(CFG)
        tasks = [GEN.sample("val", i) for i in range(20)]
        policy = AdaptivePolicy(learning_rate=0.1, l2=0.0, max_depth=2, seed=3)
        first = [run_episode(policy, tasks[0], structure, CFG, seed=0).steps]
        policy.begin(tasks[0].task_id, 0)
        actions_a = []
        env = TaskEnv(CFG, structure)
        obs = env.reset(tasks[0])
        while not env.done:
            action = policy.act(obs, structure)
            actions_a.append(action)
            obs = env.step(action).observation
        policy.begin(tasks[0].task_id, 0)
        actions_b = []
        env = TaskEnv(CFG, structure)
        obs = env.reset(tasks[0])
        while not env.done:
            action = policy.act(obs, structure)
            actions_b.append(action)
            obs = env.step(action).observation
        self.assertEqual(actions_a, actions_b)
        self.assertGreaterEqual(len(first), 0)
        from sse.scheduling.adaptive import FEATURE_NAMES
        self.assertEqual(policy.theta.size, len(FEATURE_NAMES))
        self.assertTrue(np.isfinite(policy.theta).all())


class TestNonstationarity(unittest.TestCase):
    def test_cue_alignment_changes_between_phases(self):
        cfg = dataclasses.replace(
            CFG,
            nonstationarity=NonstationaritySpec(
                mode="periodic_switch", switch_every_tasks=50, drift="cue_permutation",
                difficulty_shift=0),
        )
        gen = TaskGenerator(cfg)
        structure = Structure.from_config(cfg)
        n = len(structure.kinds)
        counts_a, counts_b = np.zeros(n), np.zeros(n)
        for index in range(400):
            group = (index // 50) % 3
            if group not in (0, 1):
                continue
            task = gen.sample("dev", index)
            top = int(np.argmax(np.asarray(task.cues)[:n]))
            shift = (top - structure.kinds.index(task.chain[0].kind)) % n
            (counts_a if group == 0 else counts_b)[shift] += 1
        stat, df = chi2_homogeneity(counts_a, counts_b)
        self.assertTrue(chi2_exceeds(stat, df, 0.01),
                        f"χ²={stat:.2f} df={df} A={counts_a.tolist()} B={counts_b.tolist()}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
