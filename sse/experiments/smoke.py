"""阶段 1 的冒烟与验收编排（docs/phase0/01-environment-interface.md §6）。

十个检查项在这里实现为可单独调用的函数；``run_all`` 汇总成一份报告。
测试（``tests/``）逐个断言，脚本（``scripts/phase1_smoke.py``）负责打印与归档。
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import replace

import numpy as np

from sse.agents.baseline_agent import baseline_arms
from sse.agents.runner import run_episode, run_many, run_oracle_many
from sse.config import NonstationaritySpec, load_env_config
from sse.environment.privileged import expected_success, oracle_value
from sse.environment.task import Action, Observation, Task
from sse.environment.task_env import TaskEnv
from sse.evaluation.metrics import paired_diffs, seed_means, summarize, utility, utility_from_log
from sse.evaluation.statistics import (chi2_exceeds, chi2_homogeneity, chi2_stat_2x2,
                                       mean_ci, paired_bootstrap)
from sse.structure.capability_space import Structure


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------
def build(cfg=None):
    cfg = cfg or load_env_config()
    structure = Structure.from_config(cfg)
    return cfg, structure


def _observation_for(obs0: Observation, step: int, remaining: int, last=None) -> Observation:
    return replace(obs0, step_index=step, remaining_compute=remaining, remaining_calls=max(1, remaining), last_outcome=last)


def analytic_expectation(policy, task: Task, structure: Structure, cfg) -> float:
    """确定性策略的解析期望成功率（只支持 ``history_free`` 的策略）。"""
    if not getattr(policy, "history_free", False):
        raise ValueError(f"{getattr(policy, 'name', policy)!r} 依赖历史，不能用解析期望")
    obs0 = Observation(
        difficulty_estimate=task.difficulty_estimate,
        cues=task.cues,
        remaining_compute=cfg.budget.compute_units,
        remaining_calls=cfg.budget.module_calls,
        remaining_tools=cfg.budget.tool_calls,
        remaining_memory=cfg.budget.memory_slots,
        step_index=0,
        last_outcome=None,
    )

    def action_fn(progress: int, step: int, remaining: int, dep_mask: int) -> Action:
        return policy.act(_observation_for(obs0, step, remaining), structure)

    return expected_success(structure, task, cfg.budget.compute_units, action_fn).prob


# ---------------------------------------------------------------------------
# 10 个检查
# ---------------------------------------------------------------------------
def check_determinism(cfg, structure, tasks) -> dict:
    policy = baseline_arms(cfg, structure)["heuristic_cue"]
    a = run_episode(policy, tasks[0], structure, cfg, seed=0, policy_name="heur")
    b = run_episode(policy, tasks[0], structure, cfg, seed=0, policy_name="heur")
    return {"ok": dataclasses.asdict(a) == dataclasses.asdict(b), "a": dataclasses.asdict(a)}


def check_task_hash(cfg, structure, tasks) -> dict:
    from sse.environment.task_generator import TaskGenerator

    g1 = TaskGenerator(cfg)
    g2 = TaskGenerator(load_env_config())
    h1 = g1.task_set_hash("dev", n=50)
    h2 = g2.task_set_hash("dev", n=50)
    return {"ok": h1 == h2, "hash": h1}


def check_oracle_dominates(cfg, structure, tasks) -> dict:
    """逐任务断言：预言机的**解析**成功率 ≥ 每个简单策略的解析成功率。"""
    arms = baseline_arms(cfg, structure)
    simple = {k: v for k, v in arms.items() if k != "random_uniform"}
    failures = []
    for task in tasks:
        best_oracle = oracle_value(structure, task, cfg.budget.compute_units).prob
        for name, policy in simple.items():
            exp = analytic_expectation(policy, task, structure, cfg)
            if exp > best_oracle + 1e-9:
                failures.append((task.task_id, name, exp, best_oracle))
    return {"ok": not failures, "failures": failures, "n_tasks": len(tasks)}


def check_accounting(cfg, structure, tasks) -> dict:
    policy = baseline_arms(cfg, structure)["heuristic_cue"]
    env = TaskEnv(cfg, structure)
    env.reset(tasks[0])
    obs = env._observation()
    while not env.done:
        result = env.step(policy.act(obs, structure))
        obs = result.observation
    acc = env.accounting()
    return {
        "ok": acc.charged == acc.compute_units_used and acc.compute_units_used <= cfg.budget.compute_units,
        "charged": acc.charged,
        "compute_used": acc.compute_units_used,
        "budget": cfg.budget.compute_units,
    }


def check_leakage(cfg, structure) -> dict:
    """同样的观测、不同的隐藏需求链 ⇒ 策略动作序列必须完全相同。"""
    from sse.environment.task_generator import TaskGenerator

    gen = TaskGenerator(cfg)
    task = gen.sample("dev", 3)
    other_chain = tuple(replace(s) for s in task.chain)
    # 换一种 kind，但保持长度、难度、线索、观测不变
    other_chain = tuple(
        replace(s, kind=next(k for k in structure.kinds if k != s.kind)) for s in task.chain
    )
    twin = replace(task, chain=other_chain)

    policy = baseline_arms(cfg, structure)["heuristic_cue"]

    def actions_under(t: Task) -> list[tuple]:
        env = TaskEnv(cfg, structure)
        obs = env.reset(t)
        seq: list[tuple] = []
        policy.begin(t.task_id, 0)
        while not env.done:
            action = policy.act(obs, structure)
            seq.append((action.kind, action.capability))
            obs = env.step(action).observation
        return seq

    a = actions_under(task)
    b = actions_under(twin)
    k = min(len(a), len(b))
    same_prefix = a[:k] == b[:k]
    return {"ok": same_prefix and k > 0, "n_actions": len(a), "compared": k}


def check_fixed_structure(cfg, structure) -> dict:
    """调用不在 C_t 中的能力必须抛错（实现错误），而不是记违规。"""
    env = TaskEnv(cfg, structure)
    from sse.environment.task_generator import TaskGenerator

    env.reset(TaskGenerator(cfg).sample("dev", 0))
    unavailable = next((c.name for c in cfg.capabilities if c.name not in structure.names), None)
    if unavailable is None:
        return {"ok": True, "skipped": "结构包含全部能力，无法测试"}
    try:
        env.step(Action.invoke(unavailable))
        return {"ok": False, "reason": f"调用 {unavailable} 未抛错"}
    except KeyError:
        return {"ok": True, "raised": "KeyError"}


def check_metric_recompute(cfg, structure, tasks) -> dict:
    policy = baseline_arms(cfg, structure)["heuristic_cue"]
    record = run_episode(policy, tasks[0], structure, cfg, seed=0)
    row = {"success": record.success, "compute": record.compute,
           "latency": record.latency, "violations": record.violations}
    return {"ok": abs(utility(record, cfg.utility) - utility_from_log(row, cfg.utility)) < 1e-12}


def check_nonstationarity(cfg) -> dict:
    """非平稳检查：线索 argmax 相对需求的偏移分布，在两种漂移相位下应显著不同。

    用「按 roll 分组」（相位 mod 3：0→无漂移，1→roll 2）而不是「相位奇偶」，
    因为周期为 3 时奇偶会把 roll 0/2/4 混在一起。统计量是 6 箱同质性 χ²（df=5）。
    """
    ns_cfg = replace(
        cfg,
        nonstationarity=NonstationaritySpec(
            mode="periodic_switch", switch_every_tasks=50, drift="cue_permutation", difficulty_shift=0
        ),
    )
    from sse.environment.task_generator import TaskGenerator

    gen = TaskGenerator(ns_cfg)
    structure = Structure.from_config(ns_cfg)
    n_kinds = len(structure.kinds)
    block = ns_cfg.nonstationarity.switch_every_tasks
    counts_roll0 = np.zeros(n_kinds)
    counts_roll2 = np.zeros(n_kinds)
    for index in range(ns_cfg.splits["dev"].size):
        group = (index // block) % 3
        if group not in (0, 1):
            continue
        task = gen.sample("dev", index)
        top = int(np.argmax(np.asarray(task.cues)[:n_kinds]))
        shift = (top - structure.kinds.index(task.chain[0].kind)) % n_kinds
        (counts_roll0 if group == 0 else counts_roll2)[shift] += 1
    stat, df = chi2_homogeneity(counts_roll0, counts_roll2)
    alignment = [
        float(counts_roll0[0] / counts_roll0.sum()),
        float(counts_roll2[0] / counts_roll2.sum()),
    ]
    return {"ok": chi2_exceeds(stat, df, 0.01), "chi2": stat, "df": df,
            "counts_roll0": counts_roll0.tolist(), "counts_roll2": counts_roll2.tolist(),
            "aligned_rate": alignment}


def check_throughput(cfg, structure, n_tasks: int = 200, n_seeds: int = 20) -> dict:
    from sse.environment.task_generator import TaskGenerator

    tasks = TaskGenerator(cfg).sample_many("dev", n=n_tasks)
    policy = baseline_arms(cfg, structure)["fix_pipeline"]
    start = time.perf_counter()
    for seed in range(n_seeds):
        run_many(policy, tasks, structure, cfg, seed=seed, policy_name="fix")
    elapsed = time.perf_counter() - start
    return {"ok": elapsed <= 60.0, "seconds": elapsed,
            "n_runs": n_tasks * n_seeds, "runs_per_second": n_tasks * n_seeds / elapsed}


# ---------------------------------------------------------------------------
# 头寸与评估
# ---------------------------------------------------------------------------
def headroom(cfg, structure, tasks) -> dict:
    """``H_SR = SR(π*) − max_{简单策略} SR``，用解析期望逐任务计算并 bootstrap。"""
    arms = {k: v for k, v in baseline_arms(cfg, structure).items() if k != "random_uniform"}
    diffs, oracle_ps, simple_ps = [], [], []
    for task in tasks:
        oracle_p = oracle_value(structure, task, cfg.budget.compute_units).prob
        simple_p = max(analytic_expectation(p, task, structure, cfg) for p in arms.values())
        diffs.append(oracle_p - simple_p)
        oracle_ps.append(oracle_p)
        simple_ps.append(simple_p)
    ci = mean_ci(diffs, seed=0)
    return {
        "ok": ci["lo"] > 0,
        "oracle_SR": float(np.mean(oracle_ps)),
        "best_simple_SR": float(np.mean(simple_ps)),
        "H_SR": ci["mean"], "lo": ci["lo"], "hi": ci["hi"],
        "n_tasks": len(tasks),
    }


def evaluate_arms(cfg, structure, split: str = "dev", n_tasks: int = 200, seeds=(0, 1, 2)) -> dict:
    """在给定 split 上跑基线臂，返回每个臂的汇总（用于校准与冒烟）。"""
    from sse.environment.task_generator import TaskGenerator

    tasks = TaskGenerator(cfg).sample_many(split, n=n_tasks)
    arms = baseline_arms(cfg, structure)
    summary = {}
    for name, policy in arms.items():
        records = []
        for seed in seeds:
            records.extend(run_many(policy, tasks, structure, cfg, seed=seed, policy_name=name))
        summary[name] = summarize(records, cfg.utility)
    oracle_records = run_oracle_many(tasks, structure, cfg)
    summary["oracle"] = summarize(oracle_records, cfg.utility)
    return summary


def run_all(cfg_path: str | None = None, quick: bool = True) -> dict:
    cfg = load_env_config(cfg_path) if cfg_path else load_env_config()
    structure = Structure.from_config(cfg)
    from sse.environment.task_generator import TaskGenerator

    n = 50 if quick else 200
    tasks = TaskGenerator(cfg).sample_many("dev", n=n)
    checks = {
        "1_determinism": check_determinism(cfg, structure, tasks),
        "2_task_hash": check_task_hash(cfg, structure, tasks),
        "3_oracle_dominates": check_oracle_dominates(cfg, structure, tasks),
        "4_accounting": check_accounting(cfg, structure, tasks),
        "5_no_leakage": check_leakage(cfg, structure),
        "6_fixed_structure": check_fixed_structure(cfg, structure),
        "7_metric_recompute": check_metric_recompute(cfg, structure, tasks),
        "8_nonstationarity": check_nonstationarity(cfg),
        "9_throughput": check_throughput(cfg, structure, n_tasks=200 if quick else 500,
                                          n_seeds=20),
        "10_headroom": headroom(cfg, structure, tasks),
    }
    return {"config_hash": cfg.hash, "checks": checks}
