"""把一个策略跑进环境，产出 ``EpisodeRecord``。

- 策略只拿到 ``Observation`` 与 ``Structure``；
- 预言机走单独的函数 ``run_oracle``，它需要 ``env.snapshot()``（特权信息），
  因此**不在**通用运行路径里，避免策略代码顺手拿到快照。
"""

from __future__ import annotations

from typing import Iterable, Protocol

from sse.config import EnvConfig
from sse.environment.privileged import OraclePolicy
from sse.environment.task import EpisodeRecord, Task
from sse.environment.task_env import TaskEnv
from sse.structure.capability_space import Structure


class _PolicyLike(Protocol):
    name: str

    def begin(self, task_id: int, seed: int) -> None: ...

    def act(self, obs, structure): ...


def run_episode(
    policy: _PolicyLike,
    task: Task,
    structure: Structure,
    cfg: EnvConfig,
    seed: int,
    policy_name: str | None = None,
) -> EpisodeRecord:
    env = TaskEnv(cfg, structure)
    obs = env.reset(task)
    begin = getattr(policy, "begin", None)
    if begin is not None:
        begin(task.task_id, seed)
    while not env.done:
        action = policy.act(obs, structure)
        result = env.step(action)
        obs = result.observation
    acc = env.accounting()
    return EpisodeRecord(
        policy=policy_name or policy.name,
        seed=seed,
        split=task.split,
        task_id=task.task_id,
        difficulty=task.difficulty,
        chain_len=task.chain_len,
        success=env.success,
        partial=env.partial,
        compute=acc.compute_units_used,
        latency=acc.ticks,
        steps=acc.steps,
        violations=acc.violations,
        budget_utilization=env.budget_utilization,
        ticks=acc.ticks,
    )


def run_oracle(task: Task, structure: Structure, cfg: EnvConfig, seed: int = 0) -> EpisodeRecord:
    """预言机运行：只用于头寸、遗憾与验收断言。"""
    env = TaskEnv(cfg, structure)
    env.reset(task)
    policy = OraclePolicy(structure, task)
    while not env.done:
        snap = env.snapshot()
        action = policy.act(snap.progress, snap.remaining_compute, snap.dep_mask)
        env.step(action)
    acc = env.accounting()
    return EpisodeRecord(
        policy="oracle",
        seed=seed,
        split=task.split,
        task_id=task.task_id,
        difficulty=task.difficulty,
        chain_len=task.chain_len,
        success=env.success,
        partial=env.partial,
        compute=acc.compute_units_used,
        latency=acc.ticks,
        steps=acc.steps,
        violations=acc.violations,
        budget_utilization=env.budget_utilization,
        ticks=acc.ticks,
    )


def run_many(
    policy: _PolicyLike,
    tasks: Iterable[Task],
    structure: Structure,
    cfg: EnvConfig,
    seed: int,
    policy_name: str | None = None,
) -> list[EpisodeRecord]:
    return [run_episode(policy, t, structure, cfg, seed, policy_name) for t in tasks]


def run_oracle_many(tasks: Iterable[Task], structure: Structure, cfg: EnvConfig) -> list[EpisodeRecord]:
    return [run_oracle(t, structure, cfg) for t in tasks]
