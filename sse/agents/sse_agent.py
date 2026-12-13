"""SSE 臂：自适应调度的离线训练（阶段 2 的 Sch=1 / E=0）。"""

from __future__ import annotations

from typing import Iterable

from sse.config import EnvConfig
from sse.environment.task import Task
from sse.evaluation.metrics import utility
from sse.scheduling.adaptive import AdaptivePolicy
from sse.structure.capability_space import Structure


def train_adaptive(
    cfg: EnvConfig,
    structure: Structure,
    tasks: Iterable[Task],
    episodes: int = 300,
    seed: int = 0,
    **params,
) -> AdaptivePolicy:
    """在 ``val`` 任务上做 REINFORCE 训练；返回训练好的策略（评估期冻结）。"""
    from sse.agents.runner import run_episode

    pool = list(tasks)
    if not pool:
        raise ValueError("训练任务为空")
    policy = AdaptivePolicy(seed=seed, **params)
    for ep in range(episodes):
        task = pool[ep % len(pool)]
        record = run_episode(policy, task, structure, cfg, seed=seed,
                             policy_name="adaptive_contextual")
        policy.update(utility(record, cfg.utility))
    return policy
