"""按顺序跑一个「任务序列」（阶段 3 的非平稳实验）。

与单任务运行的区别：序列是一个 run，任务按 split 的 index 顺序执行，非平稳切换点由
``sse.environment.nonstationary`` 决定；每个任务结束后调用 ``policy.end_task(utility)``——
在线臂（``online=True``）据此更新参数（E=1），冻结臂不更新（E=0），两者从同一初始策略出发。
"""

from __future__ import annotations

from typing import Iterable

from sse.agents.runner import run_episode
from sse.config import EnvConfig
from sse.environment.task import EpisodeRecord, Task
from sse.evaluation.metrics import utility
from sse.structure.capability_space import Structure


def run_sequence(policy, tasks: Iterable[Task], structure: Structure, cfg: EnvConfig,
                 seed: int, policy_name: str | None = None) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    for task in tasks:
        record = run_episode(policy, task, structure, cfg, seed, policy_name)
        records.append(record)
        hook = getattr(policy, "end_task", None)
        if hook is not None:
            hook(utility(record, cfg.utility))
    return records
