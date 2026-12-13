"""任务、观测、动作与结果的数据类（docs/phase0/01-environment-interface.md §3.2–§3.4）。

这些类型是环境与策略之间的**唯一**接口。`Task` 含隐藏需求链，调度器只能看到
`Observation`；审计层（`sse.environment.privileged`）负责证明前者没有被策略读到。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Subtask:
    kind: str
    difficulty: int


@dataclass(frozen=True)
class Task:
    """一个任务实例；`chain` 与 `uniforms` 属于评估器侧信息。"""

    task_id: int
    split: str
    difficulty: int
    chain: tuple[Subtask, ...]
    horizon: int
    cues: tuple[int, ...]
    difficulty_estimate: int
    seed: int
    uniforms: np.ndarray = field(repr=False)   # shape (K, max_attempts) ∈ [0,1)
    alpha_shift: float = 0.0
    budget_scale: float = 1.0    # 环境提供的预算倍率（阶段 3b 的「资源约束变化」）

    @property
    def chain_len(self) -> int:
        return len(self.chain)


@dataclass(frozen=True)
class Observation:
    """调度器可见的全部信息（字段集即「观测通道」，由 docs/phase0/03 §3.1 审计）。"""

    difficulty_estimate: int
    cues: tuple[int, ...]
    remaining_compute: int
    remaining_calls: int
    remaining_tools: int
    remaining_memory: int
    step_index: int
    last_outcome: str | None
    # 路线 B：当前子任务是否为 verify（合法性标志）。
    # 只暴露「能不能验证」，不暴露「该用哪个能力」——后者会泄漏答案（见 docs/h4-diagnostics.md）。
    verify_available: bool = False
    # 路线 A：最近一次 check 的结果（当前子任务难度的带噪观测）；未调用时为 None
    check_result: int | None = None

    def as_tuple(self) -> tuple:
        return (self.difficulty_estimate, self.cues, self.remaining_compute,
                self.remaining_calls, self.remaining_tools, self.remaining_memory,
                self.step_index, self.last_outcome, self.verify_available, self.check_result)


@dataclass(frozen=True)
class Action:
    kind: str                      # "invoke" | "stop"
    capability: str | None = None

    @staticmethod
    def invoke(capability: str) -> "Action":
        return Action(kind="invoke", capability=capability)

    @staticmethod
    def check() -> "Action":
        """路线 A：主动信息获取（不推进任务进度）。"""
        return Action("check")

    @staticmethod
    def stop() -> "Action":
        return Action(kind="stop")


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    done: bool
    success: int
    partial: float
    charged: int
    info: dict


@dataclass
class EpisodeRecord:
    """一次任务运行的完整记录；`J` 由 `sse.evaluation.metrics` 从这些字段重算。"""

    policy: str
    seed: int
    split: str
    task_id: int
    difficulty: int
    chain_len: int
    success: int
    partial: float
    compute: int
    latency: int
    steps: int
    violations: int
    budget_utilization: float
    ticks: int
