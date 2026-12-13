"""调度策略的公共接口（docs/phase0/SSE_THEORY §4.3 的五类参照）。

约定
----
- 策略只能看到 ``Observation`` 与 ``Structure``；**看不到** ``Task``（需求链）与成败抽样。
- ``act`` 必须是 ``(obs, structure)`` 的确定性函数，除显式随机策略（``RandomPolicy``、
  ``AdaptivePolicy`` 的采样）外不使用额外状态；后者的随机性由 ``begin(task_id, seed)`` 播种，
  因此同一个 ``(task_id, seed)`` 的轨迹可重放。
- ``history_free=True`` 表示动作只依赖 ``(obs.step_index, obs.remaining_*)`` 等当前可观测量，
  不依赖 ``last_outcome``。只有这类策略能算「解析期望」（``sse.environment.privileged``）。
"""

from __future__ import annotations

from typing import Protocol

from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


class Policy(Protocol):
    name: str
    history_free: bool

    def begin(self, task_id: int, seed: int) -> None: ...

    def act(self, obs: Observation, structure: Structure) -> Action: ...


def available_names(structure: Structure) -> tuple[str, ...]:
    return structure.names


def available_kinds(structure: Structure) -> tuple[str, ...]:
    return structure.kinds


def cost_of(structure: Structure, name: str) -> int:
    return structure.get(name).cost


def kind_of(structure: Structure, name: str) -> str:
    return structure.get(name).kind
