"""固定计算路径（π_fix）：与观测无关的常量程序。"""

from __future__ import annotations

from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


class FixedPolicy:
    name = "fix_pipeline"
    history_free = True

    def __init__(self, pipeline: list[str], depth: int = 1, name: str | None = None):
        if not pipeline:
            raise ValueError("pipeline 不能为空")
        self.pipeline = list(pipeline)
        self.depth = int(depth)
        if name:
            self.name = name

    def begin(self, task_id: int, seed: int) -> None:
        return None

    def act(self, obs: Observation, structure: Structure) -> Action:
        idx = obs.step_index
        if idx >= len(self.pipeline) * self.depth:
            return Action.stop()
        candidate = self.pipeline[idx % len(self.pipeline)]
        if candidate not in structure.names:
            return Action.stop()
        if structure.get(candidate).cost > obs.remaining_compute:
            return Action.stop()
        return Action.invoke(candidate)

    def __repr__(self) -> str:
        return f"FixedPolicy(pipeline={self.pipeline}, depth={self.depth})"
