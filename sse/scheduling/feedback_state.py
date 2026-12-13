"""阶段 4 重设计：E = 反馈驱动的任务级「是否插入 verify」决策。

因果顺序固定：
1. 任务开始时读取**此前**累积的 `verify_bias`；
2. 按阈值与资源条件决定是否在计划开头插入一次 verify；
3. 任务结束后才用本任务结果更新 `verify_bias`（不追溯修改当前决策）。

分层计数（供机制验收）：
- `evaluated`：门控检查次数；
- `triggered`：满足阈值与规则；
- `inserted`：成功返回 verify 动作；
- `executed`：env 未拒绝（由 runner 用 violations/refused 近似）；
- `skipped_reason`：bias_below_threshold / capability_unavailable / insufficient_budget。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


@dataclass
class GateCounters:
    evaluated: int = 0
    triggered: int = 0
    inserted: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


class FeedbackState:
    def __init__(self, init: float = 0.5, rate: float = 0.2):
        self.verify_bias = float(init)
        self.rate = float(rate)
        self.trace: list[float] = []

    def update(self, success: bool) -> None:
        target = 0.0 if success else 1.0
        self.verify_bias += self.rate * (target - self.verify_bias)
        self.trace.append(self.verify_bias)


class VerificationPlanner:
    """任务开始时按 `verify_bias` 决定是否插入 verify；E=0 时不会构造此对象。"""

    def __init__(self, state: FeedbackState, threshold: float = 0.6,
                 verify_name: str = "verify"):
        self.state = state
        self.threshold = float(threshold)
        self.verify_name = verify_name
        self.counters = GateCounters()
        self._planned = False
        self._done = False

    def begin(self, task_id: int, seed: int) -> None:
        self._planned = True
        self._done = False

    def pre_action(self, obs: Observation, structure: Structure) -> Action | None:
        """第一次 act 之前调用：返回要插入的 verify 动作，或 None。"""
        if not self._planned or self._done:
            return None
        self.counters.evaluated += 1
        self._done = True
        if self.state.verify_bias <= self.threshold:
            self.counters.skip("bias_below_threshold")
            return None
        self.counters.triggered += 1
        if self.verify_name not in structure.names:
            self.counters.skip("capability_unavailable")
            return None
        cap = structure.get(self.verify_name)
        if obs.remaining_compute < cap.cost + 1:
            self.counters.skip("insufficient_budget")
            return None
        self.counters.inserted += 1
        return Action.invoke(self.verify_name)

    def end_task(self, success: bool) -> None:
        self.state.update(bool(success))


class PlannedPolicy:
    """包住任意策略：在任务第一步前插入 E 的 verify（若触发），其余委托。"""

    def __init__(self, base, planner: VerificationPlanner):
        self.base = base
        self.planner = planner
        self.name = getattr(base, "name", "planned")
        self._pending: Action | None = None

    def begin(self, task_id: int, seed: int) -> None:
        self.planner.begin(task_id, seed)
        self._pending = None
        begin = getattr(self.base, "begin", None)
        if begin is not None:
            begin(task_id, seed)

    def act(self, obs: Observation, structure: Structure) -> Action:
        if self._pending is None:
            self._pending = self.planner.pre_action(obs, structure) or Action.stop()
        if self._pending.kind != "stop":
            action, self._pending = self._pending, Action.stop()
            return action
        return self.base.act(obs, structure)

    def end_task(self, utility: float) -> None:
        self.planner.end_task(utility > 0.0)
        hook = getattr(self.base, "end_task", None)
        if hook is not None:
            hook(utility)
