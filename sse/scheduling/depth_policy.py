"""步骤 2（改进版）：可行动的 E —— `check` 更新 `policy_depth`，
depth 决定对 `reason` 子任务使用**快而弱**（cost 1）还是**慢而强**（cost 3）的能力。

因果链：check 结果 vs 实际结果 → depth 更新 → 下一任务选用的 reason 变体 → 资源与结果。
不再使用「重试」，避免把行动杠杆退化成纯成本。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


@dataclass
class DepthState:
    consistency: float = 0.5
    rate: float = 0.25
    depth: int = 0
    log: list[dict] = field(default_factory=list)

    def update(self, check_result: int | None, success: bool) -> None:
        if check_result is None:
            return
        predicted_hard = check_result >= 4
        actual_fail = not success
        consistent = predicted_hard == actual_fail
        before = self.depth
        self.consistency += self.rate * ((1.0 if consistent else 0.0) - self.consistency)
        self.depth = 2 if self.consistency >= 0.66 else (1 if self.consistency >= 0.40 else 0)
        self.log.append({"consistency": self.consistency, "before": before, "depth": self.depth})


class DepthPolicy:
    """E=1 时任务开头 check；depth 决定 reason 用 quick 还是 deep。"""

    def __init__(self, base, state: DepthState | None = None, check_enabled: bool = False):
        self.base = base
        self.state = state or DepthState()
        self.check_enabled = check_enabled
        self.name = getattr(base, "name", "depth")
        self.checked = False
        self.check_result: int | None = None
        self.quick_uses = 0
        self.deep_uses = 0

    def begin(self, tid: int, seed: int) -> None:
        self.checked, self.check_result = False, None
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs: Observation, structure: Structure) -> Action:
        if self.check_enabled and not self.checked and obs.step_index == 0:
            self.checked = True
            return Action.check()
        if self.checked and self.check_result is None:
            self.check_result = obs.check_result
        action = self.base.act(obs, structure)
        if (self.check_enabled and action.kind == "invoke" and action.capability):
            cap = structure.get(action.capability)
            if cap.kind == "reason":
                # 信息驱动：信任 check 时，按本次结果选深度；否则退回基础 reason。
                # 只在「难」任务上升级为 deep；其余保持基础 reason。
                # （quick 严格劣于 base：省 1 单位成本但成功率低约 9pp，不划算。）
                if self.state.consistency >= 0.6 and self.check_result is not None                         and self.check_result >= 4:
                    name = "reason_deep"
                else:
                    name = "reason"
                if name in structure.names:
                    if name == "reason_deep":
                        self.deep_uses += 1
                    else:
                        self.quick_uses += 1
                    return Action.invoke(name)
        return action

    def end_task(self, success: bool) -> None:
        self.state.update(self.check_result, success)
        hook = getattr(self.base, "end_task", None)
        if hook is not None:
            hook(success)
