"""启发式调度（π_heur）：线索阈值规则。

无状态：动作只由 ``(cues, difficulty_estimate, step_index, remaining)`` 决定，
因此可以用解析期望来算期望成功率（见 ``sse.environment.privileged``）。
资源感知变体见 ``sse/scheduling/budget_aware.py``。
"""

from __future__ import annotations

from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


class HeuristicPolicy:
    """取线索最强的 ``max_caps`` 个 kind，按成本升序执行；
    难度估计达到阈值时追加一次 ``verify``；计划按步循环重试，直到预算/时域耗尽。"""

    name = "heuristic_cue"
    history_free = True

    def __init__(
        self,
        cue_threshold: float = 0.5,
        max_caps: int = 2,
        add_verify_at_difficulty: int = 4,
        order: str = "cost_ascending",
    ):
        self.cue_threshold = float(cue_threshold)
        self.max_caps = int(max_caps)
        self.add_verify_at_difficulty = int(add_verify_at_difficulty)
        self.order = order

    # ------------------------------------------------------------------
    def begin(self, task_id: int, seed: int) -> None:
        return None

    def plan(self, obs: Observation, structure: Structure) -> list[str]:
        kinds = list(structure.kinds)
        cues = obs.cues
        # cues 的位置与 cfg.kinds 对齐；structure.kinds 是它的前缀子集（阶段 1 顺序一致）
        pairs = [(kind, cues[i] if i < len(cues) else 0) for i, kind in enumerate(kinds)]
        chosen = [kind for kind, cue in pairs if cue >= self.cue_threshold]
        if not chosen:
            chosen = [kind for kind, _ in sorted(pairs, key=lambda p: -p[1])][:1]
        chosen = chosen[: self.max_caps]
        names = [structure.by_kind(k).name for k in chosen]
        names.sort(key=lambda n: structure.get(n).cost)
        if obs.difficulty_estimate >= self.add_verify_at_difficulty and "verify" in kinds:
            verify_name = structure.by_kind("verify").name
            if verify_name not in names:
                names.append(verify_name)
        return names

    def act(self, obs: Observation, structure: Structure) -> Action:
        names = self.plan(obs, structure)
        if not names:
            return Action.stop()
        candidate = names[obs.step_index % len(names)]
        if structure.get(candidate).cost > obs.remaining_compute:
            return Action.stop()
        # 计划按步循环重试；预算/时域耗尽由环境负责结束
        return Action.invoke(candidate)

    def __repr__(self) -> str:
        return (f"HeuristicPolicy(cue_threshold={self.cue_threshold}, "
                f"max_caps={self.max_caps}, add_verify_at={self.add_verify_at_difficulty})")
