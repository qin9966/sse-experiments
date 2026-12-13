"""资源感知启发式（π_budget）：在启发式计划上加预算可行性检查。

与 ``HeuristicPolicy`` 的区别只有两点（其余共享同一套「线索 → 候选 kind」逻辑）：

1. 候选按 ``(cue + min_expected_gain) · prior_p(kind, d̂) / cost`` 排序，而不是只按成本；
2. 执行前检查「这一调用之后是否还留得下 ``reserve``」，留不下就停止（而不是违规）。

``prior`` 必须是离线估计（``val`` 上的经验成功率，或阶段 1 的解析占位）；
未提供时退化为 cue/cost 排序。本类**不读取**能力属性，因此解析期望仍然可比。
"""

from __future__ import annotations

from sse.environment.task import Action, Observation
from sse.scheduling.heuristic import HeuristicPolicy
from sse.structure.capability_space import Structure


class BudgetAwarePolicy(HeuristicPolicy):
    name = "budget_aware_greedy"
    history_free = True
    variant = "budget_aware"

    def __init__(
        self,
        risk_aversion: float = 0.5,
        min_expected_gain: float = 0.15,
        reserve_for_chain_completion: bool = True,
        prior: dict[str, dict[int, float]] | None = None,
    ):
        super().__init__(cue_threshold=0.5, max_caps=2, add_verify_at_difficulty=4)
        self.risk_aversion = float(risk_aversion)
        self.min_expected_gain = float(min_expected_gain)
        self.reserve_for_chain_completion = bool(reserve_for_chain_completion)
        self.prior = prior or {}

    # ------------------------------------------------------------------
    def _prior(self, kind: str, difficulty: int) -> float:
        table = self.prior.get(kind) or {}
        return float(table.get(int(difficulty), 1.0))

    def plan(self, obs: Observation, structure: Structure) -> list[str]:
        kinds = list(structure.kinds)
        cues = obs.cues
        scored = []
        for i, kind in enumerate(kinds):
            cue = cues[i] if i < len(cues) else 0
            cap = structure.by_kind(kind)
            score = (cue + self.min_expected_gain) * self._prior(kind, obs.difficulty_estimate) / cap.cost
            scored.append((score, kind))
        scored.sort(key=lambda p: -p[0])
        chosen = [k for _, k in scored[: self.max_caps]]
        names = [structure.by_kind(k).name for k in chosen]
        if obs.difficulty_estimate >= self.add_verify_at_difficulty and "verify" in kinds:
            verify = structure.by_kind("verify").name
            if verify not in names:
                names.append(verify)
        return names

    # ------------------------------------------------------------------
    def act(self, obs: Observation, structure: Structure) -> Action:
        names = self.plan(obs, structure)
        if not names:
            return Action.stop()
        name = names[obs.step_index % len(names)]
        cost = structure.get(name).cost
        reserve = self.risk_aversion * structure.min_cost() if self.reserve_for_chain_completion else 0.0
        if cost > obs.remaining_compute - reserve:
            return Action.stop()
        return Action.invoke(name)

    def __repr__(self) -> str:
        return (f"BudgetAwarePolicy(risk_aversion={self.risk_aversion}, "
                f"min_expected_gain={self.min_expected_gain})")
