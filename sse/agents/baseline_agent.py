"""薄包装：把「基线臂」与「SSE 臂」统一成可运行的策略对象。

阶段 1 只做最简版本：基线臂=固定/启发式/资源感知/随机；SSE 臂=自适应（离线训练后在评估期冻结）。
"""

from __future__ import annotations

from sse.config import EnvConfig
from sse.scheduling.adaptive import AdaptivePolicy
from sse.scheduling.budget_aware import BudgetAwarePolicy
from sse.scheduling.fixed import FixedPolicy
from sse.scheduling.heuristic import HeuristicPolicy
from sse.scheduling.random_policy import RandomPolicy
from sse.structure.capability_space import Structure


def baseline_arms(cfg: EnvConfig, structure: Structure) -> dict[str, object]:
    return {
        "fix_pipeline": FixedPolicy(pipeline=["retrieve", "reason", "verify"]),
        "heuristic_cue": HeuristicPolicy(),
        "budget_aware_greedy": BudgetAwarePolicy(),
        "random_uniform": RandomPolicy(),
    }


def sse_arm(seed: int = 0) -> AdaptivePolicy:
    return AdaptivePolicy(seed=seed)
