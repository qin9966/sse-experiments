"""能力原语（docs/phase0/01-environment-interface.md §3.1）。"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _logistic(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class Capability:
    name: str
    kind: str
    cost: int
    latency_ticks: int
    alpha: float
    gamma: float
    deps: frozenset[str]
    max_calls: int

    def p_success(self, difficulty: int, alpha_shift: float = 0.0) -> float:
        """``logistic(alpha + alpha_shift - gamma * difficulty)``。

        ``alpha_shift`` 只由「p_threshold_shift」型非平稳注入，默认 0。
        """
        return _logistic(self.alpha + alpha_shift - self.gamma * difficulty)
