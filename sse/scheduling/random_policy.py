"""随机调度（π_rand）：噪声参照系，不进入检验族。"""

from __future__ import annotations

import numpy as np

from sse.config import stable_seed
from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


class RandomPolicy:
    name = "random_uniform"
    history_free = False

    def __init__(self, stop_prob: float = 0.25, max_caps: int = 3):
        self.stop_prob = float(stop_prob)
        self.max_caps = int(max_caps)
        self._rng: np.random.Generator | None = None
        self._used = 0

    def begin(self, task_id: int, seed: int) -> None:
        self._rng = np.random.default_rng(stable_seed("random", seed, task_id))
        self._used = 0

    def act(self, obs: Observation, structure: Structure) -> Action:
        assert self._rng is not None, "必须先 begin(task_id, seed)"
        if self._used >= self.max_caps or self._rng.random() < self.stop_prob:
            return Action.stop()
        names = structure.names
        self._used += 1
        return Action.invoke(str(names[int(self._rng.integers(0, len(names)))]))
