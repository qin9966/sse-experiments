"""E 机制实验：反馈驱动的 cue→能力映射重新对齐（EMA 版）。

环境事实：cue 语义漂移 = cue 向量旋转 2 位。E=1 维护「旋转假设」的成功率估计
（每个假设一个指数滑动平均），每任务按估计选一个假设；任务结束后用结果更新它。
E=0 固定 r=0。

相比首版（失败就 +1）的区别：更新的是**假设的评分**，而不是盲目切换，
因此不会因为无关失败（难度、预算）而漂走。
"""

from __future__ import annotations

import numpy as np

from sse.environment.task import Action, Observation
from sse.structure.capability_space import Structure


class RotationState:
    def __init__(self, n_kinds: int, rate: float = 0.3):
        self.n_kinds = int(n_kinds)
        self.rate = float(rate)
        self.scores = [0.5] * self.n_kinds
        self.tried = [0] * self.n_kinds
        self.r = 0
        self.log: list[dict] = []

    def choose(self) -> int:
        # 先保证每个假设至少试一次，之后取评分最高者
        for i, count in enumerate(self.tried):
            if count == 0:
                self.r = i
                return i
        self.r = int(np.argmax(self.scores))
        return self.r

    def update(self, success: bool) -> None:
        r = self.r
        self.scores[r] += self.rate * ((1.0 if success else 0.0) - self.scores[r])
        self.tried[r] += 1
        self.log.append({"r": r, "success": success, "score": self.scores[r]})


class RealignPolicy:
    def __init__(self, base, state: RotationState, enabled: bool = True):
        self.base = base
        self.state = state
        self.enabled = enabled
        self.name = getattr(base, "name", "realign")

    def begin(self, tid: int, seed: int) -> None:
        if self.enabled:
            self.state.choose()
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs: Observation, structure: Structure) -> Action:
        r = self.state.r if self.enabled else 0
        if r == 0:
            return self.base.act(obs, structure)
        cues = tuple(int(x) for x in np.roll(np.asarray(obs.cues), -r))
        shifted = Observation(
            difficulty_estimate=obs.difficulty_estimate, cues=cues,
            remaining_compute=obs.remaining_compute, remaining_calls=obs.remaining_calls,
            remaining_tools=obs.remaining_tools, remaining_memory=obs.remaining_memory,
            step_index=obs.step_index, last_outcome=obs.last_outcome,
            verify_available=obs.verify_available, check_result=obs.check_result,
        )
        return self.base.act(shifted, structure)

    def end_task(self, success: bool) -> None:
        if self.enabled:
            self.state.update(success)
        hook = getattr(self.base, "end_task", None)
        if hook is not None:
            hook(success)


class PhaseRealignPolicy:
    """相位分段版：每个 block 的前 len(order) 个任务按固定顺序探测旋转假设，
    用这几个任务的成功率选 r，其余任务利用；相位切换时重置统计。"""

    def __init__(self, base, order=(0, 1, 2, 3, 4), block: int = 40, enabled: bool = True):
        self.base = base
        self.order = tuple(order)
        self.block = int(block)
        self.enabled = enabled
        self.name = getattr(base, "name", "phase_realign")
        self.phase: int | None = None
        self.counts: dict[int, list[int]] = {}
        self.r = 0
        self.probing = False

    def begin(self, tid: int, seed: int) -> None:
        pos = tid % self.block
        phase = tid // self.block
        if phase != self.phase:
            self.phase = phase
            self.counts = {}
        if not self.enabled:
            self.r = 0
            self.probing = False
        elif pos < len(self.order):
            self.r = self.order[pos]
            self.probing = True
        else:
            self.probing = False
            if self.counts:
                self.r = max(self.counts, key=lambda k: (self.counts[k][0] / max(1, self.counts[k][1]), -k))
            else:
                self.r = 0
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs: Observation, structure: Structure) -> Action:
        r = self.r if self.enabled else 0
        if r == 0:
            return self.base.act(obs, structure)
        cues = tuple(int(x) for x in np.roll(np.asarray(obs.cues), -r))
        shifted = Observation(
            difficulty_estimate=obs.difficulty_estimate, cues=cues,
            remaining_compute=obs.remaining_compute, remaining_calls=obs.remaining_calls,
            remaining_tools=obs.remaining_tools, remaining_memory=obs.remaining_memory,
            step_index=obs.step_index, last_outcome=obs.last_outcome,
            verify_available=obs.verify_available, check_result=obs.check_result,
        )
        return self.base.act(shifted, structure)

    def end_task(self, success: bool) -> None:
        if self.enabled and self.probing:
            slot = self.counts.setdefault(self.r, [0, 0])
            slot[0] += int(success)
            slot[1] += 1
        hook = getattr(self.base, "end_task", None)
        if hook is not None:
            hook(success)
