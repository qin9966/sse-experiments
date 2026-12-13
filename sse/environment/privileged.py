"""特权评估器：预言机与「确定性策略的解析期望」。

只有评估器一侧可以使用本模块（docs/phase0/01-environment-interface.md §4.4–§4.5）。
调度策略代码不得 import 本模块；`tests/test_leakage.py` 用行为测试与模块检查双向验证。

实现要点
--------
1. **预言机**用动态规划，状态 ``(progress, 剩余 compute, 已满足依赖的 bitmask)``。
   它**忽略** ``max_calls``；阶段 1 的配置取 ``max_calls = compute_units``，因此这个放宽
   不生效，DP 给出精确最优（见 docs/phase0/01 §4.4）。
2. **确定性策略的解析期望**：给定 ``action_fn(progress, step, remaining, dep_mask)``，
   用同一 DP 递推算「该策略的期望成功率」。它不含抽样误差，因此可以用它断言
   「预言机 ≥ 任一简单策略」，而不受随机波动影响。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from sse.environment.task import Action, Task
from sse.structure.capability_space import Structure


@dataclass(frozen=True)
class Value:
    prob: float      # 完成整条链的概率
    cost: float      # 期望 compute 消耗

    def better_than(self, other: "Value") -> bool:
        if self.prob != other.prob:
            return self.prob > other.prob
        return self.cost < other.cost


class _Model:
    """一个任务的 DP 静态信息。"""

    def __init__(self, structure: Structure, task: Task):
        self.task = task
        self.caps = structure.capabilities
        self.kinds = [c.kind for c in self.caps]
        self.k = task.chain_len

    def sub_prob(self, cap_index: int, progress: int, dep_mask: int) -> float:
        cap = self.caps[cap_index]
        sub = self.task.chain[progress]
        if cap.kind != sub.kind:
            return 0.0
        need = 0
        for dep in cap.deps:
            if dep not in self.kinds:
                return 0.0
            need |= 1 << self.kinds.index(dep)
        if dep_mask & need != need:
            return 0.0
        return cap.p_success(sub.difficulty, self.task.alpha_shift)

    def next_mask(self, cap_index: int, dep_mask: int) -> int:
        kind_index = self.kinds.index(self.caps[cap_index].kind)
        return dep_mask | (1 << kind_index)


def _optimal_value_fn(structure: Structure, task: Task):
    model = _Model(structure, task)

    @lru_cache(maxsize=None)
    def value(progress: int, remaining: int, dep_mask: int) -> Value:
        if progress >= model.k:
            return Value(1.0, 0.0)
        best = Value(0.0, 0.0)  # STOP
        for i, cap in enumerate(model.caps):
            if cap.cost > remaining:
                continue
            p = model.sub_prob(i, progress, dep_mask)
            if p > 0.0:
                nxt = model.next_mask(i, dep_mask)
                succ = value(progress + 1, remaining - cap.cost, nxt)
                fail = value(progress, remaining - cap.cost, dep_mask)
                candidate = Value(p * succ.prob + (1 - p) * fail.prob,
                                  cap.cost + p * succ.cost + (1 - p) * fail.cost)
            else:
                fail = value(progress, remaining - cap.cost, dep_mask)
                candidate = Value(fail.prob, cap.cost + fail.cost)
            if candidate.better_than(best):
                best = candidate
        return best

    return model, value


def oracle_value(structure: Structure, task: Task, budget_compute: int) -> Value:
    _, value = _optimal_value_fn(structure, task)
    return value(0, budget_compute, 0)


class OraclePolicy:
    """逐步执行的预言机；需要 ``(progress, remaining, dep_mask)`` 特权快照。"""

    name = "oracle"
    privileged = True
    history_free = True

    def __init__(self, structure: Structure, task: Task):
        self._model, self._value = _optimal_value_fn(structure, task)
        self.task = task

    def act(self, progress: int, remaining: int, dep_mask: int) -> Action:
        model = self._model
        if progress >= model.k:
            return Action.stop()
        best = Value(0.0, 0.0)
        best_action = Action.stop()
        for i, cap in enumerate(model.caps):
            if cap.cost > remaining:
                continue
            p = model.sub_prob(i, progress, dep_mask)
            if p > 0.0:
                nxt = model.next_mask(i, dep_mask)
                succ = self._value(progress + 1, remaining - cap.cost, nxt)
                fail = self._value(progress, remaining - cap.cost, dep_mask)
                candidate = Value(p * succ.prob + (1 - p) * fail.prob,
                                  cap.cost + p * succ.cost + (1 - p) * fail.cost)
            else:
                fail = self._value(progress, remaining - cap.cost, dep_mask)
                candidate = Value(fail.prob, cap.cost + fail.cost)
            if candidate.better_than(best):
                best = candidate
                best_action = Action.invoke(cap.name)
        return best_action if best.prob > 0.0 else Action.stop()


def expected_success(
    structure: Structure,
    task: Task,
    budget_compute: int,
    action_fn: Callable[[int, int, int, int], Action],
) -> Value:
    """确定性策略的解析期望：``action_fn(progress, step, remaining, dep_mask) -> Action``。"""
    model = _Model(structure, task)

    @lru_cache(maxsize=None)
    def value(progress: int, step: int, remaining: int, dep_mask: int) -> Value:
        if progress >= model.k:
            return Value(1.0, 0.0)
        if step >= task.horizon:
            return Value(0.0, 0.0)
        action = action_fn(progress, step, remaining, dep_mask)
        if action.kind == "stop":
            return Value(0.0, 0.0)
        cap = structure.get(action.capability or "")
        if cap.cost > remaining:
            return Value(0.0, 0.0)  # 预算不足：实际会被拒绝，这里视为任务结束
        i = model.caps.index(cap)
        p = model.sub_prob(i, progress, dep_mask)
        if p > 0.0:
            nxt = model.next_mask(i, dep_mask)
            succ = value(progress + 1, step + 1, remaining - cap.cost, nxt)
            fail = value(progress, step + 1, remaining - cap.cost, dep_mask)
            return Value(p * succ.prob + (1 - p) * fail.prob,
                         cap.cost + p * succ.cost + (1 - p) * fail.cost)
        fail = value(progress, step + 1, remaining - cap.cost, dep_mask)
        return Value(fail.prob, cap.cost + fail.cost)

    return value(0, 0, budget_compute, 0)


def oracle_expected(structure: Structure, task: Task, budget_compute: int) -> Value:
    return oracle_value(structure, task, budget_compute)
