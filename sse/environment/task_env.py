"""任务环境（docs/phase0/01-environment-interface.md §4）。

只暴露三个公开方法：``reset(task)``、``step(action)``、``accounting()``。
隐藏结构（需求链、成败抽样）在 ``Task`` 里，策略拿不到 ``Task``——它只看得到
``Observation``。这是防泄漏的类型层；行为层验收见 ``tests/test_leakage.py``。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sse.config import BudgetSpec, EnvConfig, stable_seed

FEEDBACK_BUFFER = 5
from sse.environment.capability import Capability
from sse.environment.task import Action, Observation, StepResult, Task
from sse.structure.capability_space import Structure


@dataclass
class _Budget:
    compute_units: int
    module_calls: int
    tool_calls: int
    memory_slots: int
    interactions: int

    @classmethod
    def from_spec(cls, spec: BudgetSpec) -> "_Budget":
        return cls(*spec.as_tuple())


def _scaled_budget(spec: BudgetSpec, scale: float) -> BudgetSpec:
    """按任务携带的环境预算倍率缩放；0 字段保持 0，非零字段取整后至少 1。"""
    if scale == 1.0:
        return spec

    def one(value: int) -> int:
        if value == 0:
            return 0
        return max(1, int(round(value * scale)))

    compute, calls, tools, memory, interactions = spec.as_tuple()
    return BudgetSpec(one(compute), one(calls), one(tools), one(memory), one(interactions),
                      spec.ticks_cap)


@dataclass
class Accounting:
    compute_units_used: int
    module_calls_used: int
    tool_calls_used: int
    memory_slots_used: int
    interactions_used: int
    charged: int
    ticks: int
    steps: int
    violations: int
    refused_actions: int


@dataclass(frozen=True)
class Snapshot:
    """``(progress, 剩余 compute, 依赖 bitmask)``——只有特权评估器可以使用。"""

    progress: int
    remaining_compute: int
    dep_mask: int


class TaskEnv:
    def __init__(self, cfg: EnvConfig, structure: Structure):
        self.cfg = cfg
        self.structure = structure
        self.feedback = cfg.feedback
        self.task: Task | None = None

    # ------------------------------------------------------------------
    # 生命周期
    def reset(self, task: Task) -> Observation:
        self.task = task
        scaled = _scaled_budget(self.cfg.budget, task.budget_scale)
        self._budget = _Budget.from_spec(scaled)
        self._initial = _Budget.from_spec(scaled)
        self._progress = 0
        self._steps = 0
        self._attempts = [0] * task.chain_len
        self._calls: dict[str, int] = {}
        self._dep_done: set[str] = set()
        self._compute_used = 0
        self._module_calls = 0
        self._tool_calls = 0
        self._memory_slots = 0
        self._charged = 0
        self._ticks = 0
        self._violations = 0
        self._refused = 0
        self._done = False
        self._success = 0
        self._last_outcome: str | None = None
        self._feedback_buffer: list[str] = []
        self._last_check: int | None = None
        self._last_check_error: str | None = None
        self._checks = 0
        self._last_info: dict = {}
        return self._observation()

    # ------------------------------------------------------------------
    def step(self, action: Action) -> StepResult:
        if self.task is None:
            raise RuntimeError("必须先 reset(task)")
        if self._done:
            raise RuntimeError("任务已结束，不能再 step()")
        if action.kind == "check":
            return self._check()
        if action.kind == "stop":
            self._finish(self._progress == self.task.chain_len)
            return self._result(charged=0)
        if action.kind != "invoke":
            raise ValueError(f"未知动作类型: {action.kind!r}")

        cap: Capability = self.structure.get(action.capability or "")
        used = self._calls.get(cap.name, 0)
        if used >= cap.max_calls:
            raise ValueError(f"能力 {cap.name} 超过 max_calls={cap.max_calls}（实现错误）")

        # 预算不足 → 违规（拒绝执行：不扣计量、不推进、不记 ticks）
        if cap.cost > self._budget.compute_units or self._budget.module_calls < 1:
            self._violations += 1
            self._refused += 1
            self._steps += 1
            self._last_outcome = None
            self._feedback_buffer = []
            self._last_info = {"violation": True, "reason": "budget", "capability": cap.name}
            if self._steps >= self.task.horizon:
                self._finish(False)
            return self._result(charged=0)

        self._budget.compute_units -= cap.cost
        self._budget.module_calls -= 1
        self._compute_used += cap.cost
        self._charged += cap.cost
        self._module_calls += 1
        self._ticks += cap.latency_ticks
        if cap.kind == "tool":
            self._budget.tool_calls -= 1
            self._tool_calls += 1
        if cap.kind == "memory":
            self._budget.memory_slots -= 1
            self._memory_slots += 1
        self._calls[cap.name] = used + 1
        self._steps += 1

        success = self._resolve(cap)
        self._last_outcome = "success" if success else "failure"
        if self.cfg.feedback_shuffle:
            # 阶段 3d 的「打乱反馈」：在最近 W=5 个反馈事件中均匀随机抽取一个作为当前反馈。
            # 因果、在线；局部边缘分布与时间结构保持不变；切断的是
            # 「当前行动/状态 → 当前反馈」的对应关系（不保证切断所有长期依赖）。
            self._feedback_buffer.append(self._last_outcome)
            if len(self._feedback_buffer) > FEEDBACK_BUFFER:
                self._feedback_buffer.pop(0)
            rng = np.random.default_rng(
                stable_seed(self.cfg.hash, "fb", self.task.seed, self._steps))
            pick = int(rng.integers(0, len(self._feedback_buffer)))
            self._last_outcome = self._feedback_buffer[pick]
        self._last_info = {"violation": False, "capability": cap.name}
        if self.feedback == "full":
            self._last_info["matched_kind"] = self.task.chain[self._progress].kind

        if self._progress >= self.task.chain_len:
            self._finish(True)
        elif self._steps >= self.task.horizon:
            self._finish(False)
        elif not self._affordable():
            self._finish(False)

        return self._result(charged=cap.cost)

    # ------------------------------------------------------------------
    def _check(self) -> StepResult:
        """路线 A：主动信息获取。不推进任务进度，只消耗计算，返回当前子任务难度的带噪观测。"""
        assert self.task is not None
        cost = int(self.cfg.check_cost)
        if cost > self._budget.compute_units:
            self._last_check_error = "insufficient_budget"
            return self._result(charged=0)
        self._budget.compute_units -= cost
        self._compute_used += cost
        self._charged += cost
        self._checks += 1
        # check 不推进进度、也不消耗回合（horizon）；它只花计算预算
        d = int(self.task.chain[self._progress].difficulty)
        rng = np.random.default_rng(stable_seed(self.cfg.hash, "check", self.task.seed, self._checks))
        if rng.random() < float(self.cfg.check_accuracy):
            value = d
        else:
            candidates = [x for x in range(1, 6) if x != d]
            value = int(candidates[int(rng.integers(0, len(candidates)))])
        self._last_check = value
        self._last_check_error = None
        self._last_outcome = None
        return self._result(charged=cost)

    def _resolve(self, cap: Capability) -> bool:
        idx = self._progress
        sub = self.task.chain[idx]
        if not self._dep_done.issuperset(cap.deps):
            return False
        if cap.kind != sub.kind:
            return False
        p = cap.p_success(sub.difficulty, self.task.alpha_shift)
        attempt = min(self._attempts[idx], self.task.uniforms.shape[1] - 1)
        u = float(self.task.uniforms[idx, attempt])
        self._attempts[idx] += 1
        if u < p:
            self._dep_done.add(cap.kind)
            self._progress += 1
            return True
        return False

    def _affordable(self) -> bool:
        cheapest = self.structure.min_cost()
        return self._budget.compute_units >= cheapest and self._budget.module_calls >= 1

    def _finish(self, success: bool) -> None:
        self._done = True
        self._success = 1 if success else 0

    def _observation(self) -> Observation:
        assert self.task is not None
        mask = self.cfg.observation_mask
        cues = self.task.cues
        if "cues" in mask:
            cues = tuple(0 for _ in cues)
        difficulty_estimate = self.task.difficulty_estimate
        if "difficulty_estimate" in mask:
            # 置为常量 3：不泄露真实难度，也不改变任务目标/预算
            difficulty_estimate = 3
        last_outcome = self._last_outcome if self.feedback in {"binary", "full"} else None
        if "last_outcome" in mask:
            last_outcome = None
        return Observation(
            difficulty_estimate=difficulty_estimate,
            cues=cues,
            remaining_compute=self._budget.compute_units,
            remaining_calls=self._budget.module_calls,
            remaining_tools=self._budget.tool_calls,
            remaining_memory=self._budget.memory_slots,
            step_index=self._steps,
            last_outcome=last_outcome,
            verify_available=(not self._done and self.task.chain[self._progress].kind == "verify"),
            check_result=self._last_check,
        )

    def _result(self, charged: int) -> StepResult:
        assert self.task is not None
        return StepResult(
            observation=self._observation(),
            done=self._done,
            success=self._success,
            partial=self._progress / self.task.chain_len,
            charged=charged,
            info=dict(self._last_info),
        )

    # ------------------------------------------------------------------
    def accounting(self) -> Accounting:
        return Accounting(
            compute_units_used=self._compute_used,
            module_calls_used=self._module_calls,
            tool_calls_used=self._tool_calls,
            memory_slots_used=self._memory_slots,
            interactions_used=0,
            charged=self._charged,
            ticks=self._ticks,
            steps=self._steps,
            violations=self._violations,
            refused_actions=self._refused,
        )

    # ------------------------------------------------------------------
    def snapshot(self) -> Snapshot:
        """特权快照：只给预言机使用。策略代码不得调用（`tests/test_leakage.py` 会检查）。"""
        kinds = [c.kind for c in self.structure.capabilities]
        mask = 0
        for kind in self._dep_done:
            mask |= 1 << kinds.index(kind)
        return Snapshot(progress=self._progress,
                        remaining_compute=self._budget.compute_units,
                        dep_mask=mask)

    # ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self._done

    @property
    def success(self) -> int:
        return self._success

    @property
    def partial(self) -> float:
        assert self.task is not None
        return self._progress / self.task.chain_len

    @property
    def budget_utilization(self) -> float:
        return self._compute_used / self._initial.compute_units if self._initial.compute_units else 0.0
