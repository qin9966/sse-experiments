"""阶段 4.1：四种验证插入策略（A 基线 / B 固定规则 / C 反馈驱动 / D 在线匹配）。

D 的匹配只用**过去**信息：第 t 个任务的插入概率 = C 在任务 < t 上的验证率，
因此不会把任务 t 的未来决策泄露给 D。
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class VerifyDecision:
    insert: bool
    reason: str
    target_rate: float | None = None


class VerifyController:
    def __init__(self, mode: str, *, bias_threshold: float = 0.6,
                 fixed_every: int = 5, seed: int = 0,
                 reference_flags: list[bool] | None = None):
        if mode not in {"A", "B", "C", "D", "P", "Q", "R"}:
            raise ValueError(f"未知模式: {mode}")
        self.mode = mode
        self.bias_threshold = bias_threshold
        self.fixed_every = fixed_every
        self._rng = random.Random(seed)
        self.reference_flags = reference_flags or []
        self.verify_bias = 0.5

    # ---- 决策 -------------------------------------------------------
    def decide(self, t: int, bias: float | None = None) -> VerifyDecision:
        b = self.verify_bias if bias is None else bias
        if self.mode == "A":
            return VerifyDecision(False, "baseline")
        if self.mode == "B":
            return VerifyDecision(t % self.fixed_every == 0, "fixed_rule")
        if self.mode == "C":
            return VerifyDecision(b > self.bias_threshold, "bias_threshold")
        # D：只用 C 在 t 之前的决策（严格滞后）
        past = self.reference_flags[:t]
        rate = (sum(past) / len(past)) if past else 0.0
        return VerifyDecision(self._rng.random() < rate, "lagged_match", target_rate=rate)

    def decide_state(self, obs, difficulty_threshold: int = 4, min_compute: int = 8) -> VerifyDecision:
        """C′：任务状态驱动（难度估计 + 剩余预算），不使用结果反馈。"""
        if self.mode not in {"P", "Q", "R"}:
            return VerifyDecision(False, "not_state_mode")
        diff = int(getattr(obs, "difficulty_estimate", 0))
        comp = int(getattr(obs, "remaining_compute", 0))
        if self.mode == "P":      # 高难度才验证
            ok = diff >= difficulty_threshold and comp >= min_compute
        elif self.mode == "Q":    # 低难度低成本确认
            ok = diff <= 3 and comp >= 6
        else:                       # 上次失败且预算充足
            ok = str(getattr(obs, "last_outcome", "")) == "failure" and comp >= 8
        return VerifyDecision(bool(ok), "state_rule")

    def observe(self, success: bool) -> None:
        if self.mode in {"C", "D"}:
            target = 0.0 if success else 1.0
            self.verify_bias += 0.2 * (target - self.verify_bias)
