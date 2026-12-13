"""阶段 4.2：验证后的行动调整（V1a/V1b/V2）的纯决策逻辑与日志记录。

这里只放**不依赖环境**的决策函数，便于单元测试；运行器负责把决策转成 Action。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AdjustLog:
    verify_ok: bool
    branch: str
    action_changed: bool
    detail: dict = field(default_factory=dict)


@dataclass
class AdjustConfig:
    alt_capability: str | None = None      # V1a：替代能力名（必须与原能力 kind 不同）
    skip_steps: tuple[int, ...] = ()       # V1b：成功后允许跳过的步骤下标
    retry_once: bool = True


def decide_adjustment(verify_ok: bool, cfg: AdjustConfig, *,
                      remaining_compute: int, retry_cost: int,
                      steps_left: int) -> AdjustLog:
    """根据验证结果决定是否改变计划；返回可追溯的日志。"""
    if verify_ok:
        skipped = tuple(i for i in cfg.skip_steps if i < steps_left)
        changed = bool(skipped) and remaining_compute > 0
        return AdjustLog(True, "skip_low_value", changed,
                         {"skipped": list(skipped) if changed else []})
    if cfg.alt_capability and cfg.retry_once and remaining_compute >= retry_cost:
        return AdjustLog(False, "retry_alt", True,
                         {"alt_capability": cfg.alt_capability, "retry_cost": retry_cost})
    reasons = []
    if not cfg.alt_capability:
        reasons.append("no_alt_configured")
    if remaining_compute < retry_cost:
        reasons.append("insufficient_budget")
    return AdjustLog(False, "no_change", False, {"reasons": reasons})


@dataclass
class VerifyTrust:
    """V2：跨块保留的调度状态。"""
    value: float = 0.5
    rate: float = 0.2
    log: list[dict] = field(default_factory=list)

    def update(self, verify_ok: bool, block: int) -> None:
        before = self.value
        self.value += self.rate * ((1.0 if verify_ok else 0.0) - self.value)
        self.log.append({"block": block, "before": before, "after": self.value})

    def read(self, *, threshold: float = 0.6) -> dict:
        """下一块读取：返回是否触发验证倾向，并记录读取行为。"""
        return {"trust": self.value, "prefer_verify": self.value >= threshold}
