"""反馈通道：把一次任务的结果转成可供更新使用的信号。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Feedback:
    success: int
    utility: float
    compute: int
    violations: int

    @property
    def usable(self) -> bool:
        """违规条目仍可记录，但不进入主分析；更新机制可以选择不使用它。"""
        return self.violations == 0
