"""状态更新算子（E）：阶段 1 只实现 ``E_record``（记录但不改变未来行为）。

四种档次的定义见 SSE_THEORY §12。阶段 1 的 ``E=0`` 对应 ``E_record``：
日志写入，但动作分布不变。真正的 ``E_memory`` / ``E_param`` 在阶段 3/4 实现。
"""

from __future__ import annotations

from sse.evolution.feedback import Feedback


class Updater:
    """基类；``applies`` 为 False 时，本类不改变任何行为（E_record）。"""

    applies = False

    def update(self, feedback: Feedback) -> None:  # pragma: no cover - 阶段 1 不使用
        raise NotImplementedError("E_record 不更新参数")


class ParameterUpdater(Updater):
    """占位：阶段 4 的 E=1 会在这里更新策略参数。"""

    applies = True
