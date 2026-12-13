"""SSE 实验代码包（阶段 1：最小合成环境）。

模块边界见 docs/phase0/01-environment-interface.md §2：

- ``sse.environment``：能力、任务、环境、特权评估器
- ``sse.structure``：能力空间（可用集合）
- ``sse.scheduling``：调度策略
- ``sse.evolution``：记忆与更新（阶段 3+ 才真正使用）
- ``sse.agents``：把策略接入环境的薄包装
- ``sse.evaluation``：指标、统计、报告
- ``sse.experiments``：实验编排

阶段 1 只实现到"冒烟可跑 + 十条验收可断言"的程度。
"""

__version__ = "0.1.0"
