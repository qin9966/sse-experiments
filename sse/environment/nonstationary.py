"""非平稳调度器：把「任务序号」映射为该任务所处的漂移相位。

阶段 1/3 的三种机制（docs/phase0/01-environment-interface.md §5）：

- ``stationary``：无变化；
- ``periodic_switch``：每 ``switch_every_tasks`` 个任务切换一次相位；
- ``random_switch``：按块随机决定相位（块内相同）。

漂移方式：

- ``cue_permutation``：把线索向量旋转 ``2·phase`` 位 → 线索与真实需求的对应关系改变，
  而所需 kind 的边际分布不变（这正是「必须靠结果反馈重新对齐」的那类漂移）；
- ``difficulty_shift``：奇数相位把难度整体位移 ``difficulty_shift``；
- ``p_threshold_shift``：奇数相位把能力的 logistic 截距整体下调 0.3；
- ``budget_shift``（阶段 3b）：奇数相位的**环境可用预算**乘以 ``budget_factor``（如 0.6），
  用于「资源约束变化」。这是环境侧资源的变化，不是系统自身的执行预算被改动。

``pattern`` 参数允许**同一份配置**下按不同漂移模式生成任务（阶段 3b 的配对设计：
同一 task_id 在三种漂移条件下对应同一批任务，只有漂移变换不同）。
"""

from __future__ import annotations

import numpy as np

from sse.config import EnvConfig, NonstationaritySpec, stable_seed


class PhaseState:
    __slots__ = ("phase", "cue_roll", "difficulty_shift", "alpha_shift", "budget_scale")

    def __init__(self, phase: int, cue_roll: int, difficulty_shift: int, alpha_shift: float,
                 budget_scale: float = 1.0):
        self.phase = phase
        self.cue_roll = cue_roll
        self.difficulty_shift = difficulty_shift
        self.alpha_shift = alpha_shift
        self.budget_scale = budget_scale


def phase_state(cfg: EnvConfig, split: str, index: int,
                pattern: NonstationaritySpec | None = None) -> PhaseState:
    ns = pattern if pattern is not None else cfg.nonstationarity
    if ns.mode == "stationary":
        return PhaseState(0, 0, 0, 0.0, 1.0)

    if ns.mode == "periodic_switch":
        phase = index // ns.switch_every_tasks
    elif ns.mode == "random_switch":
        block = index // ns.switch_every_tasks
        rng = np.random.default_rng(stable_seed(cfg.hash, "ns", split, block))
        # 每个块以 0.5 概率翻转相位；用几何叠加让相位序列不可预测
        flips = rng.integers(0, 2, size=block + 1)
        phase = int(flips.sum() % 2)
    elif ns.mode == "drift":
        phase = index // ns.switch_every_tasks
    else:
        raise ValueError(f"未知非平稳模式: {ns.mode}")

    n_kinds = len(cfg.kinds)
    cue_roll = 0
    difficulty_shift = 0
    alpha_shift = 0.0
    budget_scale = 1.0
    if ns.drift == "cue_permutation":
        cue_roll = (2 * phase) % n_kinds
    elif ns.drift == "difficulty_shift":
        difficulty_shift = ns.difficulty_shift if phase % 2 else 0
    elif ns.drift == "p_threshold_shift":
        alpha_shift = -0.3 if phase % 2 else 0.0
    elif ns.drift == "budget_shift":
        budget_scale = ns.budget_factor if phase % 2 else 1.0
    else:
        raise ValueError(f"未知漂移方式: {ns.drift}")
    return PhaseState(phase, cue_roll, difficulty_shift, alpha_shift, budget_scale)
