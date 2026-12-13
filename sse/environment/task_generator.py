"""任务生成器（docs/phase0/01-environment-interface.md §5）。

两条硬约束：

1. ``sample(split, index)`` 只依赖 ``(cfg.hash, split, index)``——纯函数、可重放；
2. 公共随机数（CRN）：同一 ``(split, index)`` 在所有策略、所有种子下是同一个任务，
   连子任务的成败抽样（``Task.uniforms``）也属于任务本身。因此跨臂比较是配对的。
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np

from sse.config import EnvConfig, stable_seed
from sse.environment.nonstationary import phase_state
from sse.environment.task import Subtask, Task


class TaskGenerator:
    def __init__(self, cfg: EnvConfig, pattern=None):
        self.cfg = cfg
        self._kinds = cfg.kinds
        self._enabled = cfg.enabled_kinds
        # pattern=None → 用 cfg.nonstationarity（阶段 1/3 的默认行为）；
        # 阶段 3b 传入 pattern 以便在同一份配置下生成不同漂移条件下的同一批任务。
        self.pattern = pattern

    # ------------------------------------------------------------------
    def sample(self, split: str, index: int) -> Task:
        if split not in self.cfg.splits:
            raise KeyError(f"未知 split: {split}")
        spec = self.cfg.splits[split]
        if not (0 <= index < spec.size):
            raise IndexError(f"{split}[{index}] 超出范围 0..{spec.size - 1}")

        seed = stable_seed(self.cfg.hash, split, index, "task")
        rng = np.random.default_rng(seed)
        phase = phase_state(self.cfg, split, index, self.pattern)

        base_d = int(rng.choice(self.cfg.difficulty_levels, p=self.cfg.difficulty_weights))
        difficulty = int(np.clip(base_d + phase.difficulty_shift, 1, 5))

        k = self.cfg.chain_length(difficulty)
        chain: list[Subtask] = []
        so_far: set[str] = set()
        prev: str | None = None
        for _ in range(k):
            # 依赖必须已经作为更早的子任务出现过，否则该子任务在环境语义下不可完成
            allowed = [
                c for c in self.cfg.enabled_capabilities
                if c.kind != prev and c.deps.issubset(so_far)
            ]
            if not allowed:
                break
            cap = allowed[int(rng.integers(0, len(allowed)))]
            chain.append(Subtask(kind=cap.kind, difficulty=difficulty))
            so_far.add(cap.kind)
            prev = cap.kind

        needed = {s.kind for s in chain}
        acc = self.cfg.cue_accuracy
        cues = tuple(
            1 if rng.random() < (acc if kind in needed else 1.0 - acc) else 0
            for kind in self._kinds
        )
        if phase.cue_roll:
            cues = tuple(int(x) for x in np.roll(np.asarray(cues), phase.cue_roll))

        noise = self.cfg.difficulty_noise
        estimate = int(np.clip(difficulty + int(rng.integers(-noise, noise + 1)), 1, 5))
        horizon = self.cfg.horizon(difficulty)

        # 子任务成败抽样：形状 (K, horizon)，按 (progress, attempt) 查表 → 跨臂共享
        uniforms = rng.random((k, horizon))

        return Task(
            task_id=index,
            split=split,
            difficulty=difficulty,
            chain=tuple(chain),
            horizon=horizon,
            cues=cues,
            difficulty_estimate=estimate,
            seed=seed,
            uniforms=uniforms,
            alpha_shift=phase.alpha_shift,
            budget_scale=phase.budget_scale,
        )

    # ------------------------------------------------------------------
    def indices(self, split: str) -> range:
        return range(self.cfg.splits[split].size)

    def sample_many(self, split: str, n: int | None = None, offset: int = 0) -> list[Task]:
        size = self.cfg.splits[split].size
        count = size if n is None else n
        if offset + count > size:
            raise IndexError("offset + n 超出 split 大小")
        return [self.sample(split, i) for i in range(offset, offset + count)]

    def task_set_hash(self, split: str, n: int | None = None, offset: int = 0) -> str:
        """任务集哈希：配置 + split + 范围 → 用于验收第 2 条（配置可追溯）。"""
        tasks = self.sample_many(split, n=n, offset=offset)
        h = hashlib.sha256()
        h.update(self.cfg.hash.encode())
        for t in tasks:
            h.update(repr((t.task_id, t.difficulty, tuple((s.kind, s.difficulty) for s in t.chain),
                           t.cues, t.horizon, t.difficulty_estimate)).encode())
        return h.hexdigest()


def rebuild(cfg: EnvConfig, split: str, index: int) -> Task:
    """从配置重建单个任务（验收第 2 条的辅助函数）。"""
    return TaskGenerator(cfg).sample(split, index)


def with_chain(task: Task, chain: tuple[Subtask, ...]) -> Task:
    """测试辅助：替换需求链（不改 uniforms 的形状时不安全，仅供单元测试）。"""
    if len(chain) > task.uniforms.shape[0]:
        raise ValueError("新链过长，uniforms 形状不匹配")
    return replace(task, chain=chain)
