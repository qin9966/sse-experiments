"""记忆（E=1 的载体之一）。

阶段 1 的 ``E`` 恒为 0：`configs/experiments.yaml` 的 phase2 用 ``record``，
本模块只提供一个可检查的最小实现，供阶段 3/4 使用。

判据（docs/phase0/05-open-questions.md §5）：只要状态跨任务保留并被读取，就属于演化维度。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Memory:
    """任务级键值记忆；键是任务签名，值是成功过的动作序列。"""

    entries: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def signature(self, difficulty: int, cues: tuple[int, ...]) -> str:
        return f"d{difficulty}:" + "".join(str(c) for c in cues)

    def get(self, key: str) -> tuple[str, ...] | None:
        return self.entries.get(key)

    def put(self, key: str, actions: tuple[str, ...]) -> None:
        self.entries[key] = actions

    def __len__(self) -> int:
        return len(self.entries)
