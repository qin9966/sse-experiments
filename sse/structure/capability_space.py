"""能力空间（结构 S）：当前可用的能力集合与配置面。

阶段 1 的「固定结构」= 从 ``configs/environment.yaml`` 中取前
``structure.capability_count`` 项能力；结构自适应（S=1）在阶段 4 才实现，
本模块只为它保留一个不可变的接口（``Structure``）。
"""

from __future__ import annotations

from dataclasses import dataclass

from sse.config import EnvConfig
from sse.environment.capability import Capability


@dataclass(frozen=True)
class Structure:
    capabilities: tuple[Capability, ...]

    @classmethod
    def from_config(cls, cfg: EnvConfig) -> "Structure":
        return cls(capabilities=cfg.enabled_capabilities)

    @classmethod
    def from_names(cls, all_caps: tuple[Capability, ...], names: tuple[str, ...]) -> "Structure":
        by_name = {c.name: c for c in all_caps}
        return cls(capabilities=tuple(by_name[n] for n in names))

    # ------------------------------------------------------------------
    def get(self, name: str) -> Capability:
        for cap in self.capabilities:
            if cap.name == name:
                return cap
        raise KeyError(f"能力 {name!r} 不在当前结构 C_t 中（实现错误，不是预算违规）")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.capabilities)

    @property
    def kinds(self) -> tuple[str, ...]:
        # 同一 kind 可有多个能力变体（如 reason_quick / reason_deep）；
        # 线索向量与列联表按 kind 去重，动作/选择按 name。
        return tuple(dict.fromkeys(c.kind for c in self.capabilities))

    def by_kind(self, kind: str) -> Capability:
        for cap in self.capabilities:
            if cap.kind == kind:
                return cap
        raise KeyError(f"结构中没有 kind={kind!r} 的能力")

    def min_cost(self) -> int:
        return min(c.cost for c in self.capabilities)
