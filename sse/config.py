"""环境配置的加载、校验与哈希。

设计约束（docs/phase0/01-environment-interface.md §7）：代码里**不写**未出现在
``configs/environment.yaml`` 的默认值；所有可调项都从文件读取。

规范 §8 要求实验可追溯到配置，因此 ``EnvConfig.hash`` 是配置规范化 JSON 的 sha256，
任务生成与结果归档都用它做键。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sse.environment.capability import Capability

DEFAULT_ENV_PATH = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"


def stable_seed(*parts: object) -> int:
    """把任意可打印部件映射为 64 位整数种子（跨进程/跨平台确定）。"""
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


@dataclass(frozen=True)
class BudgetSpec:
    """预算向量（五元组），``ticks_cap`` 单独给出（默认 None = 只计量）。"""

    compute_units: int
    module_calls: int
    tool_calls: int
    memory_slots: int
    interactions: int
    ticks_cap: int | None

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return (self.compute_units, self.module_calls, self.tool_calls,
                self.memory_slots, self.interactions)


@dataclass(frozen=True)
class SplitSpec:
    size: int
    seed_base: int


@dataclass(frozen=True)
class NonstationaritySpec:
    mode: str
    switch_every_tasks: int
    drift: str
    difficulty_shift: int
    budget_factor: float = 1.0


@dataclass(frozen=True)
class UtilitySpec:
    lambda_c: float
    lambda_l: float
    lambda_f: float


@dataclass(frozen=True)
class EnvConfig:
    raw: dict[str, Any]
    hash: str
    capabilities: tuple[Capability, ...]
    capability_count: int
    difficulty_levels: tuple[int, ...]
    difficulty_weights: tuple[float, ...]
    chain_base: int
    chain_per_levels: int
    chain_max: int
    cue_accuracy: float
    difficulty_noise: int
    horizon_base: int
    horizon_per_difficulty: int
    feedback: str
    budget: BudgetSpec
    splits: dict[str, SplitSpec]
    nonstationarity: NonstationaritySpec
    utility: UtilitySpec
    observation_mask: tuple[str, ...] = ()
    feedback_shuffle: bool = False
    check_cost: int = 1
    check_accuracy: float = 0.8

    # --- 派生量 ---------------------------------------------------------
    @property
    def kinds(self) -> tuple[str, ...]:
        """全部能力类型（线索向量的长度 = len(kinds)，与启用数量无关）。"""
        return tuple(dict.fromkeys(c.kind for c in self.capabilities))

    @property
    def enabled_capabilities(self) -> tuple[Capability, ...]:
        return self.capabilities[: self.capability_count]

    @property
    def enabled_kinds(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.kind for c in self.enabled_capabilities))

    def chain_length(self, difficulty: int) -> int:
        return min(self.chain_base + (difficulty - 1) // self.chain_per_levels, self.chain_max)

    def horizon(self, difficulty: int) -> int:
        return self.horizon_base + self.horizon_per_difficulty * difficulty

    def p_difficulty(self, difficulty: int) -> float:
        idx = self.difficulty_levels.index(difficulty)
        return self.difficulty_weights[idx]


def _scaled(value: int, scale: float, name: str) -> int:
    """按 ``budget.scale`` 缩放：0 保持 0；非零值取整后必须 ≥ 1。"""
    if value == 0:
        return 0
    scaled = int(round(value * scale))
    if scaled < 1:
        raise ValueError(f"budget.{name} 缩放后为 {scaled}（scale={scale}），必须 ≥ 1")
    return scaled


def load_env_config(path: str | Path | None = None) -> EnvConfig:
    p = Path(path) if path is not None else DEFAULT_ENV_PATH
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p} 顶层必须是映射")
    return _build(raw)


def _build(raw: dict[str, Any]) -> EnvConfig:
    capabilities = tuple(
        Capability(
            name=c["name"],
            kind=c["kind"],
            cost=int(c["cost"]),
            latency_ticks=int(c["latency_ticks"]),
            alpha=float(c["alpha"]),
            gamma=float(c["gamma"]),
            deps=frozenset(c.get("deps") or ()),
            max_calls=int(c["max_calls"]),
        )
        for c in raw["capabilities"]
    )

    budget_raw = raw["budget"]
    scale = float(budget_raw.get("scale", 1.0))
    budget = BudgetSpec(
        compute_units=_scaled(int(budget_raw["compute_units"]), scale, "compute_units"),
        module_calls=_scaled(int(budget_raw["module_calls"]), scale, "module_calls"),
        tool_calls=_scaled(int(budget_raw["tool_calls"]), scale, "tool_calls"),
        memory_slots=_scaled(int(budget_raw["memory_slots"]), scale, "memory_slots"),
        interactions=_scaled(int(budget_raw["interactions"]), scale, "interactions"),
        ticks_cap=budget_raw.get("ticks_cap"),
    )

    tasks = raw["tasks"]
    chain = tasks["chain_length"]
    horizon = tasks["horizon"]
    ns = raw["nonstationarity"]
    utility = raw["utility"]
    structure = raw.get("structure") or {}

    splits = {
        name: SplitSpec(size=int(block["size"]), seed_base=int(block["seed_base"]))
        for name, block in raw["splits"].items()
    }

    # 哈希只覆盖**行为性**字段：meta 是文档（校准说明等），observation 只影响调度器
    # 可见的信息（阶段 3c 的可观测性操纵），两者都不改变任务抽样
    behavioural = {k: v for k, v in raw.items()
                   if k not in ("meta", "observation", "feedback_shuffle")}
    canonical = json.dumps(behavioural, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    cfg_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    cfg = EnvConfig(
        raw=raw,
        hash=cfg_hash,
        capabilities=capabilities,
        capability_count=int(structure.get("capability_count", len(capabilities))),
        difficulty_levels=tuple(int(d) for d in tasks["difficulty_levels"]),
        difficulty_weights=tuple(float(w) for w in tasks["difficulty_weights"]),
        chain_base=int(chain["base"]),
        chain_per_levels=int(chain["per_levels"]),
        chain_max=int(chain["max"]),
        cue_accuracy=float(tasks["cue_accuracy"]),
        difficulty_noise=int(tasks["difficulty_noise"]),
        horizon_base=int(horizon["base"]),
        horizon_per_difficulty=int(horizon["per_difficulty"]),
        feedback=str(tasks["feedback"]),
        budget=budget,
        splits=splits,
        nonstationarity=NonstationaritySpec(
            mode=str(ns["mode"]),
            switch_every_tasks=int(ns["switch_every_tasks"]),
            drift=str(ns["drift"]),
            difficulty_shift=int(ns["difficulty_shift"]),
            budget_factor=float(ns.get("budget_factor", 1.0)),
        ),
        utility=UtilitySpec(
            lambda_c=float(utility["lambda_c"]),
            lambda_l=float(utility["lambda_l"]),
            lambda_f=float(utility["lambda_f"]),
        ),
        observation_mask=tuple(str(x) for x in (raw.get("observation") or {}).get("mask", [])),
        feedback_shuffle=bool(raw.get("feedback_shuffle", False)),
        check_cost=int((raw.get("check") or {}).get("cost", 1)),
        check_accuracy=float((raw.get("check") or {}).get("accuracy", 0.8)),
    )
    _validate(cfg)
    return cfg


def with_nonstationarity(cfg: EnvConfig, spec: NonstationaritySpec, label: str | None = None) -> EnvConfig:
    """返回一个「只改非平稳设置」的新配置（重新计算行为性哈希）。

    用途：阶段 3 的确认性运行要使用**开发阶段未使用过**的漂移模式
    （feedback §五：保留未用于开发的模式），而任务种子由配置哈希派生，
    因此必须构造一个完整的新配置，而不是临时替换对象字段。
    """
    raw = json.loads(json.dumps(cfg.raw))
    raw["nonstationarity"] = {
        "mode": spec.mode,
        "switch_every_tasks": spec.switch_every_tasks,
        "drift": spec.drift,
        "difficulty_shift": spec.difficulty_shift,
        "budget_factor": spec.budget_factor,
    }
    if label:
        raw.setdefault("meta", {})["phase3_variant"] = label
    return _build(raw)


def with_split(cfg: EnvConfig, name: str, size: int, seed_base: int) -> EnvConfig:
    """返回一个「新增一个数据划分」的新配置（重新计算行为性哈希）。

    用途：阶段 3b 需要一批**从未被任何实验使用过**的任务，且三种漂移条件必须共享
    同一批任务（配对）。新增 ``test3`` 后，所有 split 的任务都随之换成新哈希下的版本，
    因此阶段 3b 的 dev/val 也是新的——这是新配置版本，不与阶段 1–3 混用。
    """
    raw = json.loads(json.dumps(cfg.raw))
    raw.setdefault("splits", {})[name] = {"size": int(size), "seed_base": int(seed_base)}
    raw.setdefault("meta", {})["phase3b_split"] = name
    return _build(raw)


def with_observation_mask(cfg: EnvConfig, mask: tuple[str, ...] | list[str],
                          label: str | None = None) -> EnvConfig:
    """返回一个「遮蔽部分观测通道」的新配置（重新计算行为性哈希）。

    用途：阶段 3c 的可观测性操纵。遮蔽只改变调度器**看到**的字段，
    环境真实难度、奖励定义与执行预算都不变（`TaskEnv._observation`）。
    """
    raw = json.loads(json.dumps(cfg.raw))
    raw["observation"] = {"mask": list(mask)}
    if label:
        raw.setdefault("meta", {})["phase3c_mask"] = label
    return _build(raw)


def with_feedback_shuffle(cfg: EnvConfig) -> EnvConfig:
    """返回一个「反馈被打乱」的新配置（任务哈希不变）。

    阶段 3d 的对照：反馈信号仍然存在、边缘分布不变，但与真实结果的关系被切断，
    用来区分「有反馈」与「反馈可学」。
    """
    raw = json.loads(json.dumps(cfg.raw))
    raw["feedback_shuffle"] = True
    return _build(raw)


def with_extra_capability(cfg: EnvConfig) -> EnvConfig:
    """阶段 4 的 S=1：在能力表中新增一个 `verify_strict` 能力（kind=verify）。

    注意：任务链仍由**基础配置**生成（`TaskGenerator(base_cfg)`），因此 S=0/S=1
    共享同一批任务；S=1 只是让调度器多一个可选的、成本更高的 verify 手段。
    """
    raw = json.loads(json.dumps(cfg.raw))
    if any(c.get("name") == "verify_strict" for c in raw["capabilities"]):
        return _build(raw)
    raw["capabilities"] = list(raw["capabilities"]) + [{
        "name": "verify_strict",
        "kind": "verify",
        "cost": 3,
        "latency_ticks": 2,
        "alpha": 2.4,
        "gamma": 0.30,
        "deps": ["reason"],
        "max_calls": 12,
    }]
    raw.setdefault("structure", {})["capability_count"] = len(raw["capabilities"])
    return _build(raw)


def with_capability_count(cfg: EnvConfig, count: int) -> EnvConfig:
    """阶段 4 的 S 变体：只改实际启用的能力数（候选池不变）。"""
    raw = json.loads(json.dumps(cfg.raw))
    raw.setdefault("structure", {})["capability_count"] = int(count)
    return _build(raw)


def _validate(cfg: EnvConfig) -> None:
    if not (0.5 < cfg.cue_accuracy <= 1.0):
        raise ValueError(f"cue_accuracy={cfg.cue_accuracy} 必须在 (0.5, 1.0]")
    if abs(sum(cfg.difficulty_weights) - 1.0) > 1e-6:
        raise ValueError("difficulty_weights 之和必须为 1")
    if not (2 <= cfg.capability_count <= len(cfg.capabilities)):
        raise ValueError("structure.capability_count 越界")
    if cfg.feedback not in {"none", "binary", "full"}:
        raise ValueError(f"未知 feedback 模式: {cfg.feedback}")
    for cap in cfg.capabilities:
        if cap.kind not in cfg.kinds:
            raise ValueError(f"能力 {cap.name} 的 kind 不在能力表中")
        for dep in cap.deps:
            if dep not in cfg.kinds:
                raise ValueError(f"能力 {cap.name} 的依赖 {dep} 不存在")
        if math.isclose(cap.gamma, 0.0):
            raise ValueError(f"能力 {cap.name} 的 gamma 必须非零")
    if cfg.budget.compute_units < max(c.cost for c in cfg.enabled_capabilities):
        raise ValueError("budget.compute_units 小于最贵能力的成本")
