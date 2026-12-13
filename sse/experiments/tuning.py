"""统一的调参协议（阶段 2 的「调参预算」执行器）。

规则（docs/phase0/03 §3.2、02 §2）：

- 每个臂最多 ``n_eval_max`` 个配置，每个配置在 ``val`` 的**同一批** 200 个任务上评估；
- 选择规则预先固定：``val`` 上的平均 ``J`` 最高；平局取更简单的配置（参数少、门槛高）；
- **全部尝试**都要记录（反馈意见要求「记录全部尝试」），不能只留最优。

自适应臂的训练数据与调参评估数据在 ``val`` 内再切开（训练用后 400 个任务、
评估用前 200 个），避免「在评估任务上训练」。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Iterable

from sse.agents.runner import run_many
from sse.agents.sse_agent import train_adaptive
from sse.config import EnvConfig, load_env_config
from sse.environment.task import Task
from sse.evaluation.metrics import summarize
from sse.scheduling.budget_aware import BudgetAwarePolicy
from sse.scheduling.fixed import FixedPolicy
from sse.scheduling.heuristic import HeuristicPolicy
from sse.structure.capability_space import Structure

import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Trial:
    arm: str
    params: dict
    mean_j: float
    sr: float
    mean_c: float
    complexity: float
    extra: dict = field(default_factory=dict)


def _grid_product(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def _complexity(params: dict) -> float:
    """「更简单」的代理：参数个数 + 数值大小（仅用于平局）。"""
    score = float(len(params))
    for value in params.values():
        if isinstance(value, (int, float)):
            score += abs(float(value))
        elif isinstance(value, (list, tuple)):
            score += len(value)
        else:
            score += 2.0 if value == "with_last_outcome" else 1.0
    return score


def load_tuning_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "baselines.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def build_arm(arm_id: str, params: dict, prior: dict | None = None):
    if arm_id == "fix_pipeline":
        return FixedPolicy(pipeline=list(params["pipeline"]), depth=int(params["depth"]))
    if arm_id == "heuristic_cue":
        return HeuristicPolicy(cue_threshold=float(params["cue_threshold"]),
                              add_verify_at_difficulty=int(params["add_verify_at_difficulty"]))
    if arm_id == "budget_aware_greedy":
        return BudgetAwarePolicy(risk_aversion=float(params["risk_aversion"]),
                                 min_expected_gain=float(params["min_expected_gain"]),
                                 prior=prior)
    raise ValueError(f"{arm_id} 不是可网格构建的简单臂")


def tune_simple_arm(
    cfg: EnvConfig,
    structure: Structure,
    arm_id: str,
    grid: dict[str, list],
    val_tasks: list[Task],
    seeds: Iterable[int] = (0, 1),
    prior: dict | None = None,
) -> tuple[dict, list[Trial]]:
    trials: list[Trial] = []
    for params in _grid_product(grid):
        policy = build_arm(arm_id, params, prior)
        records = [r for seed in seeds for r in run_many(policy, val_tasks, structure, cfg, seed, arm_id)]
        stats = summarize(records, cfg.utility)
        trials.append(Trial(arm=arm_id, params=params, mean_j=stats["E_J"], sr=stats["SR"],
                            mean_c=stats["E_C"], complexity=_complexity(params)))
    best = sorted(trials, key=lambda t: (-t.mean_j, t.complexity, repr(t.params)))[0]
    return best.params, trials


def tune_adaptive(
    cfg: EnvConfig,
    structure: Structure,
    grid: dict[str, list],
    eval_tasks: list[Task],
    train_tasks: list[Task],
    episodes: int,
    seeds: Iterable[int] = (0, 1),
) -> tuple[dict, list[Trial], list[Trial]]:
    """返回 (最优参数, 全部尝试, 每个配置的训练记录)。"""
    trials: list[Trial] = []
    for params in _grid_product(grid):
        policy = train_adaptive(cfg, structure, train_tasks, episodes=episodes, seed=0, **params)
        records = [r for seed in seeds for r in run_many(policy, eval_tasks, structure, cfg, seed,
                                                         "adaptive_contextual")]
        stats = summarize(records, cfg.utility)
        trials.append(Trial(arm="adaptive_contextual", params=params, mean_j=stats["E_J"],
                            sr=stats["SR"], mean_c=stats["E_C"], complexity=_complexity(params),
                            extra={"episodes": episodes, "n_train_tasks": len(train_tasks)}))
    best = sorted(trials, key=lambda t: (-t.mean_j, t.complexity, repr(t.params)))[0]
    return best.params, trials, []
