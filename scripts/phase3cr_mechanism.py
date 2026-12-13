#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3c-R：反馈→行为通道的审计与机制验证（dev，不碰确认性划分）。

背景：3c 发现 `difficulty_estimate`/`last_failure` 等「对所有动作都相同」的特征
在 softmax 梯度里精确抵消，权重恒为 0——反馈根本没有进入决策。
本脚本：

1. 打印训练后 θ 中反馈相关特征的权重（修复前为 0，修复后应非零）；
2. 比较「反馈可用」与「遮蔽 last_outcome」两种条件下的在线收益与参数变化；
3. 给出行为改变的度量：同一批观测上，更新前后策略动作分布的 TV 距离。

    C:\\Python313\\python.exe scripts\\phase3cr_mechanism.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_observation_mask, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.nonstationary import sequence_utilities  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.scheduling.adaptive import FEATURE_NAMES, STOP_TOKEN  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def action_dist(policy, obs, structure) -> np.ndarray:
    actions = tuple(structure.names) + (STOP_TOKEN,)
    scores = policy._scores(obs, structure, actions)
    z = np.exp(scores - scores.max())
    return z / z.sum()


def tv_between(policy_a, policy_b, observations, structure) -> float:
    vals = [0.5 * np.abs(action_dist(policy_a, o, structure) - action_dist(policy_b, o, structure)).sum()
            for o in observations]
    return float(np.mean(vals))


def main() -> int:
    base = load_env_config()
    cfg = with_split(base, "test4", 500, 550000)
    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / "results" / "phase2-pilot" / "pilot.json").read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(selected["adaptive_contextual"])
    # 3c-R 的核心修复：阶段 2 调参选中的是 feature_mode="basic"，它把 last_outcome
    # 恒置 0，于是反馈特征永远为 0、梯度恒为 0——反馈通道从未建立。
    params["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=400, offset=200)
    pattern = NonstationaritySpec("periodic_switch", 40, "cue_permutation", 0)
    tasks = TaskGenerator(cfg, pattern=pattern).sample_many("dev", n=400)
    initial = train_adaptive(cfg, structure, val, episodes=200, seed=0, **params)

    out: dict = {"theta": {}, "conditions": {}}
    for name, value in zip(FEATURE_NAMES, initial.theta):
        out["theta"][name] = float(value)

    # 反馈可用 vs 遮蔽 last_outcome（同一批任务、同一初始 θ）
    cfgs = {"feedback": cfg, "no_feedback": with_observation_mask(cfg, ("last_outcome",))}
    observations = []
    env_task = TaskGenerator(cfg, pattern=pattern).sample_many("dev", n=20)
    for task in env_task:
        from sse.environment.task_env import TaskEnv
        env = TaskEnv(cfg, structure)
        observations.append(env.reset(task))

    seeds = list(range(5))
    for cond, ccfg in cfgs.items():
        online = initial.clone(online=True, name="online")
        frozen = initial.clone(online=False, name="frozen")
        diffs = []
        for seed in seeds:
            online = initial.clone(online=True, name="online")
            rec_on = run_sequence(online, tasks, structure, ccfg, seed, policy_name="online")
            rec_fr = run_sequence(frozen, tasks, structure, ccfg, seed, policy_name="frozen")
            diffs.append(float(sequence_utilities(rec_on, ccfg.utility).mean()
                               - sequence_utilities(rec_fr, ccfg.utility).mean()))
        tv = tv_between(initial, online, observations, structure)
        out["conditions"][cond] = {
            "online_minus_frozen": float(np.mean(diffs)),
            "diffs": diffs,
            "tv_between_initial_and_final": tv,
            "theta_change_fail_x_cue": float(online.theta[FEATURE_NAMES.index("fail_x_cue")]
                                             - initial.theta[FEATURE_NAMES.index("fail_x_cue")]),
        }

    path = ROOT / "results" / "phase3cr" / "mechanism.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
