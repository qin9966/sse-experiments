#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H5-C1 开发集诊断（不消耗任何确认集）。

变体：
- D0 基线：θ 在 9 能力结构训练、cue 补齐到 7、结构含克隆（= test16 的设定）
- D1 重训：θ 在 4 能力结构训练（同回合、同 val）
- D2 不补齐：cue 不补齐（长度 = 结构 kind 数）
- D4 屏蔽干扰：N=7/9 时把对克隆的调用重写回对应核心能力

目标：N=4 档的 ΔJ 是否回到 [+0.05, +0.15] 区间。
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import load_env_config  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

CORE = ("retrieve", "plan", "reason", "verify")
NS = (4, 7, 9)


def clone(cap, suffix):
    return dataclasses.replace(cap, name=f"{cap.name}_{suffix}")


def caps_for(base, n):
    core = [c for c in base.capabilities if c.name in CORE]
    pool = list(core) + [clone(c, "b") for c in core[:3]] + [clone(c, "c") for c in core[2:4]]
    return tuple(pool[:n])


def structure_for(base, n):
    caps = caps_for(base, n)
    return Structure.from_names(caps, tuple(c.name for c in caps))


def pad(task, width):
    cues = tuple(task.cues) + (0,) * max(0, width - len(task.cues))
    return dataclasses.replace(task, cues=cues[:width])


class Mask:
    """把对克隆的调用重写回对应的核心能力。"""

    def __init__(self, base_pol):
        self.base = base_pol
        self.name = getattr(base_pol, "name", "mask")
        self.rewrites = 0

    def begin(self, tid, seed):
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs, structure):
        a = self.base.act(obs, structure)
        if getattr(a, "kind", None) == "invoke" and a.capability and "_" in a.capability:
            core = a.capability.split("_")[0]
            if core in CORE:
                self.rewrites += 1
                from sse.environment.task import Action
                return Action.invoke(core)
        return a


def evaluate(base, policy_factory, tasks, structure, seeds, mask=False):
    js = []
    for seed in seeds:
        vals = []
        for t in tasks:
            pol = policy_factory()
            if mask:
                pol = Mask(pol)
            vals.append(utility(run_episode(pol, t, structure, base, seed), base.utility))
        js.append(float(np.mean(vals)))
    return js


def main() -> int:
    base = load_env_config()
    core_caps = tuple(c for c in base.capabilities if c.name in CORE)
    cfg_core = dataclasses.replace(base, capabilities=core_caps, capability_count=4)
    tasks_raw = TaskGenerator(cfg_core).sample_many("dev", n=400)
    tasks_padded = [pad(t, len(base.kinds)) for t in tasks_raw]
    val_raw = TaskGenerator(cfg_core).sample_many("val", n=200)
    val_padded = [pad(t, len(base.kinds)) for t in val_raw]

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"

    theta9 = train_adaptive(base, Structure.from_config(base), val_padded, episodes=100, seed=0, **ada)
    theta4 = train_adaptive(cfg_core, Structure.from_config(cfg_core), val_raw, episodes=100, seed=0, **ada)

    seeds = list(range(5))
    out = {"variants": {}}

    for label, theta, tasks, mask in (
        ("D0_baseline_theta9_padded", theta9, tasks_padded, False),
        ("D1_theta4_padded", theta4, tasks_padded, False),
        ("D2_theta9_unpadded", theta9, tasks_raw, False),
        ("D3_theta4_unpadded", theta4, tasks_raw, False),
        ("D4_theta9_masked", theta9, tasks_padded, True),
    ):
        row = {}
        for n in NS:
            structure = structure_for(base, n)
            fix = evaluate(base, lambda: build_arm("fix_pipeline", sel["fix_pipeline"]),
                           tasks, structure, seeds)
            ada_js = evaluate(base, lambda: theta.clone(online=False), tasks, structure, seeds, mask=mask)
            delta = [ada_js[i] - fix[i] for i in range(len(seeds))]
            row[f"N{n}"] = {"fix": float(np.mean(fix)), "ada": float(np.mean(ada_js)),
                            "delta": float(np.mean(delta))}
        out["variants"][label] = row

    path = ROOT / "results" / "h5c-diag" / "diag.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for label, row in out["variants"].items():
        print(label, {k: round(v["delta"], 4) for k, v in row.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
