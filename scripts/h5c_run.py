#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H5 阶段 C1：能力数量（干扰项）——纯选择负担，**成本/质量按构造匹配**。

做法：任务链只用 4 个核心 kind；N=7/9 多出的能力是核心能力的**同 kind 克隆**
（cost、alpha、gamma 完全相同），因此：
- 可完成集合、每次调用的成本与成功率分布完全相同；
- 唯一变化是动作空间大小 → 干净的「选择负担」操纵。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import load_env_config, with_split  # noqa: E402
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
    pool = list(core)
    pool += [clone(c, "b") for c in core[:3]]          # N=7 的三个克隆
    pool += [clone(c, "c") for c in core[2:4]]          # N=9 再加两个克隆
    return tuple(pool[:n])


def structure_for(base, n):
    caps = caps_for(base, n)
    return Structure.from_names(caps, tuple(c.name for c in caps))


def pad_cues(task, width):
    cues = tuple(task.cues) + (0,) * max(0, width - len(task.cues))
    return dataclasses.replace(task, cues=cues[:width])


class CountPolicy:
    def __init__(self, base_pol, extra_names):
        self.base = base_pol
        self.extra = set(extra_names)
        self.name = getattr(base_pol, "name", "count")
        self.calls = 0
        self.extra_calls = 0

    def begin(self, tid, seed):
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs, structure):
        a = self.base.act(obs, structure)
        if getattr(a, "kind", None) == "invoke":
            self.calls += 1
            if a.capability in self.extra:
                self.extra_calls += 1
        return a


def stat(vals):
    arr = np.asarray(vals)
    rng = np.random.default_rng(0)
    boot = arr[rng.integers(0, arr.size, size=(10000, arr.size))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    sgn = rng.choice([-1.0, 1.0], size=(10000, arr.size))
    p = float((np.abs((sgn * arr).sum(axis=1)) >= abs(arr.sum())).mean())
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "p": p,
            "sd": float(arr.std(ddof=1))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seeds", type=int, default=18)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1900000)
    core_caps = tuple(c for c in base.capabilities if c.name in CORE)
    cfg_task = dataclasses.replace(base, capabilities=core_caps, capability_count=len(core_caps))
    width = len(base.kinds)
    tasks = [pad_cues(t, width) for t in TaskGenerator(cfg_task).sample_many(args.split)]

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = [pad_cues(t, width) for t in TaskGenerator(cfg_task).sample_many("val", n=200)]
    initial = train_adaptive(base, Structure.from_config(base), val, episodes=100, seed=0, **ada)

    table = {}
    for n in NS:
        caps = caps_for(base, n)
        table[f"N{n}"] = {"n_caps": n,
                          "mean_cost": float(np.mean([c.cost for c in caps])),
                          "mean_alpha": float(np.mean([c.alpha for c in caps])),
                          "extra": [c.name for c in caps if c.name not in CORE]}

    if args.check:
        out = {"split": args.split, "n_tasks": len(tasks), "match_table": table,
               "fixed_J": {}, "distractor_rate": {}}
        seeds = list(range(5))
        for n in NS:
            structure = structure_for(base, n)
            extra = table[f"N{n}"]["extra"]
            fixed_js, rates = [], []
            for seed in seeds:
                js = [utility(run_episode(build_arm("fix_pipeline", sel["fix_pipeline"]),
                                          t, structure, base, seed), base.utility) for t in tasks]
                fixed_js.append(float(np.mean(js)))
                calls = extra_calls = 0
                for t in tasks:
                    pol = CountPolicy(initial.clone(online=False), extra)
                    run_episode(pol, t, structure, base, seed)
                    calls += pol.calls
                    extra_calls += pol.extra_calls
                rates.append(extra_calls / max(1, calls))
            out["fixed_J"][f"N{n}"] = float(np.mean(fixed_js))
            out["distractor_rate"][f"N{n}"] = float(np.mean(rates))
        path = ROOT / "results" / "h5c-check" / "check.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    seeds = list(range(args.seeds))
    delta, cells = {}, {}
    for n in NS:
        structure = structure_for(base, n)
        cell = {}
        for arm in ("fix", "ada"):
            vals = []
            for seed in seeds:
                js = [utility(run_episode(
                    build_arm("fix_pipeline", sel["fix_pipeline"]) if arm == "fix"
                    else initial.clone(online=False), t, structure, base, seed,
                    policy_name=f"h5c-N{n}-{arm}"), base.utility) for t in tasks]
                vals.append(float(np.mean(js)))
            cell[arm] = vals
        cells[f"N{n}"] = {"fix": float(np.mean(cell["fix"])), "ada": float(np.mean(cell["ada"]))}
        delta[f"N{n}"] = [cell["ada"][i] - cell["fix"][i] for i in range(len(seeds))]

    z = np.array([-1.0, 0.0, 1.0])
    trend = []
    for i in range(len(seeds)):
        y = np.array([delta[f"N{n}"][i] for n in NS])
        trend.append(float(np.dot(z, y) / np.dot(z, z)))
    out = {"split": args.split, "seeds": seeds, "config_hash": base.hash,
           "match_table": table, "cells": cells,
           "delta": {k: stat(v) for k, v in delta.items()},
           "delta_trend": stat(trend)}
    path = Path(args.out) if args.out else ROOT / "results" / "h5c" / f"{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"match_table": table, "cells": cells,
                      "delta": {k: round(v["mean"], 4) for k, v in out["delta"].items()},
                      "trend": out["delta_trend"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
