#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H5 阶段 B：预算 × 观测有效性 × 调度。

- 观测有效性：高 0.90 / 低 0.55（阶段 A 差异最大的两档）；
- 预算（compute_units）：8 / 12 / 16；
- 调度：固定 / 自适应；配对种子、共享任务。
主估计量：ΔJ = J_adaptive − J_fixed；主检验：预算 × 观测 对 ΔJ 的交互。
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
from sse.config import BudgetSpec, load_env_config, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402
from sse.config import stable_seed  # noqa: E402

ACCS = (("high", 0.90), ("low", 0.55))
BUDGETS = (8, 12, 16)


def recue(task, kinds, acc):
    needed = {s.kind for s in task.chain}
    rng = np.random.default_rng(stable_seed(task.seed, "cue-for-h5", 0))
    u = rng.random(len(kinds))
    return dataclasses.replace(task, cues=tuple(int(1 if u[i] < (acc if k in needed else 1.0 - acc) else 0)
                                               for i, k in enumerate(kinds)))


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
    ap.add_argument("--split", default="test15")
    ap.add_argument("--seeds", type=int, default=18)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1800000)
    structure = Structure.from_config(base)
    kinds = list(base.kinds)
    tasks = TaskGenerator(base).sample_many(args.split)
    variants = {name: [recue(t, kinds, acc) for t in tasks] for name, acc in ACCS}

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(base).sample_many("val", n=200)
    initial = train_adaptive(base, structure, val, episodes=100, seed=0, **ada)

    seeds = list(range(args.seeds))
    delta = {f"{name}_b{b}": [] for name, _ in ACCS for b in BUDGETS}
    cells = {}
    for name, _ in ACCS:
        for b in BUDGETS:
            cfg_b = dataclasses.replace(base, budget=dataclasses.replace(
                base.budget, compute_units=b))
            cell = {}
            for arm in ("fix", "ada"):
                vals = []
                for seed in seeds:
                    js = []
                    for task in variants[name]:
                        policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if arm == "fix"
                                  else initial.clone(online=False))
                        rec = run_episode(policy, task, structure, cfg_b, seed, policy_name=f"h5b-{name}-{b}-{arm}")
                        js.append(utility(rec, cfg_b.utility))
                    vals.append(float(np.mean(js)))
                cell[arm] = vals
            cells[f"{name}_b{b}"] = {"fix": float(np.mean(cell["fix"])), "ada": float(np.mean(cell["ada"]))}
            delta[f"{name}_b{b}"] = [cell["ada"][i] - cell["fix"][i] for i in range(len(seeds))]

    out = {"split": args.split, "seeds": seeds, "config_hash": base.hash, "cells": cells,
           "delta": {k: stat(v) for k, v in delta.items()}}
    # 预算 × 观测 对 ΔJ 的交互：(Δ_high − Δ_low) 在 b=16 与 b=8 的差
    d_hi16 = delta["high_b16"]; d_hi8 = delta["high_b8"]
    d_lo16 = delta["low_b16"]; d_lo8 = delta["low_b8"]
    inter = [(d_hi16[i] - d_lo16[i]) - (d_hi8[i] - d_lo8[i]) for i in range(len(seeds))]
    out["budget_x_obs_interaction"] = stat(inter)
    out["obs_effect_by_budget"] = {f"b{b}": stat([delta[f"high_b{b}"][i] - delta[f"low_b{b}"][i]
                                                  for i in range(len(seeds))]) for b in BUDGETS}
    path = Path(args.out) if args.out else ROOT / "results" / "h5b" / f"{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cells": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in cells.items()},
                      "delta": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out["delta"].items()},
                      "interaction": out["budget_x_obs_interaction"],
                      "obs_by_budget": out["obs_effect_by_budget"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
