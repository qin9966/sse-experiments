#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H2（原定义）：调度增益是否随平稳性变化（交互）。

- 任务集只生成一次（stationary 配置），两种条件**共用同一批任务**：
  stationary：原样；nonstationary：每 40 个任务为一相，奇数相 alpha_shift = −0.3
  （即 p_threshold_shift/40，只改成功率，不改链/难度/cues → 严格配对）。
- 每种条件下比较 自适应 vs 固定管线（同一初始 θ、同一预算）。
- 估计量：交互 = Δ_Sch(nonstat) − Δ_Sch(stat)。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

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

BLOCK = 40
SHIFT = -0.3


def req_n(sd, dmin, deq, alpha=0.05, power=0.80):
    z = NormalDist()
    return math.ceil(1.2 * max(
        math.ceil(((z.inv_cdf(1 - alpha / 4) + z.inv_cdf(power)) ** 2) * sd ** 2 / dmin ** 2),
        math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / deq ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--drift", default="alpha", choices=["alpha", "cue"])
    args = ap.parse_args()

    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1300000)
    cfg = base  # stationary
    structure = Structure.from_config(cfg)
    tasks = TaskGenerator(cfg).sample_many(args.split)
    def drift_task(task, i):
        if (i // BLOCK) % 2 == 0:
            return task
        if args.drift == "alpha":
            return dataclasses.replace(task, alpha_shift=SHIFT)
        rolled = tuple(int(x) for x in np.roll(np.asarray(task.cues), 2))
        return dataclasses.replace(task, cues=rolled)

    nstat = [drift_task(t, i) for i, t in enumerate(tasks)]

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **ada)
    seeds = list(range(args.seeds))

    out = {"split": args.split, "config_hash": base.hash, "drift": args.drift, "seeds": seeds, "cells": {}, "contrasts": {}}
    per_seed = {}
    for cond, task_set in (("stat", tasks), ("nonstat", nstat)):
        for arm in ("fix", "ada"):
            js, srs = [], []
            for seed in seeds:
                seed_js = []
                for task in task_set:
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if arm == "fix"
                              else initial.clone(online=False))
                    rec = run_episode(policy, task, structure, cfg, seed, policy_name=arm)
                    seed_js.append(utility(rec, cfg.utility))
                js.append(float(np.mean(seed_js)))
            per_seed[f"{cond}_{arm}"] = js
            out["cells"][f"{cond}_{arm}"] = float(np.mean(js))

    def delta(cond):
        return [per_seed[f"{cond}_ada"][i] - per_seed[f"{cond}_fix"][i] for i in range(len(seeds))]

    d_stat, d_non = delta("stat"), delta("nonstat")
    inter = [d_non[i] - d_stat[i] for i in range(len(seeds))]
    for name, vals in (("delta_stat", d_stat), ("delta_nonstat", d_non), ("interaction", inter)):
        arr = np.asarray(vals)
        rng = np.random.default_rng(0)
        boot = arr[rng.integers(0, arr.size, size=(10000, arr.size))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        sgn = rng.choice([-1.0, 1.0], size=(10000, arr.size))
        p = float((np.abs((sgn * arr).sum(axis=1)) >= abs(arr.sum())).mean())
        out["contrasts"][name] = {"mean": float(arr.mean()), "lo": lo, "hi": hi, "p": p,
                                  "sd": float(arr.std(ddof=1))}
    sd = out["contrasts"]["interaction"]["sd"]
    out["power"] = {"sd": sd, "delta_min_0.02": req_n(sd * 1.25, 0.02, 0.01),
                    "delta_min_0.05": req_n(sd * 1.25, 0.05, 0.025)}
    path = Path(args.out) if args.out else ROOT / "results" / "h2-pilot" / f"pilot-{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cells": {k: round(v, 4) for k, v in out["cells"].items()},
                      "contrasts": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                        for kk, vv in v.items()} for k, v in out["contrasts"].items()},
                      "power": out["power"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
