#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H3 的第一步：S × C 的 2×2 析因（E 暂缓）。

S=0：结构不含 `reason_deep`，固定计划 [retrieve, plan, reason]
S=1：结构含 `reason_deep`，固定计划 [retrieve, plan, reason_deep]
C=0：固定管线；C=1：自适应策略（同一结构、同一初始 θ、同一预算）

dev pilot 只用于估计方差与机制检查，不做确认性判定。
"""
from __future__ import annotations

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
from sse.config import (NonstationaritySpec, load_env_config, with_nonstationarity,  # noqa: E402
                        with_split)
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def subset(cfg, drop: tuple[str, ...]):
    caps = tuple(c for c in cfg.capabilities if c.name not in drop)
    return dataclasses.replace(cfg, capabilities=caps, capability_count=len(caps))


def required_n(sd: float, dmin: float, deq: float, alpha=0.05, power=0.80):
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 4) + z.inv_cdf(power)) ** 2) * sd ** 2 / dmin ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / deq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq, "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1100000)
    cfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1))
    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"])
    ada["feature_mode"] = "with_last_outcome"

    cfg_s0 = subset(cfg, ("reason_deep",))
    cfg_s1 = cfg
    fixed_plan = {"s0": ["retrieve", "plan", "reason"], "s1": ["retrieve", "plan", "reason_deep"]}

    tasks = TaskGenerator(cfg).sample_many(args.split)
    seeds = list(range(args.seeds))
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = {s: train_adaptive(cfg, Structure.from_config(cfg), val, episodes=100, seed=0, **ada)
               for s in (0, 1)}

    cells = {}
    per_seed = {}
    for s in (0, 1):
        ccfg = cfg_s1 if s == 1 else cfg_s0
        structure = Structure.from_config(ccfg)
        for c in (0, 1):
            js = []
            for seed in seeds:
                seed_js = []
                for task in tasks:
                    if c == 0:
                        params = dict(sel["fix_pipeline"])
                        params["pipeline"] = fixed_plan[f"s{s}"]
                        policy = build_arm("fix_pipeline", params)
                    else:
                        policy = initial[s].clone(online=False)
                    rec = run_episode(policy, task, structure, ccfg, seed, policy_name=f"s{s}c{c}")
                    seed_js.append(utility(rec, ccfg.utility))
                js.append(float(np.mean(seed_js)))
            per_seed[f"S{s}C{c}"] = js
            cells[f"S{s}C{c}"] = float(np.mean(js))

    def eff(name: str) -> list[float]:
        out = []
        for i in range(len(seeds)):
            a, b, c_, d = (per_seed["S1C1"][i], per_seed["S0C0"][i],
                           per_seed["S1C0"][i], per_seed["S0C1"][i])
            if name == "S":
                out.append(((a + c_) - (b + d)) / 2.0)
            elif name == "C":
                out.append(((a + d) - (b + c_)) / 2.0)
            else:
                out.append(((a + b) - (c_ + d)) / 2.0)
        return out

    effects = {}
    for name in ("S", "C", "SxC"):
        vals = eff(name)
        effects[name] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "values": vals}

    max_sd = max(v["sd"] for v in effects.values())
    out = {"tasks": len(tasks), "config_hash": cfg.hash, "seeds": seeds, "cells": cells, "effects": effects,
           "power": {"max_sd": max_sd,
                     "delta_min_0.02": required_n(max_sd * 1.25, 0.02, 0.01),
                     "delta_min_0.05": required_n(max_sd * 1.25, 0.05, 0.025)}}
    path = Path(args.out) if args.out else ROOT / "results" / "phase6-sc-pilot" / f"pilot-{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cells": {k: round(v, 4) for k, v in cells.items()},
                      "effects": {k: {"mean": round(v["mean"], 4), "sd": round(v["sd"], 4)}
                                  for k, v in effects.items()},
                      "power": out["power"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
