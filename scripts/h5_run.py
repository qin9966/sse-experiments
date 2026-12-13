#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H5 阶段 A：观测有效性 × 调度价值。

三档 cue 准确度（0.90 / 0.70 / 0.55），任务、链、难度、uniforms 完全相同——
只重建 cue：对每个 kind 用**同一组**均匀数 u_k，按
  cue_k = 1 iff u_k < (acc if kind 属于该任务所需集合 else 1-acc)
生成，因此三档在任务层是嵌套配对的。

模式：
  --check          dev 操纵检查（互信息单调 + 固定管线恒定）
  --split test14   确认性运行（3 档 × 2 臂，配对种子）
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import load_env_config, stable_seed, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

ACCS = (("high", 0.90), ("mid", 0.70), ("low", 0.55))


def recue(task, kinds, acc):
    needed = {s.kind for s in task.chain}
    rng = np.random.default_rng(stable_seed(task.seed, "cue-for-h5", 0))
    u = rng.random(len(kinds))
    cues = tuple(int(1 if u[i] < (acc if k in needed else 1.0 - acc) else 0)
                 for i, k in enumerate(kinds))
    return dataclasses.replace(task, cues=cues)


def mutual_info(tasks, kinds):
    """平均互信息（每 kind 的 2×2 表，按任务平均后取均值）。"""
    mis = []
    for k in kinds:
        table = np.zeros((2, 2))
        for t in tasks:
            need = 1 if k in {s.kind for s in t.chain} else 0
            idx = kinds.index(k)
            table[need, t.cues[idx]] += 1
        p = table / table.sum()
        mi = 0.0
        for a in (0, 1):
            for b in (0, 1):
                if p[a, b] > 0:
                    mi += p[a, b] * math.log2(p[a, b] / (p[a].sum() * p[:, b].sum()))
        mis.append(mi)
    return float(np.mean(mis))


def req_n(sd, dmin):
    from statistics import NormalDist
    z = NormalDist()
    return math.ceil(((z.inv_cdf(0.975) + z.inv_cdf(0.8)) ** 2) * sd ** 2 / dmin ** 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1700000)
    cfg = base
    structure = Structure.from_config(cfg)
    kinds = list(cfg.kinds)
    tasks = TaskGenerator(cfg).sample_many(args.split)
    variants = {name: [recue(t, kinds, acc) for t in tasks] for name, acc in ACCS}

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **ada)

    if args.check:
        out = {"split": args.split, "n_tasks": len(tasks), "mutual_info": {},
               "fixed_J": {}}
        for name, acc in ACCS:
            out["mutual_info"][name] = mutual_info(variants[name], kinds)
        seeds = list(range(5))
        for name, _ in ACCS:
            js = []
            for seed in seeds:
                js.append(float(np.mean([utility(run_episode(
                    build_arm("fix_pipeline", sel["fix_pipeline"]), t, structure, cfg, seed), cfg.utility)
                    for t in variants[name]])))
            out["fixed_J"][name] = float(np.mean(js))
        path = ROOT / "results" / "h5-check" / "check.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    seeds = list(range(args.seeds))
    deltas = {name: [] for name, _ in ACCS}
    js = {f"{name}_{arm}": [] for name, _ in ACCS for arm in ("fix", "ada")}
    for name, _ in ACCS:
        for arm in ("fix", "ada"):
            vals = []
            for seed in seeds:
                vals.append(float(np.mean([
                    utility(run_episode(
                        build_arm("fix_pipeline", sel["fix_pipeline"]) if arm == "fix"
                        else initial.clone(online=False), t, structure, cfg, seed,
                        policy_name=f"h5-{name}-{arm}"), cfg.utility)
                    for t in variants[name]])))
            js[f"{name}_{arm}"] = vals
    for name, _ in ACCS:
        deltas[name] = [js[f"{name}_ada"][i] - js[f"{name}_fix"][i] for i in range(len(seeds))]

    def stat(vals):
        arr = np.asarray(vals)
        rng = np.random.default_rng(0)
        boot = arr[rng.integers(0, arr.size, size=(10000, arr.size))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        sgn = rng.choice([-1.0, 1.0], size=(10000, arr.size))
        p = float((np.abs((sgn * arr).sum(axis=1)) >= abs(arr.sum())).mean())
        return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "p": p,
                "sd": float(arr.std(ddof=1))}

    trend = [deltas["high"][i] - deltas["low"][i] for i in range(len(seeds))]
    linear = [(deltas["high"][i] - deltas["low"][i]) / 2 for i in range(len(seeds))]
    out = {"split": args.split, "seeds": seeds, "config_hash": cfg.hash,
           "cell_J": {k: float(np.mean(v)) for k, v in js.items()},
           "delta": {name: stat(deltas[name]) for name, _ in ACCS},
           "high_minus_low": stat(trend), "linear_contrast": stat(linear)}
    sd = out["high_minus_low"]["sd"]
    out["power"] = {"sd": sd, "n_for_0.02": req_n(sd * 1.25, 0.02)}
    path = Path(args.out) if args.out else ROOT / "results" / "h5" / f"{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
