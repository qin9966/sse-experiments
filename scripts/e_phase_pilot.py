#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E 收尾实验（一次性）：cue 漂移下，相位分段的反馈重对齐是否有净价值。

A：平稳 + 冻结；B：cue 漂移 + 冻结；C：cue 漂移 + 相位分段探测反馈。
C 的规则预注册写死：每 40 任务相位的前 5 个任务按 [0,1,2,3,4] 顺序探测，
用这 5 个任务的成功率选 r，其余 35 个任务使用；相位切换重置。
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
from sse.scheduling.realign import PhaseRealignPolicy  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

BLOCK = 40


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
    args = ap.parse_args()

    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1600000)
    cfg = base
    structure = Structure.from_config(cfg)
    tasks = TaskGenerator(cfg).sample_many(args.split)

    def drift(task, i):
        if (i // BLOCK) % 2 == 0:
            return task
        return dataclasses.replace(task, cues=tuple(int(x) for x in np.roll(np.asarray(task.cues), 2)))

    drifted = [drift(t, i) for i, t in enumerate(tasks)]
    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **ada)
    seeds = list(range(args.seeds))

    arms = {"A": (tasks, False), "B": (drifted, False), "C": (drifted, True)}
    out = {"split": args.split, "config_hash": base.hash, "seeds": seeds, "arms": {}, "contrasts": {}}
    per = {}
    for name, (task_set, enabled) in arms.items():
        js = []
        for seed in seeds:
            seed_js = []
            for task in task_set:
                policy = PhaseRealignPolicy(initial.clone(online=False), enabled=enabled)
                rec = run_episode(policy, task, structure, cfg, seed, policy_name=name)
                policy.end_task(rec.success)
                seed_js.append(utility(rec, cfg.utility))
            js.append(float(np.mean(seed_js)))
        per[name] = js
        out["arms"][name] = float(np.mean(js))

    for label, a, b in (("C_minus_B", "C", "B"), ("B_minus_A", "B", "A"), ("C_minus_A", "C", "A")):
        vals = [per[a][i] - per[b][i] for i in range(len(seeds))]
        arr = np.asarray(vals)
        rng = np.random.default_rng(0)
        boot = arr[rng.integers(0, arr.size, size=(10000, arr.size))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        sgn = rng.choice([-1.0, 1.0], size=(10000, arr.size))
        p = float((np.abs((sgn * arr).sum(axis=1)) >= abs(arr.sum())).mean())
        out["contrasts"][label] = {"mean": float(arr.mean()), "lo": lo, "hi": hi, "p": p,
                                   "sd": float(arr.std(ddof=1))}

    sd = out["contrasts"]["C_minus_B"]["sd"]
    out["power"] = {"sd_C_minus_B": sd, "delta_min_0.02": req_n(sd * 1.25, 0.02, 0.01),
                    "delta_min_0.05": req_n(sd * 1.25, 0.05, 0.025)}
    path = Path(args.out) if args.out else ROOT / "results" / "e-phase-pilot" / f"pilot-{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"arms": {k: round(v, 4) for k, v in out["arms"].items()},
                      "contrasts": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                        for kk, vv in v.items()} for k, v in out["contrasts"].items()},
                      "power": out["power"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
