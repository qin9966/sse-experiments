#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E 机制 pilot：cue 漂移下，反馈驱动的映射重新对齐是否有价值。

三臂（共享同一批任务、同一初始 θ、同一预算）：
- A：平稳 + E=0（基线）
- B：cue 漂移 + E=0（冻结映射）
- C：cue 漂移 + E=1（按任务结果调整旋转估计）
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
from sse.scheduling.realign import RealignPolicy, RotationState  # noqa: E402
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
        base = with_split(base, args.split, 500, 1500000)
    cfg = base
    structure = Structure.from_config(cfg)
    tasks = TaskGenerator(cfg).sample_many(args.split)

    def drift(task, i):
        if (i // BLOCK) % 2 == 0:
            return task
        rolled = tuple(int(x) for x in np.roll(np.asarray(task.cues), 2))
        return dataclasses.replace(task, cues=rolled)

    drifted = [drift(t, i) for i, t in enumerate(tasks)]

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **ada)
    seeds = list(range(args.seeds))

    arms = {"A_stationary_E0": (tasks, False), "B_drift_E0": (drifted, False),
            "C_drift_E1": (drifted, True)}
    out = {"split": args.split, "seeds": seeds, "arms": {}, "contrasts": {}}
    per = {}
    for name, (task_set, enabled) in arms.items():
        js = []
        for seed in seeds:
            state = RotationState(len(structure.kinds))
            seed_js = []
            for task in task_set:
                policy = RealignPolicy(initial.clone(online=False), state, enabled=enabled)
                rec = run_episode(policy, task, structure, cfg, seed, policy_name=name)
                policy.end_task(rec.success)
                seed_js.append(utility(rec, cfg.utility))
            js.append(float(np.mean(seed_js)))
        per[name] = js
        out["arms"][name] = {"J": float(np.mean(js)), "r_final": state.r}

    for label, a, b in (("C_minus_B", "C_drift_E1", "B_drift_E0"),
                        ("B_minus_A", "B_drift_E0", "A_stationary_E0"),
                        ("C_minus_A", "C_drift_E1", "A_stationary_E0")):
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
    path = Path(args.out) if args.out else ROOT / "results" / "e-realign-pilot" / f"pilot-{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"arms": {k: {"J": round(v["J"], 4), "r_final": v["r_final"]}
                               for k, v in out["arms"].items()},
                      "contrasts": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                        for kk, vv in v.items()} for k, v in out["contrasts"].items()},
                      "power": out["power"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
