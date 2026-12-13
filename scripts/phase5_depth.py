#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""步骤 2 的 dev 机制验收：可行动的 E（check → policy_depth → 重试预算）。

E0：不 check、depth 恒 0（不重试）；E1：任务开头 check，depth 由一致性更新，失败按 depth 重试。
固定/自适应各跑一遍；只做机制验收，不比较理论效应。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.scheduling.depth_policy import DepthPolicy, DepthState  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def main() -> int:
    base = load_env_config()
    cfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1))
    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(sel["adaptive_contextual"])
    params["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **params)
    tasks = TaskGenerator(cfg).sample_many("dev", n=400)
    seeds = list(range(5))
    out = {"tasks": len(tasks), "seeds": seeds, "cells": {}}

    for c in (0, 1):
        for mode in ("E0", "E1"):
            state = DepthState()
            depths: Counter[int] = Counter()
            quick = deep = checks = 0
            js: list[float] = []
            for seed in seeds:
                for task in tasks:
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0
                              else initial.clone(online=False))
                    pol = DepthPolicy(policy, state, check_enabled=(mode == "E1"))
                    rec = run_episode(pol, task, structure, cfg, seed, policy_name=mode)
                    pol.end_task(rec.success)
                    checks += int(pol.checked)
                    quick += pol.quick_uses
                    deep += pol.deep_uses
                    depths[state.depth] += 1
                    js.append(utility(rec, cfg.utility))
            out["cells"][f"{mode}_C{c}"] = {
                "J": float(np.mean(js)), "checks": checks,
                "quick_uses": quick, "deep_uses": deep,
                "depth_hist": {str(k): v for k, v in sorted(depths.items())},
                "consistency_final": state.consistency,
            }

    path = ROOT / "results" / "phase5-pilot" / "depth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
