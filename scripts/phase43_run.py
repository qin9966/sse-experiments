#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""路线 A 机制验收：check 的调用、信息进入决策、成本记账（dev，小规模）。

V0：每个任务开始时调用一次 check，但不使用结果（成本对照）。
V1：调用 check，若检查结果 >= 4 则提前停止（判定任务过难），否则继续原计划。
两版共享任务、种子、初始 θ；只做机制验收，不比较效果。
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
from sse.environment.task import Action  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


class CheckPolicy:
    def __init__(self, base, version: str, threshold: int = 4):
        self.base, self.version, self.threshold = base, version, threshold
        self.events: list[dict] = []
        self.checked = False
        self.check_value: int | None = None
        self.stopped = False

    def begin(self, tid, seed):
        self.checked, self.check_value, self.stopped = False, None, False
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs, structure):
        if not self.checked and obs.step_index == 0:
            self.checked = True
            self.events.append({"event": "check_called"})
            return Action.check()
        if self.checked and self.check_value is None:
            self.check_value = obs.check_result
            self.events.append({"event": "check_result", "value": obs.check_result})
            if (self.version == "V1" and obs.check_result is not None
                    and obs.check_result >= self.threshold):
                self.stopped = True
                self.events.append({"event": "decision_stop", "value": obs.check_result})
                return Action.stop()
        return self.base.act(obs, structure)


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
    tasks = TaskGenerator(cfg).sample_many("dev", n=100)
    seeds = [0, 1]
    out = {"tasks": len(tasks), "seeds": seeds, "cells": {}}

    for version in ("V0", "V1"):
        for c in (0, 1):
            counts = Counter()
            values: Counter[int] = Counter()
            js: list[float] = []
            charged = 0.0
            for seed in seeds:
                for task in tasks:
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0
                              else initial.clone(online=False))
                    pol = CheckPolicy(policy, version)
                    rec = run_episode(pol, task, structure, cfg, seed, policy_name=version)
                    for e in pol.events:
                        counts[e["event"]] += 1
                        if e["event"] == "check_result" and e["value"] is not None:
                            values[e["value"]] += 1
                    charged += rec.compute
                    js.append(utility(rec, cfg.utility))
            out["cells"][f"{version}_C{c}"] = {
                "events": dict(counts),
                "check_value_distribution": {str(k): v for k, v in sorted(values.items())},
                "mean_J": float(np.mean(js)),
                "mean_compute": float(np.mean([charged / (len(tasks) * len(seeds))])) if False else float(charged / (len(tasks) * len(seeds))),
            }

    path = ROOT / "results" / "phase43-pilot" / "mechanism.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
