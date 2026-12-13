#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""路线 A 效果实验的 dev pilot：A / V0 / V1 / V2 × {固定, 自适应}，10 种子。

产出逐种子 J，用于估计 V1−V0、V2−V0 的配对 sd 并计算 n_seeds。
"""
from __future__ import annotations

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
from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity  # noqa: E402
from sse.environment.task import Action  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

BLOCK = 40


class StopTrust:
    def __init__(self, value: float = 0.5, rate: float = 0.2):
        self.value, self.rate = value, rate
        self.log: list[dict] = []

    def update(self, correct: bool) -> None:
        before = self.value
        self.value += self.rate * ((1.0 if correct else 0.0) - self.value)
        self.log.append({"before": before, "after": self.value})

    def threshold(self) -> int:
        return 4 if self.value >= 0.5 else 5


class CheckPolicy:
    def __init__(self, base, version: str, threshold: int = 4):
        self.base, self.version, self.threshold = base, version, threshold
        self.checked = False
        self.check_value: int | None = None
        self.stopped = False

    def begin(self, tid, seed):
        self.checked, self.check_value, self.stopped = False, None, False
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs, structure):
        if self.version != "A" and not self.checked and obs.step_index == 0:
            self.checked = True
            return Action.check()
        if self.version != "A" and self.checked and self.check_value is None:
            self.check_value = obs.check_result
            if self.version in {"V1", "V2"} and obs.check_result is not None \
                    and obs.check_result >= self.threshold:
                self.stopped = True
                return Action.stop()
        return self.base.act(obs, structure)


def required_n(sd: float, dmin: float, deq: float, alpha: float = 0.05, power: float = 0.80) -> dict:
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 4) + z.inv_cdf(power)) ** 2) * sd ** 2 / dmin ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / deq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq, "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def main() -> int:
    base = load_env_config()
    cfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", BLOCK, "difficulty_shift", 1))
    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(sel["adaptive_contextual"])
    params["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **params)
    tasks = TaskGenerator(cfg).sample_many("dev", n=400)
    seeds = list(range(10))
    out = {"tasks": len(tasks), "seeds": seeds, "cells": {}, "paired": {}, "power": {}}

    per_seed: dict[str, list[float]] = {}
    for version in ("A", "V0", "V1", "V2"):
        for c in (0, 1):
            trust = StopTrust() if version == "V2" else None
            js: list[float] = []
            checks = 0
            stops = 0
            for seed in seeds:
                seed_js: list[float] = []
                for t, task in enumerate(tasks):
                    threshold = trust.threshold() if trust is not None else 4
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0
                              else initial.clone(online=False))
                    pol = CheckPolicy(policy, version, threshold=threshold)
                    rec = run_episode(pol, task, structure, cfg, seed, policy_name=version)
                    checks += int(pol.checked)
                    stops += int(pol.stopped)
                    seed_js.append(utility(rec, cfg.utility))
                    # V2 的 trust：只在「未停止（继续执行）」的任务上更新，
                    # 衡量 check 的「不停止」判断是否可靠；停止任务无法观察反事实。
                    if trust is not None and not pol.stopped:
                        trust.update(correct=rec.success)
                js.append(float(np.mean(seed_js)))
            per_seed[f"{version}_C{c}"] = js
            out["cells"][f"{version}_C{c}"] = {"J": float(np.mean(js)), "checks": checks,
                                               "stops": stops,
                                               "trust_final": (trust.value if trust else None)}

    for c in (0, 1):
        for a, b in (("V1", "V0"), ("V2", "V0")):
            diffs = [per_seed[f"{a}_C{c}"][i] - per_seed[f"{b}_C{c}"][i] for i in range(len(seeds))]
            sd = float(np.std(diffs, ddof=1))
            out["paired"][f"{a}_minus_{b}_C{c}"] = {
                "mean": float(np.mean(diffs)), "sd": sd,
                "ci": [float(np.mean(diffs) - 1.96 * sd / math.sqrt(len(seeds))),
                       float(np.mean(diffs) + 1.96 * sd / math.sqrt(len(seeds)))],
            }
    max_sd = max(v["sd"] for v in out["paired"].values())
    out["power"] = {"max_sd": max_sd, "delta_min": 0.05, "delta_eq": 0.025,
                    "required": required_n(max_sd * 1.25, 0.05, 0.025)}

    path = ROOT / "results" / "phase43-pilot" / "pilot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
