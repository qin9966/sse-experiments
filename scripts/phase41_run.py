#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 4.1 机制验收：A–D × {固定, 自适应}，少量 dev 种子。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity  # noqa: E402
from sse.environment.task import Action  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.scheduling.verify_controller import VerifyController  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


class Controlled:
    """在依赖满足后、任务中途插入一次 verify（任务开始时 decide，动作在可执行时发出）。"""

    def __init__(self, base, controller, t):
        self.base, self.controller, self.t = base, controller, t
        self.name = getattr(base, "name", "base")
        self._wanted = False
        self._inserted = False

    def begin(self, task_id, seed):
        self._wanted = self.controller.decide(self.t).insert
        self._inserted = False
        if hasattr(self.base, "begin"):
            self.base.begin(task_id, seed)

    def act(self, obs, structure):
        if self.controller.mode in {"P", "Q", "R"} and not self._inserted:
            if self.controller.decide_state(obs).insert and obs.step_index > 0:
                cap = structure.get("verify")
                if obs.remaining_compute >= cap.cost + 1 and "verify" in structure.names:
                    self._inserted = True
                    return Action.invoke("verify")
            return self.base.act(obs, structure)
        if self._wanted and not self._inserted:
            cap = structure.get("verify")
            if (obs.remaining_compute >= cap.cost + 1 and obs.step_index > 0
                    and "verify" in structure.names):
                self._inserted = True
                return Action.invoke("verify")
        return self.base.act(obs, structure)


def main() -> int:
    base = load_env_config()
    cfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1))
    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(sel["adaptive_contextual"]); params["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=200, seed=0, **params)
    tasks = TaskGenerator(cfg).sample_many("dev", n=400)
    seeds = list(range(5))
    out = {"tasks": len(tasks), "seeds": seeds, "cells": {}}
    rows = []

    flags = {}          # C 的逐任务插入决策，供 D 使用（只用过去）
    for c in (0, 1):
        for seed in seeds:
            ctrl = VerifyController("C", seed=seed)
            recs = []
            flags[(c, seed)] = []
            for t, task in enumerate(tasks):
                policy = build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0 else initial.clone(online=False)
                pol = Controlled(policy, ctrl, t)
                r = run_episode(pol, task, structure, cfg, seed, policy_name="C")
                flags[(c, seed)].append(ctrl.decide(t).insert)
                ctrl.observe(r.success)
                recs.append(r)
                rows.append({"arm": "C", "c": c, "seed": seed, "task": t, "difficulty": r.difficulty, "inserted": int(flags[(c, seed)][-1]), "success": r.success, "compute": r.compute, "J": utility(r, cfg.utility)})
            out["cells"][f"C{c}"] = {"inserted": sum(flags[(c, seed)]),
                                     "J": float(np.mean([utility(r, cfg.utility) for r in recs]))}

    for c in (0, 1):
        for seed in seeds:
            ref = flags[(c, seed)]
            for mode in ("A", "B", "D", "P", "Q", "R"):
                ctrl = VerifyController(mode, seed=seed, reference_flags=ref)
                recs, inserted = [], 0
                for t, task in enumerate(tasks):
                    policy = build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0 else initial.clone(online=False)
                    pol = Controlled(policy, ctrl, t)
                    if mode != "D":
                        pass
                    r = run_episode(pol, task, structure, cfg, seed, policy_name=mode)
                    if ctrl.decide(t).insert:
                        inserted += 1
                    if mode in {"B"}:
                        pass
                    recs.append(r)
                    rows.append({"arm": mode, "c": c, "seed": seed, "task": t, "difficulty": r.difficulty, "inserted": int(ctrl.decide(t).insert), "success": r.success, "compute": r.compute, "J": utility(r, cfg.utility)})
                out["cells"].setdefault(f"{mode}_C{c}", {"inserted": inserted,
                                                         "J": float(np.mean([utility(r, cfg.utility) for r in recs]))})
    path = ROOT / "results" / "phase41-pilot" / "mechanism.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    import csv
    with (path.parent / "tasks.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
