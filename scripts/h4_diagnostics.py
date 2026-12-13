#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H4 机制诊断（dev，不消耗 test10）：含 analysis 的任务里，失败到底卡在哪一步。

分类：
- success：完成；
- never_invoked：整个任务从未调用 analysis；
- invoked_failed：调用过 analysis，但从未成功；
- invoked_success_task_failed：analysis 成功过，但任务最终未完成（后续子任务/预算）。
另记：analysis 调用次数、调用时 kind 是否匹配、计算消耗。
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
from sse.structure.capability_space import Structure  # noqa: E402


class LoggingPolicy:
    def __init__(self, base):
        self.base = base
        self.name = getattr(base, "name", "logged")
        self.calls = 0
        self.successes = 0
        self.matched = 0
        self._pending = False

    def begin(self, tid, seed):
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs, structure):
        if self._pending:
            self._pending = False
            if obs.last_outcome == "success":
                self.successes += 1
        action = self.base.act(obs, structure)
        if action.kind == "invoke" and action.capability == "analysis":
            self.calls += 1
            self._pending = True
            # 不再可观测当前 kind（避免答案泄漏），matched 指标废弃
        return action

    def end_task(self, success: bool) -> None:
        hook = getattr(self.base, "end_task", None)
        if hook is not None:
            hook(success)


def main() -> int:
    base = load_env_config()
    cfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1))
    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **ada)
    tasks = [t for t in TaskGenerator(cfg).sample_many("dev", n=400)
             if "analysis" in {s.kind for s in t.chain}]
    seeds = list(range(5))
    out = {"n_stratum": len(tasks), "seeds": seeds, "classes": {}}

    for seed in seeds:
        for task in tasks:
            policy = LoggingPolicy(initial.clone(online=False))
            rec = run_episode(policy, task, structure, cfg, seed, policy_name="diag")
            if rec.success:
                cls = "success"
            elif policy.calls == 0:
                cls = "never_invoked"
            elif policy.successes == 0:
                cls = "invoked_failed"
            else:
                cls = "invoked_success_task_failed"
            key = cls
            entry = out["classes"].setdefault(key, {"n": 0, "mean_compute": 0.0,
                                                    "mean_calls": 0.0, "mean_matched": 0.0})
            entry["n"] += 1
            entry["mean_compute"] += rec.compute / (len(tasks) * len(seeds))
            entry["mean_calls"] += policy.calls / (len(tasks) * len(seeds))
            entry["mean_matched"] += policy.matched / (len(tasks) * len(seeds))

    path = ROOT / "results" / "h4-diagnostics" / "dev.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
