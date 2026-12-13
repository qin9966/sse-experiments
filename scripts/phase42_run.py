#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 4.2 路线 B 机制验收：只在「验证机会」（当前子任务 kind == verify）上动作。

记录：机会出现 / 是否使用 / 调用结果 / 验证后行动 / 资源消耗；V2 另记 trust 读取与决策改变。
"""
from __future__ import annotations

import json
import sys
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
from sse.scheduling.action_adjust import VerifyTrust  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

BLOCK = 40


class Adj:
    """路线 B：只有 verify_available 时才把调用视为「验证机会」。"""

    def __init__(self, base, version: str, use_opportunity: bool = True):
        self.base, self.version = base, version
        self.use_opportunity = use_opportunity
        self.events: list[dict] = []
        self.opportunity_seen = False
        self.used = False
        self.verified = False
        self.verify_ok: bool | None = None
        self.retried = False
        self.stopped = False

    def begin(self, tid, seed):
        (self.opportunity_seen, self.used, self.verified, self.verify_ok,
         self.retried, self.stopped) = (False, False, False, None, False, False)
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def _opportunity(self, obs, structure) -> bool:
        return (obs.verify_available and "verify" in structure.names
                and obs.remaining_compute >= 2)

    def act(self, obs, structure):
        opp = self._opportunity(obs, structure)
        if opp and not self.opportunity_seen:
            self.opportunity_seen = True
            self.events.append({"event": "opportunity", "used": self.use_opportunity})
        if opp and self.use_opportunity and not self.verified and not self.stopped:
            self.used = True
            self.verified = True
            return Action.invoke("verify")
        if self.verified and self.verify_ok is None and obs.last_outcome in {"success", "failure"}:
            self.verify_ok = obs.last_outcome == "success"
            self.events.append({"event": "verify_result", "ok": self.verify_ok})
            if self.version in {"V1a", "V2"} and not self.verify_ok and not self.retried:
                self.retried = True
                self.events.append({"event": "retry_verify"})
                return Action.invoke("verify")
            if self.version in {"V1b", "V2"} and self.verify_ok and not self.stopped:
                self.stopped = True
                self.events.append({"event": "skip_remaining"})
                return Action.stop()
        return self.base.act(obs, structure)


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
    seeds = [0, 1, 2]
    out = {"tasks": len(tasks), "seeds": seeds, "cells": {}}

    for version in ("V0", "V1a", "V1b", "V2"):
        for c in (0, 1):
            trust = VerifyTrust() if version == "V2" else None
            counts = {"opportunities": 0, "used": 0, "verify_ok": 0, "retries": 0,
                      "skips": 0, "trust_reads": 0, "decision_changed": 0}
            js: list[float] = []
            for seed in seeds:
                for t, task in enumerate(tasks):
                    prefer = True
                    if trust is not None and t > 0 and t % BLOCK == 0:
                        read = trust.read()
                        counts["trust_reads"] += 1
                        prefer = read["prefer_verify"]
                        if prefer:
                            counts["decision_changed"] += 1
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0
                              else initial.clone(online=False))
                    adj = Adj(policy, version, use_opportunity=prefer)
                    rec = run_episode(adj, task, structure, cfg, seed, policy_name=version)
                    for e in adj.events:
                        if e["event"] == "opportunity":
                            counts["opportunities"] += 1
                            counts["used"] += int(e["used"])
                        elif e["event"] == "verify_result" and e["ok"]:
                            counts["verify_ok"] += 1
                        elif e["event"] == "retry_verify":
                            counts["retries"] += 1
                        elif e["event"] == "skip_remaining":
                            counts["skips"] += 1
                    js.append(utility(rec, cfg.utility))
                    if trust is not None:
                        trust.update(rec.success, block=t // BLOCK)
            out["cells"][f"{version}_C{c}"] = {"counts": counts, "J": float(np.mean(js)),
                                               "trust_final": (trust.value if trust else None)}

    path = ROOT / "results" / "phase42-pilot" / "mechanismB.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
