#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复核：在线策略的 θ 是否跨种子累积（对阶段 3/3b 结果的潜在影响）。

问题：阶段 3 与 3b 的运行循环是 `for arm: for seed: run_sequence(online_policy, ...)`，
在线策略的 θ 会在种子之间累积更新，而冻结策略不会。这会让种子不再是独立重复，
并可能**高估**在线收益（后面的种子相当于多训练了一段）。

本脚本在 dev（阶段 3b 的 difficulty 条件）上比较：
- carryover：θ 跨种子累积（阶段 3/3b 的实际做法）；
- reset：每个种子从同一初始 θ 重新开始（正确做法）。

    C:\\Python313\\python.exe scripts\\phase3b_carryover_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.nonstationary import sequence_utilities, summarize_sequence  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def mean_j(records, utility) -> float:
    return float(sequence_utilities(records, utility).mean())


def main() -> int:
    base = load_env_config()
    exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp["experiments"]["phase3b_drift_boundary"]
    split = block["new_split"]
    cfg = with_split(base, split["name"], split["size"], split["seed_base"])
    structure = Structure.from_config(cfg)
    pattern = NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1)
    tasks = TaskGenerator(cfg, pattern=pattern).sample_many("dev", n=400)
    pilot = json.loads((ROOT / "results" / "phase2-pilot" / "pilot.json").read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    val = TaskGenerator(cfg).sample_many("val", n=400, offset=200)
    initial = train_adaptive(cfg, structure, val, episodes=200, seed=0,
                             **selected["adaptive_contextual"])
    seeds = list(range(5))
    out = {"tasks": 400, "seeds": seeds, "modes": {}, "patterns": {}}

    patterns = {
        "cue_mapping": NonstationaritySpec("periodic_switch", 40, "cue_permutation", 0),
        "difficulty": NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1),
        "budget": NonstationaritySpec("periodic_switch", 40, "budget_shift", 0, 0.6),
    }
    task_sets = {name: TaskGenerator(cfg, pattern=p).sample_many("dev", n=400)
                 for name, p in patterns.items()}

    for pat_name, pat in patterns.items():
        out["patterns"][pat_name] = {}
        for mode in ("carryover", "reset"):
            online = initial.clone(online=True, name="online")
            frozen = initial.clone(online=False, name="frozen")
            diffs = []
            for seed in seeds:
                if mode == "reset":
                    online = initial.clone(online=True, name="online")
                rec_on = run_sequence(online, task_sets[pat_name], structure, cfg, seed,
                                      policy_name="online")
                rec_fr = run_sequence(frozen, task_sets[pat_name], structure, cfg, seed,
                                      policy_name="frozen")
                diffs.append(mean_j(rec_on, cfg.utility) - mean_j(rec_fr, cfg.utility))
            out["patterns"][pat_name][mode] = {"diffs": diffs, "mean": float(np.mean(diffs))}
        out["patterns"][pat_name]["bias"] = (out["patterns"][pat_name]["carryover"]["mean"]
                                             - out["patterns"][pat_name]["reset"]["mean"])

    for mode in ("carryover", "reset"):
        online = initial.clone(online=True, name="online")
        frozen = initial.clone(online=False, name="frozen")
        diffs = []
        for seed in seeds:
            if mode == "reset":
                online = initial.clone(online=True, name="online")
            rec_online = run_sequence(online, tasks, structure, cfg, seed, policy_name="online")
            rec_frozen = run_sequence(frozen, tasks, structure, cfg, seed, policy_name="frozen")
            diffs.append(mean_j(rec_online, cfg.utility) - mean_j(rec_frozen, cfg.utility))
        out["modes"][mode] = {"diffs": diffs, "mean": float(np.mean(diffs))}

    out["difference"] = out["modes"]["carryover"]["mean"] - out["modes"]["reset"]["mean"]
    path = ROOT / "results" / "phase3b-audit" / "carryover.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
