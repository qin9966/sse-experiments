#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 1 的 pilot：在 dev 上测量各臂与头寸，用于校准记录与阶段 1 报告。

只跑 dev，不碰 test（docs/phase0/04 §2.2 的留出规则）。输出 JSON 到 stdout，
由调用方决定是否归档。

    C:\\Python313\\python.exe scripts/phase1_pilot.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.baseline_agent import baseline_arms  # noqa: E402
from sse.agents.runner import run_many, run_oracle_many  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import load_env_config  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import summarize  # noqa: E402
from sse.experiments.smoke import headroom  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 1 pilot（仅 dev）")
    ap.add_argument("--tasks", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-episodes", type=int, default=400)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_env_config()
    structure = Structure.from_config(cfg)
    gen = TaskGenerator(cfg)
    tasks = gen.sample_many("dev", n=args.tasks)

    result: dict = {"config_hash": cfg.hash, "split": "dev", "n_tasks": args.tasks,
                    "seeds": args.seeds, "arms": {}, "headroom": None}

    for name, policy in baseline_arms(cfg, structure).items():
        records = []
        for seed in range(args.seeds):
            records.extend(run_many(policy, tasks, structure, cfg, seed=seed, policy_name=name))
        result["arms"][name] = summarize(records, cfg.utility)

    result["arms"]["oracle"] = summarize(run_oracle_many(tasks, structure, cfg), cfg.utility)

    val_tasks = gen.sample_many("val", n=300)
    adaptive = train_adaptive(cfg, structure, val_tasks, episodes=args.train_episodes, seed=0,
                              learning_rate=0.1, l2=0.0, max_depth=2)
    adaptive_records = []
    for seed in range(args.seeds):
        adaptive_records.extend(run_many(adaptive, tasks, structure, cfg, seed=seed,
                                         policy_name="adaptive_contextual"))
    result["arms"]["adaptive_contextual"] = summarize(adaptive_records, cfg.utility)
    result["adaptive_params"] = adaptive.params()

    result["headroom"] = headroom(cfg, structure, tasks)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
