#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 的补充诊断：固定超参数、只训练量不同（反馈 §三.2）。

问题：阶段 2 报告说「训练更多反而更差，可能是过拟合」，但两臂的 lr/l2 也不同，
训练量与算法配置混杂。本脚本**固定 lr=0.10、l2=0.0（主臂配置）**，只改训练 episode 数，
分别在**训练任务、val 评估任务、dev** 上测 J，用来判断「更多训练是否更好」。

只用 val/dev（开发数据），不碰 test。

    C:\\Python313\\python.exe scripts/phase2_training_check.py --out results/phase2-training/training_curves.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.agents.runner import run_many  # noqa: E402
from sse.config import load_env_config  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import summarize  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def evaluate(policy, tasks, structure, cfg, seeds=(0, 1, 2)) -> dict:
    records = [r for seed in seeds for r in run_many(policy, tasks, structure, cfg, seed=seed,
                                                     policy_name="adaptive")]
    return summarize(records, cfg.utility)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="固定超参数、变训练量的诊断")
    ap.add_argument("--episodes", default="50,100,200,500,1000,2000,5000")
    ap.add_argument("--out", default="results/phase2-training/training_curves.json")
    args = ap.parse_args(argv)

    cfg = load_env_config()
    structure = Structure.from_config(cfg)
    gen = TaskGenerator(cfg)
    train_tasks = gen.sample_many("val", n=400, offset=200)
    val_tasks = gen.sample_many("val", n=200, offset=0)
    dev_tasks = gen.sample_many("dev", n=400)

    curve = []
    for episodes in [int(x) for x in args.episodes.split(",")]:
        policy = train_adaptive(cfg, structure, train_tasks, episodes=episodes, seed=0,
                                learning_rate=0.10, l2=0.0, max_depth=2, feature_mode="basic")
        curve.append({
            "episodes": episodes,
            "train": evaluate(policy, train_tasks, structure, cfg),
            "val": evaluate(policy, val_tasks, structure, cfg),
            "dev": evaluate(policy, dev_tasks, structure, cfg),
        })
        last = curve[-1]
        print(f"episodes={episodes:<5} train J={last['train']['E_J']:+.4f} "
              f"val J={last['val']['E_J']:+.4f} dev J={last['dev']['E_J']:+.4f} "
              f"train SR={last['train']['SR']:.3f} dev SR={last['dev']['SR']:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"fixed_hyperparameters": {"learning_rate": 0.10, "l2": 0.0,
                                                         "max_depth": 2, "feature_mode": "basic"},
                               "curve": curve}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
