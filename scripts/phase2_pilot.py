#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 的 pilot：统一调参 + 配对变异估计 + 样本量重算（不碰 test）。

对应反馈意见的四步：
1. 冻结实验定义（本脚本只读配置，不写回）；
2. 用允许的开发划分（val 调参、dev 评估）估计配对效应与变异；
3. 按 24 格调参预算统一调参，并记录全部尝试；
4. 输出可供人工审核的样本量与冻结前计划所需数字。

主臂 = ``adaptive_contextual``（200 episode × 24 配置 = 4,800 次运行，与简单臂调参等量）；
敏感性臂 = ``adaptive_full_budget``（5000 episode），用于回答「结论是否依赖训练量」。

    C:\\Python313\\python.exe scripts/phase2_pilot.py --out results/phase2-pilot/pilot.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.agents.runner import run_many  # noqa: E402
from sse.config import load_env_config  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import summarize  # noqa: E402
from sse.evaluation.statistics import mean_ci, paired_bootstrap  # noqa: E402
from sse.experiments.tuning import (build_arm, load_tuning_config, tune_adaptive,
                                    tune_simple_arm)  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def required_seeds(sd: float, delta_min: float, delta_eq: float, alpha: float, power: float) -> dict:
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) ** 2) * sd ** 2 / delta_min ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / delta_eq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq,
            "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def j_of(records, utility) -> float:
    return float(np.mean([r.success - utility.lambda_c * r.compute
                          - utility.lambda_l * r.latency - utility.lambda_f * r.violations
                          for r in records]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 2 pilot（val 调参、dev 估计）")
    ap.add_argument("--out", default="results/phase2-pilot/pilot.json")
    ap.add_argument("--dev-tasks", type=int, default=400)
    ap.add_argument("--dev-seeds", type=int, default=10)
    ap.add_argument("--tune-tasks", type=int, default=200)
    ap.add_argument("--tune-seeds", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=200, help="主臂训练 episode 数")
    ap.add_argument("--full-episodes", type=int, default=5000, help="敏感性臂训练 episode 数")
    args = ap.parse_args(argv)

    cfg = load_env_config()
    structure = Structure.from_config(cfg)
    gen = TaskGenerator(cfg)
    tuning = load_tuning_config()
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    prereg = exp_cfg["pre_registration"]

    # val 内再切：前 200 个任务用于评估配置，后 400 个用于自适应训练（避免在评估任务上训练）
    val_eval = gen.sample_many("val", n=args.tune_tasks, offset=0)
    val_train = gen.sample_many("val", n=400, offset=200)
    dev_tasks = gen.sample_many("dev", n=args.dev_tasks)

    result: dict = {
        "config_hash": cfg.hash,
        "splits": {"tune_eval": f"val[0:{args.tune_tasks}]",
                   "adaptive_train": "val[200:600]",
                   "pilot_measure": "dev"},
        "budgets": {"tuning_configs": tuning["tuning"]["n_eval_max"],
                    "tuning_tasks": tuning["tuning"]["tasks_per_eval"],
                    "adaptive_primary_episodes": args.episodes,
                    "adaptive_full_episodes": args.full_episodes},
        "tuning": {}, "arms": {}, "contrasts": {}, "power": {},
    }

    grids = {arm["id"]: arm.get("tuning_grid") or {} for arm in tuning["arms"]}
    selected: dict[str, dict] = {}

    for arm_id in ("fix_pipeline", "heuristic_cue", "budget_aware_greedy"):
        best, trials = tune_simple_arm(cfg, structure, arm_id, grids[arm_id], val_eval,
                                       seeds=range(args.tune_seeds))
        selected[arm_id] = best
        result["tuning"][arm_id] = {"selected": best, "n_trials": len(trials),
                                    "trials": [{"params": t.params, "mean_j": t.mean_j, "sr": t.sr}
                                               for t in trials]}

    for arm_id, episodes in (("adaptive_contextual", args.episodes),
                             ("adaptive_full_budget", args.full_episodes)):
        best, trials, _ = tune_adaptive(cfg, structure, grids[arm_id], val_eval, val_train,
                                        episodes, seeds=range(args.tune_seeds))
        selected[arm_id] = best
        result["tuning"][arm_id] = {
            "selected": best, "n_trials": len(trials), "episodes": episodes,
            "trials": [{"params": t.params, "mean_j": t.mean_j, "sr": t.sr} for t in trials],
        }

    # ---- 选中配置的臂 ----
    arms: dict[str, object] = {}
    for arm_id in ("fix_pipeline", "heuristic_cue", "budget_aware_greedy"):
        arms[arm_id] = build_arm(arm_id, selected[arm_id])
    arms["adaptive_contextual"] = train_adaptive(cfg, structure, val_train,
                                                 episodes=args.episodes, seed=0,
                                                 **selected["adaptive_contextual"])
    arms["adaptive_full_budget"] = train_adaptive(cfg, structure, val_train,
                                                  episodes=args.full_episodes, seed=0,
                                                  **selected["adaptive_full_budget"])

    # ---- dev 上的配对测量 ----
    records: dict[tuple[str, int], list] = {}
    for name, policy in arms.items():
        rows = []
        for seed in range(args.dev_seeds):
            seed_rows = run_many(policy, dev_tasks, structure, cfg, seed=seed, policy_name=name)
            records[(name, seed)] = seed_rows
            rows.extend(seed_rows)
        result["arms"][name] = summarize(rows, cfg.utility)

    contrasts = {
        "ada_minus_fix": ("adaptive_contextual", "fix_pipeline"),
        "ada_minus_budget_aware": ("adaptive_contextual", "budget_aware_greedy"),
        "ada_minus_heur": ("adaptive_contextual", "heuristic_cue"),
        "full_minus_fix": ("adaptive_full_budget", "fix_pipeline"),
    }
    for label, (a_name, b_name) in contrasts.items():
        diffs_j, diffs_sr = [], []
        for seed in range(args.dev_seeds):
            ra, rb = records[(a_name, seed)], records[(b_name, seed)]
            diffs_j.append(j_of(ra, cfg.utility) - j_of(rb, cfg.utility))
            diffs_sr.append(float(np.mean([r.success for r in ra]) - np.mean([r.success for r in rb])))
        result["contrasts"][label] = {
            "delta_j": mean_ci(diffs_j, seed=0),
            "delta_sr": mean_ci(diffs_sr, seed=0),
            "sd_j": float(np.std(diffs_j, ddof=1)),
            "sd_sr": float(np.std(diffs_sr, ddof=1)),
            "bootstrap_j": paired_bootstrap(diffs_j, seed=0),
        }

    primary = result["contrasts"]["ada_minus_fix"]
    result["power"] = {
        "rule": "n = ceil(1.2 * max(n_significance, n_tost))",
        "primary_endpoint": "E_J",
        "primary_contrast": "ada_minus_fix",
        "sd_j_estimate": primary["sd_j"],
        "sd_sr_estimate": primary["sd_sr"],
        "delta_min_j": prereg["delta_min_j"], "delta_eq_j": prereg["delta_eq_j"],
        "delta_min_sr": prereg["delta_min_sr"], "delta_eq_sr": prereg["delta_eq_sr"],
        "alpha": prereg["alpha"], "power": prereg["power"],
        "required_seeds_J": required_seeds(primary["sd_j"], prereg["delta_min_j"],
                                           prereg["delta_eq_j"], prereg["alpha"], prereg["power"]),
        "required_seeds_SR": required_seeds(primary["sd_sr"], prereg["delta_min_sr"],
                                            prereg["delta_eq_sr"], prereg["alpha"], prereg["power"]),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "arms": {k: {"SR": round(v["SR"], 4), "E_J": round(v["E_J"], 4), "E_C": round(v["E_C"], 3)}
                 for k, v in result["arms"].items()},
        "contrasts": {k: {"dJ": round(v["delta_j"]["mean"], 4),
                          "ci": [round(v["delta_j"]["lo"], 4), round(v["delta_j"]["hi"], 4)],
                          "sd_j": round(v["sd_j"], 4),
                          "dSR": round(v["delta_sr"]["mean"], 4)}
                      for k, v in result["contrasts"].items()},
        "power": result["power"],
    }, ensure_ascii=False, indent=2))
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
