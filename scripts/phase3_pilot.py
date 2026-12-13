#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 pilot：非平稳序列上的在线 vs 冻结对照（只用 dev，不碰 test）。

设计（feedback §五）：
- 在线组与冻结组从**同一次 val 训练得到的同一 θ** 出发，唯一差别是任务之间是否更新；
- 指标：切换后损失（主）、恢复时间、删失率、遗忘、累计效用、每单位成本效用；
- 开发模式（cue_permutation / 50）用于 pilot；确认性模式（difficulty_shift / 40）**不在开发阶段使用**。

    C:\\Python313\\python.exe scripts/phase3_pilot.py --out results/phase3-pilot/pilot.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import summarize  # noqa: E402
from sse.evaluation.nonstationary import summarize_sequence  # noqa: E402
from sse.evaluation.statistics import mean_ci  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.experiments.tuning import build_arm, load_tuning_config  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def required_seeds(sd: float, delta_min: float, delta_eq: float, alpha: float, power: float) -> dict:
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) ** 2) * sd ** 2 / delta_min ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / delta_eq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq, "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 3 pilot（dev 序列）")
    ap.add_argument("--out", default="results/phase3-pilot/pilot.json")
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", type=int, default=400)
    args = ap.parse_args(argv)

    base = load_env_config()
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    phase3 = exp_cfg["experiments"]["phase3_nonstationary"]
    pattern = phase3["design"]["development_pattern"]
    metrics_cfg = phase3["metrics"]
    prereg = phase3["preregistration"]

    cfg = with_nonstationarity(base, NonstationaritySpec(
        mode=pattern["mode"], switch_every_tasks=pattern["switch_every_tasks"],
        drift=pattern["drift"], difficulty_shift=pattern["difficulty_shift"]), "phase3-dev")
    structure = Structure.from_config(cfg)
    gen = TaskGenerator(cfg)
    tasks = gen.sample_many("dev", n=args.tasks)

    # 阶段 2 冻结的简单臂配置 + 自适应主臂超参数
    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada_params = selected["adaptive_contextual"]
    val_train = gen.sample_many("val", n=400, offset=200)

    arms: dict[str, object] = {
        "fix_pipeline": build_arm("fix_pipeline", selected["fix_pipeline"]),
        "heuristic_cue": build_arm("heuristic_cue", selected["heuristic_cue"]),
        "budget_aware_greedy": build_arm("budget_aware_greedy", selected["budget_aware_greedy"]),
    }
    # 同一初始策略 → 在线/冻结两个副本
    initial = train_adaptive(cfg, structure, val_train, episodes=200, seed=0, **ada_params)
    arms["adaptive_frozen"] = initial.clone(online=False, name="adaptive_frozen")
    arms["adaptive_online"] = initial.clone(online=True, name="adaptive_online")

    result: dict = {"config_hash": cfg.hash, "pattern": pattern, "n_tasks": args.tasks,
                    "seeds": args.seeds, "arms": {}, "per_seed": {}, "contrasts": {}, "power": {}}
    per_seed: dict[str, dict[str, dict[int, float]]] = {}

    for name, policy in arms.items():
        per_seed[name] = {}
        t0 = time.perf_counter()
        for seed in range(args.seeds):
            records = run_sequence(policy, tasks, structure, cfg, seed, policy_name=name)
            stats = summarize_sequence(records, cfg.utility, pattern["switch_every_tasks"],
                                       ref=metrics_cfg["ref"], window=metrics_cfg["window"],
                                       eps=metrics_cfg["recovery_epsilon"],
                                       recovery_window=metrics_cfg["recovery_window"],
                                       step=metrics_cfg["recovery_step"])
            for key, value in stats.items():
                if isinstance(value, (int, float)):
                    per_seed[name].setdefault(key, {})[seed] = float(value)
        elapsed = time.perf_counter() - t0
        result["arms"][name] = {
            "mean_loss": mean_ci(list(per_seed[name]["mean_loss"].values()), seed=0),
            "post_switch_utility": mean_ci(list(per_seed[name]["post_switch_utility"].values()), seed=1),
            "mean_pre": float(np.mean(list(per_seed[name]["mean_pre"].values()))),
            "mean_recovery": mean_ci(list(per_seed[name]["mean_recovery"].values()), seed=1),
            "censoring_rate": float(np.mean(list(per_seed[name]["censoring_rate"].values()))),
            "forgetting": float(np.mean(list(per_seed[name]["forgetting"].values()))),
            "cumulative_J": float(np.mean(list(per_seed[name]["cumulative_J"].values()))),
            "mean_J": float(np.mean(list(per_seed[name]["mean_J"].values()))),
            "utility_per_compute": float(np.mean(list(per_seed[name]["utility_per_compute"].values()))),
            "mean_C": float(np.mean(list(per_seed[name]["mean_C"].values()))),
            "SR": float(np.mean(list(per_seed[name]["SR"].values()))),
            "wallclock_s": elapsed / args.seeds,
        }

    result["per_seed"] = {name: {key: {str(k): v for k, v in values.items()}
                                 for key, values in metrics.items()}
                          for name, metrics in per_seed.items()}

    for label, a, b in (
        ("online_minus_frozen", "adaptive_online", "adaptive_frozen"),
        ("online_minus_fix", "adaptive_online", "fix_pipeline"),
        ("frozen_minus_fix", "adaptive_frozen", "fix_pipeline"),
    ):
        d_loss = [per_seed[a]["mean_loss"][s] - per_seed[b]["mean_loss"][s] for s in range(args.seeds)]
        d_post = [per_seed[a]["post_switch_utility"][s] - per_seed[b]["post_switch_utility"][s]
                  for s in range(args.seeds)]
        d_meanj = [per_seed[a]["mean_J"][s] - per_seed[b]["mean_J"][s] for s in range(args.seeds)]
        d_rec = [per_seed[a]["mean_recovery"][s] - per_seed[b]["mean_recovery"][s] for s in range(args.seeds)]
        result["contrasts"][label] = {
            "delta_loss": mean_ci(d_loss, seed=0),
            "delta_post": mean_ci(d_post, seed=1),
            "delta_mean_J": mean_ci(d_meanj, seed=2),
            "delta_recovery": mean_ci(d_rec, seed=3),
            "sd_loss": float(np.std(d_loss, ddof=1)),
            "sd_post": float(np.std(d_post, ddof=1)),
            "sd_mean_J": float(np.std(d_meanj, ddof=1)),
            "sd_recovery": float(np.std(d_rec, ddof=1)),
        }

    primary = result["contrasts"]["online_minus_frozen"]
    candidates = {
        "post_switch_loss(higher=online 损失更大)": (primary["sd_loss"], prereg["delta_min_loss"],
                                                    prereg["delta_eq_loss"]),
        "post_switch_utility(higher=better)": (primary["sd_post"], prereg["delta_min_loss"],
                                              prereg["delta_eq_loss"]),
        "cumulative_mean_J(higher=better)": (primary["sd_mean_J"], prereg["delta_min_loss"],
                                             prereg["delta_eq_loss"]),
    }
    result["power"] = {
        "primary_contrast": "online_minus_frozen",
        "candidates": {name: {"sd": sd, "delta_min": dmin, "delta_eq": deq,
                              "required_seeds": required_seeds(sd, dmin, deq, prereg["alpha"], prereg["power"])}
                       for name, (sd, dmin, deq) in candidates.items()},
        "alpha": prereg["alpha"], "power": prereg["power"],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "arms": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                     for kk, vv in v.items() if kk in ("mean_loss", "post_switch_utility",
                                                       "mean_pre", "mean_recovery", "censoring_rate",
                                                       "forgetting", "utility_per_compute", "SR")}
                 for k, v in result["arms"].items()},
        "contrasts": {k: {"delta_loss": round(v["delta_loss"]["mean"], 4),
                          "ci_loss": [round(v["delta_loss"]["lo"], 4), round(v["delta_loss"]["hi"], 4)],
                          "delta_post": round(v["delta_post"]["mean"], 4),
                          "ci_post": [round(v["delta_post"]["lo"], 4), round(v["delta_post"]["hi"], 4)],
                          "delta_mean_J": round(v["delta_mean_J"]["mean"], 4),
                          "ci_mean_J": [round(v["delta_mean_J"]["lo"], 4), round(v["delta_mean_J"]["hi"], 4)],
                          "sd_post": round(v["sd_post"], 4), "sd_mean_J": round(v["sd_mean_J"], 4)}
                      for k, v in result["contrasts"].items()},
        "power": result["power"],
    }, ensure_ascii=False, indent=2))
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
