#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3b pilot：三种漂移 × {冻结, 在线} 的交互（只用 dev，不碰 test3）。

设计要点（回应阶段 3 反馈 §三.4/§五）：

- 三种漂移条件**共享同一批任务**：同一份配置、同一个 task_id，只有漂移变换不同
  （`TaskGenerator(cfg, pattern=...)`）；
- 在线/冻结从同一个训练好的 θ 克隆，唯一差别是任务间是否更新；
- 交互量：`I = D_cue − D_other`，其中 `D_pattern = mean_J(online) − mean_J(frozen)`；
  `I < 0` 表示「在线收益在 cue 漂移下更大」；
- 全新 split `test3`（确认性用），dev 也来自新配置版本（不与阶段 3 混用）。

    C:\\Python313\\python.exe scripts/phase3b_pilot.py --out results/phase3b-pilot/pilot.json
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
from sse.config import NonstationaritySpec, load_env_config, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.nonstationary import summarize_sequence  # noqa: E402
from sse.evaluation.statistics import mean_ci  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def required_seeds(sd: float, delta_min: float, delta_eq: float, alpha: float, power: float) -> dict:
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) ** 2) * sd ** 2 / delta_min ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / delta_eq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq, "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 3b pilot（dev，三种漂移）")
    ap.add_argument("--out", default="results/phase3b-pilot/pilot.json")
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", type=int, default=400)
    args = ap.parse_args(argv)

    base = load_env_config()
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp_cfg["experiments"]["phase3b_drift_boundary"]
    split_spec = block["new_split"]
    cfg = with_split(base, split_spec["name"], split_spec["size"], split_spec["seed_base"])
    structure = Structure.from_config(cfg)
    metrics_cfg = block["metrics"]
    prereg = block["preregistration"]

    patterns = {
        name: NonstationaritySpec(
            mode=p["mode"], switch_every_tasks=p["switch_every_tasks"], drift=p["drift"],
            difficulty_shift=p["difficulty_shift"], budget_factor=p.get("budget_factor", 1.0))
        for name, p in block["design"]["patterns"].items()
    }

    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    val_train = TaskGenerator(cfg).sample_many("val", n=400, offset=200)
    initial = train_adaptive(cfg, structure, val_train, episodes=200, seed=0,
                             **selected["adaptive_contextual"])

    arms = {
        "adaptive_frozen": initial.clone(online=False, name="adaptive_frozen"),
        "adaptive_online": initial.clone(online=True, name="adaptive_online"),
        "fix_pipeline": build_arm("fix_pipeline", selected["fix_pipeline"]),
    }

    per_seed: dict[str, dict[str, dict[int, float]]] = {}
    out: dict = {"config_hash": cfg.hash, "new_split": split_spec,
                 "patterns": {k: vars(v) for k, v in patterns.items()},
                 "n_tasks": args.tasks, "seeds": args.seeds,
                 "arms": {}, "interactions": {}, "power": {}}

    for pattern_name, pattern in patterns.items():
        tasks = TaskGenerator(cfg, pattern=pattern).sample_many("dev", n=args.tasks)
        for arm_name, policy in arms.items():
            for seed in range(args.seeds):
                records = run_sequence(policy, tasks, structure, cfg, seed, policy_name=arm_name)
                stats = summarize_sequence(records, cfg.utility, pattern.switch_every_tasks,
                                           ref=metrics_cfg["ref"], window=metrics_cfg["window"],
                                           eps=metrics_cfg["recovery_epsilon"],
                                           recovery_window=metrics_cfg["recovery_window"],
                                           step=metrics_cfg["recovery_step"])
                key = f"{pattern_name}:{arm_name}"
                for metric, value in stats.items():
                    if isinstance(value, (int, float)):
                        per_seed.setdefault(key, {}).setdefault(metric, {})[seed] = float(value)

    # 每臂 × 模式的汇总与配对差
    for pattern_name in patterns:
        for arm_name in arms:
            vals = per_seed[f"{pattern_name}:{arm_name}"]
            out["arms"][f"{pattern_name}:{arm_name}"] = {
                "mean_J": mean_ci(list(vals["mean_J"].values()), seed=0),
                "SR": float(np.mean(list(vals["SR"].values()))),
                "recovery": float(np.mean(list(vals["mean_recovery"].values()))),
                "censoring": float(np.mean(list(vals["censoring_rate"].values()))),
            }

    diffs: dict[str, list[float]] = {}
    for pattern_name in patterns:
        frozen = per_seed[f"{pattern_name}:adaptive_frozen"]["mean_J"]
        online = per_seed[f"{pattern_name}:adaptive_online"]["mean_J"]
        diffs[pattern_name] = [online[s] - frozen[s] for s in range(args.seeds)]
        out["interactions"].setdefault(pattern_name, {})["online_minus_frozen"] = \
            mean_ci(diffs[pattern_name], seed=0)

    for other in ("difficulty", "budget"):
        label = f"cue_vs_{other}"
        interaction = [diffs["cue_mapping"][s] - diffs[other][s] for s in range(args.seeds)]
        out["interactions"][label] = {
            "interaction": mean_ci(interaction, seed=1),
            "sd": float(np.std(interaction, ddof=1)),
        }

    sds = [out["interactions"][f"cue_vs_{o}"]["sd"] for o in ("difficulty", "budget")]
    sd = max(sds)
    out["power"] = {
        "primary": "interaction (cue vs difficulty / cue vs budget)",
        "sd_interaction": sd,
        "delta_min_interaction": prereg["delta_min_interaction"],
        "delta_eq_interaction": prereg["delta_eq_interaction"],
        "alpha": prereg["alpha"], "power": prereg["power"],
        "required_seeds": required_seeds(sd, prereg["delta_min_interaction"],
                                         prereg["delta_eq_interaction"],
                                         prereg["alpha"], prereg["power"]),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["interactions"], ensure_ascii=False, indent=2))
    print(json.dumps(out["power"], ensure_ascii=False, indent=2))
    print(f"\n写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
