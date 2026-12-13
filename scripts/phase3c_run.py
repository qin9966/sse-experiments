#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3c：可观测性 × 在线更新（机制检验）。

    C:\\Python313\\python.exe scripts\\phase3c_run.py --split dev --seeds 5 --out results/phase3c-pilot/pilot.json
    C:\\Python313\\python.exe scripts\\phase3c_run.py --split test4

操纵：遮蔽 `difficulty_estimate`（置常量 3），任务目标/难度/预算不变；遮蔽只改变调度器
看到的字段，且不改变任务哈希（`_build` 的哈希排除 `observation`）。
主检验：`(online − frozen | masked) − (online − frozen | full) > 0`（遮蔽后在线收益更大）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_observation_mask, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.evaluation.nonstationary import summarize_sequence  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def interval(values, seed=0) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def permutation_p(values, seed=0) -> float | None:
    arr = np.asarray(values, dtype=float)
    if np.allclose(arr, arr[0]):
        return None
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(10000, arr.size))
    sums = np.abs((signs * arr).sum(axis=1))
    return float((np.sum(sums >= abs(arr.sum())) + 1) / 10001)


def tost(values, delta_eq: float, seed=0) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return {"lo90": float(lo), "hi90": float(hi),
            "equivalent": bool(lo > -delta_eq and hi < delta_eq)}


def required_seeds(sd: float, dmin: float, deq: float, alpha: float, power: float) -> dict:
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) ** 2) * sd ** 2 / dmin ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / deq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq, "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 3c 运行（可观测性 × 在线更新）")
    ap.add_argument("--split", default="test4")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    args = ap.parse_args(argv)

    base = load_env_config()
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp_cfg["experiments"]["phase3c_observability"]
    prereg = block["preregistration"]
    confirmatory = args.split == "test4"
    if confirmatory and not prereg.get("frozen"):
        raise SystemExit("阶段 3c 预注册未冻结，拒绝运行确认性评估")

    split_spec = block["new_split"]
    cfg = with_split(base, split_spec["name"], split_spec["size"], split_spec["seed_base"])
    masks = {name: tuple(spec.get("mask", [])) for name, spec in block["design"]["observability"].items()}
    cfgs = {"full": cfg}
    for name, mask in masks.items():
        if mask:
            cfgs[name] = with_observation_mask(cfg, mask, label=name)

    drift = block["design"]["drift"]
    pattern = NonstationaritySpec(
        mode=drift["mode"], switch_every_tasks=drift["switch_every_tasks"], drift=drift["drift"],
        difficulty_shift=drift["difficulty_shift"], budget_factor=drift.get("budget_factor", 1.0))
    metrics_cfg = block["metrics"]
    structure = Structure.from_config(cfg)
    seeds = list(range(args.seeds)) if args.seeds else (prereg["seeds"] if confirmatory else list(range(5)))
    tasks = TaskGenerator(cfg, pattern=pattern).sample_many(args.split)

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

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out).resolve() if args.out else ROOT / "results" / "phase3c" / run_id
    if confirmatory and out_dir.exists():
        raise SystemExit(f"{out_dir} 已存在：test4 只允许跑一次")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    per_seed: dict[str, dict[int, float]] = {}
    rows: list[dict] = []
    for condition, ccfg in cfgs.items():
        for arm_name, base_policy in arms.items():
            for seed in seeds:
                # 每个种子从**同一初始策略**重新开始：避免在线组的 θ 跨种子累积
                policy = base_policy.clone(online=base_policy.online, name=arm_name) \
                    if hasattr(base_policy, "clone") else base_policy
                records = run_sequence(policy, tasks, structure, ccfg, seed, policy_name=arm_name)
                stats = summarize_sequence(records, ccfg.utility, pattern.switch_every_tasks,
                                           ref=metrics_cfg["ref"], window=metrics_cfg["window"],
                                           eps=metrics_cfg["recovery_epsilon"],
                                           recovery_window=metrics_cfg["recovery_window"],
                                           step=metrics_cfg["recovery_step"])
                per_seed[f"{condition}:{arm_name}"] = per_seed.get(f"{condition}:{arm_name}", {})
                per_seed[f"{condition}:{arm_name}"][seed] = stats["mean_J"]
                for r in records:
                    rows.append({"condition": condition, "arm": arm_name, "seed": seed,
                                 "task_id": r.task_id, "success": r.success,
                                 "compute": r.compute, "latency": r.latency,
                                 "violations": r.violations, "J": round(utility(r, ccfg.utility), 8)})

    diffs = {}
    for condition in cfgs:
        diffs[condition] = [per_seed[f"{condition}:adaptive_online"][s]
                            - per_seed[f"{condition}:adaptive_frozen"][s] for s in seeds]
    interaction = [diffs["masked"][i] - diffs["full"][i] for i in range(len(seeds))]

    out = {"run_id": out_dir.name, "split": args.split, "config_hash": cfg.hash,
           "n_seeds": len(seeds), "n_tasks": len(tasks), "pattern": vars(pattern),
           "masks": {k: list(v) for k, v in masks.items()},
           "per_condition_diff": {c: interval(v, seed=0) for c, v in diffs.items()},
           "interaction": {"estimate": interval(interaction, seed=1),
                           "p": permutation_p(interaction, seed=1),
                           "tost": tost(interaction, prereg["delta_eq_interaction"], seed=1),
                           "sd": float(np.std(interaction, ddof=1))},
           "prereg": prereg}

    if not confirmatory:
        req = required_seeds(out["interaction"]["sd"], prereg["delta_min_interaction"],
                             prereg["delta_eq_interaction"], prereg["alpha"], prereg["power"])
        out["power"] = req

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "statistics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    import csv
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "log.txt").write_text(f"split={args.split} seeds={len(seeds)} config_hash={cfg.hash}\n",
                                     encoding="utf-8")
    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)),
                      "per_condition_diff": {c: {"mean": round(v["mean"], 4),
                                                 "ci": [round(v["lo"], 4), round(v["hi"], 4)]}
                                             for c, v in out["per_condition_diff"].items()},
                      "interaction": {"estimate": round(out["interaction"]["estimate"]["mean"], 4),
                                      "ci": [round(out["interaction"]["estimate"]["lo"], 4),
                                             round(out["interaction"]["estimate"]["hi"], 4)],
                                      "p": out["interaction"]["p"],
                                      "sd": round(out["interaction"]["sd"], 4)},
                      "power": out.get("power")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
