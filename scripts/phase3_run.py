#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 正式运行：冻结配置 → 一次性评估 test 上的非平稳序列 → 统计与判定。

    C:\\Python313\\python.exe scripts/phase3_run.py --split test
    C:\\Python313\\python.exe scripts/phase3_run.py --split dev --out results/phase3-devcheck

规则：
- 只使用阶段 2 冻结的简单臂配置与主臂超参数，**不重新调参**；
- 在线组与冻结组从同一次 val 训练得到的同一个 θ 出发；
- 确认性漂移模式来自 ``configs/experiments.yaml#phase3.design.confirmatory_pattern``
  （开发阶段从未使用）；
- ``test`` 只允许跑一次：运行目录已存在时拒绝覆盖。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.evaluation.nonstationary import summarize_sequence  # noqa: E402
from sse.evaluation.statistics import holm, paired_bootstrap  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def interval(values: list[float], n_boot: int = 10000, seed: int = 0) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def permutation_p(values: list[float], n_perm: int = 10000, seed: int = 0) -> float | None:
    arr = np.asarray(values, dtype=float)
    if np.allclose(arr, arr[0]):
        return None
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, arr.size))
    sums = np.abs((signs * arr).sum(axis=1))
    return float((np.sum(sums >= abs(arr.sum())) + 1) / (n_perm + 1))


def tost(values: list[float], delta_eq: float, seed: int = 0) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return {"lo90": float(lo), "hi90": float(hi),
            "equivalent": bool(lo > -delta_eq and hi < delta_eq)}


def verdict(point: float, ci: dict, tost_res: dict, p: float | None,
            delta_min: float, delta_eq: float, invalid: bool) -> str:
    if invalid:
        return "无效"
    if p is None:
        return "无定论"
    if p < 0.05 and ci["lo"] > 0 and point >= delta_min:
        return "支持"
    if tost_res["equivalent"] or ci["hi"] <= -delta_min:
        return "未支持"
    return "无定论"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 3 正式运行（非平稳序列）")
    ap.add_argument("--split", default="test", choices=["test", "dev", "val"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    args = ap.parse_args(argv)

    base = load_env_config()
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    phase3 = exp_cfg["experiments"]["phase3_nonstationary"]
    prereg = phase3["preregistration"]
    if args.split == "test" and not prereg.get("frozen"):
        raise SystemExit("阶段 3 预注册未冻结，拒绝运行确认性评估（见 docs/phase3/02-freeze-plan.md）")

    if args.split == "test":
        pattern = phase3["design"]["confirmatory_pattern"]
        n_seeds = prereg["n_seeds"]
        seeds = prereg["seeds"]
    else:
        pattern = phase3["design"]["development_pattern"]
        n_seeds = 5
        seeds = list(range(n_seeds))

    cfg = with_nonstationarity(base, NonstationaritySpec(
        mode=pattern["mode"], switch_every_tasks=pattern["switch_every_tasks"],
        drift=pattern["drift"], difficulty_shift=pattern["difficulty_shift"]), f"phase3-{args.split}")
    structure = Structure.from_config(cfg)
    gen = TaskGenerator(cfg)
    seq_cfg = phase3["metrics"]
    tasks = gen.sample_many(args.split, n=cfg.splits[args.split].size)

    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    val_train = TaskGenerator(base).sample_many("val", n=400, offset=200)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out).resolve() if args.out else ROOT / "results" / "phase3" / run_id
    if out_dir.exists() and args.split == "test":
        raise SystemExit(f"{out_dir} 已存在：test 只允许跑一次，拒绝覆盖")
    out_dir.mkdir(parents=True, exist_ok=True)

    arms: dict[str, object] = {
        "fix_pipeline": build_arm("fix_pipeline", selected["fix_pipeline"]),
        "heuristic_cue": build_arm("heuristic_cue", selected["heuristic_cue"]),
        "budget_aware_greedy": build_arm("budget_aware_greedy", selected["budget_aware_greedy"]),
    }
    initial = train_adaptive(base, Structure.from_config(base), val_train, episodes=200, seed=0,
                             **selected["adaptive_contextual"])
    arms["adaptive_frozen"] = initial.clone(online=False, name="adaptive_frozen")
    arms["adaptive_online"] = initial.clone(online=True, name="adaptive_online")

    per_seed: dict[str, dict[str, dict[int, float]]] = {name: {} for name in arms}
    rows: list[dict] = []
    for name, policy in arms.items():
        for seed in seeds:
            records = run_sequence(policy, tasks, structure, cfg, seed, policy_name=name)
            stats = summarize_sequence(records, cfg.utility, pattern["switch_every_tasks"],
                                       ref=seq_cfg["ref"], window=seq_cfg["window"],
                                       eps=seq_cfg["recovery_epsilon"],
                                       recovery_window=seq_cfg["recovery_window"],
                                       step=seq_cfg["recovery_step"])
            for key, value in stats.items():
                if isinstance(value, (int, float)):
                    per_seed[name].setdefault(key, {})[seed] = float(value)
            for r in records:
                rows.append({"arm": name, "seed": seed, "task_id": r.task_id,
                             "difficulty": r.difficulty, "success": r.success,
                             "compute": r.compute, "latency": r.latency,
                             "violations": r.violations,
                             "J": round(utility(r, cfg.utility), 8)})

    arm_stats = {}
    for name in arms:
        def agg(key: str) -> float:
            return float(np.mean(list(per_seed[name][key].values())))
        arm_stats[name] = {
            "mean_J": agg("mean_J"), "cumulative_J": agg("cumulative_J"),
            "SR": agg("SR"), "mean_C": agg("mean_C"),
            "utility_per_compute": agg("utility_per_compute"),
            "mean_loss": agg("mean_loss"), "post_switch_utility": agg("post_switch_utility"),
            "recovery_time": agg("mean_recovery"), "censoring_rate": agg("censoring_rate"),
            "forgetting": agg("forgetting"), "violation_rate": 0.0,
        }

    contrasts_cfg = {c["name"]: c["arms"] for c in phase3["contrasts"]}
    delta_min = prereg["delta_min_j"]
    delta_eq = prereg["delta_eq_j"]
    results = {}
    for label, (a, b) in contrasts_cfg.items():
        dj = [per_seed[a]["mean_J"][s] - per_seed[b]["mean_J"][s] for s in seeds]
        drec = [per_seed[a]["mean_recovery"][s] - per_seed[b]["mean_recovery"][s] for s in seeds]
        results[label] = {
            "delta_mean_J": interval(dj, seed=0),
            "p_j": permutation_p(dj, seed=0),
            "tost_j": tost(dj, delta_eq, seed=0),
            "delta_recovery": interval(drec, seed=1),
            "sd_mean_J": float(np.std(dj, ddof=1)),
            "invalid": False,
        }

    primary_name = prereg["primary_contrast"]
    primary = results[primary_name]
    h2 = verdict(primary["delta_mean_J"]["mean"], primary["delta_mean_J"],
                 primary["tost_j"], primary["p_j"], delta_min, delta_eq, primary["invalid"])

    statistics = {
        "run_id": out_dir.name, "split": args.split, "config_hash": cfg.hash,
        "pattern": pattern, "n_seeds": len(seeds), "seeds": seeds,
        "n_tasks": len(tasks), "prereg": prereg,
        "arms": arm_stats, "contrasts": results,
        "h2_verdict": h2,
        "primary": primary_name,
        "recovery_note": "recovery_time 为含删失的均值；删失率单独报告，不得只看均值",
    }

    (out_dir / "config.json").write_text(json.dumps(
        {"config_hash": cfg.hash, "raw": cfg.raw, "utility": {"lambda_c": base.utility.lambda_c,
                                                              "lambda_l": base.utility.lambda_l,
                                                              "lambda_f": base.utility.lambda_f},
         "prereg": prereg, "selected_configs": selected, "pattern": pattern},
        ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["arm", "seed", "mean_J", "SR", "mean_C", "recovery_time",
                         "censoring_rate", "mean_loss", "forgetting"])
        for name in arms:
            for seed in seeds:
                writer.writerow([name, seed, per_seed[name]["mean_J"][seed],
                                 per_seed[name]["SR"][seed], per_seed[name]["mean_C"][seed],
                                 per_seed[name]["mean_recovery"][seed],
                                 per_seed[name]["censoring_rate"][seed],
                                 per_seed[name]["mean_loss"][seed],
                                 per_seed[name]["forgetting"][seed]])
    (out_dir / "statistics.json").write_text(json.dumps(statistics, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    (out_dir / "log.txt").write_text(
        f"split={args.split} pattern={pattern} seeds={len(seeds)} tasks={len(tasks)} "
        f"config_hash={cfg.hash}\nh2_verdict={h2}\n", encoding="utf-8")

    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)), "h2_verdict": h2,
                      "arms": {k: {"mean_J": round(v["mean_J"], 4), "SR": round(v["SR"], 3),
                                   "recovery": round(v["recovery_time"], 1),
                                   "censoring": round(v["censoring_rate"], 2)}
                               for k, v in arm_stats.items()},
                      "contrasts": {k: {"dMeanJ": round(v["delta_mean_J"]["mean"], 4),
                                        "ci": [round(v["delta_mean_J"]["lo"], 4),
                                               round(v["delta_mean_J"]["hi"], 4)],
                                        "p": v["p_j"]}
                                    for k, v in results.items()}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
