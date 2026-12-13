#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3b 正式运行：3 种漂移 × {冻结, 在线} 的交互检验。

    C:\\Python313\\python.exe scripts\\phase3b_run.py --split test3
    C:\\Python313\\python.exe scripts\\phase3b_run.py --split dev --out results/phase3b-devcheck

规则：
- 只使用阶段 2 冻结的配置与主臂超参数，不重新调参；
- 三种漂移条件共享同一批任务（同一 task_id），只有漂移变换不同；
- 在线/冻结从同一 θ 克隆；
- 交互主族 2 个检验（cue vs difficulty、cue vs budget），Holm(2)；方向为负；
- ``test3`` 只允许跑一次：目录存在时拒绝覆盖。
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
from sse.config import NonstationaritySpec, load_env_config, with_split  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.evaluation.nonstationary import summarize_sequence  # noqa: E402
from sse.evaluation.statistics import holm  # noqa: E402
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


def permutation_p(values: list[float], seed: int = 0, n_perm: int = 10000) -> float | None:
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


def interaction_verdict(point: float, ci: dict, tost_res: dict, p: float | None,
                        delta_min: float, delta_eq: float, invalid: bool) -> str:
    if invalid:
        return "无效"
    if p is None:
        return "无定论"
    if p < 0.05 and ci["hi"] < 0 and point <= -delta_min:
        return "支持"
    if tost_res["equivalent"] or point >= delta_min:
        return "未支持"
    return "无定论"


def merge(verdicts: list[str]) -> str:
    order = {"无效": 0, "未支持": 1, "无定论": 2, "支持": 3}
    return sorted(verdicts, key=lambda v: order[v])[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 3b 正式运行")
    ap.add_argument("--split", default="test3")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    args = ap.parse_args(argv)

    base = load_env_config()
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp_cfg["experiments"]["phase3b_drift_boundary"]
    prereg = block["preregistration"]
    confirmatory = args.split == "test3"
    if confirmatory and not prereg.get("frozen"):
        raise SystemExit("阶段 3b 预注册未冻结，拒绝运行确认性评估")

    split_spec = block["new_split"]
    cfg = with_split(base, split_spec["name"], split_spec["size"], split_spec["seed_base"])
    structure = Structure.from_config(cfg)
    metrics_cfg = block["metrics"]

    patterns = {
        name: NonstationaritySpec(
            mode=p["mode"], switch_every_tasks=p["switch_every_tasks"], drift=p["drift"],
            difficulty_shift=p["difficulty_shift"], budget_factor=p.get("budget_factor", 1.0))
        for name, p in block["design"]["patterns"].items()
    }

    seeds = prereg["seeds"] if confirmatory else list(range(5))
    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    val_train = TaskGenerator(cfg).sample_many("val", n=400, offset=200)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out).resolve() if args.out else ROOT / "results" / "phase3b" / run_id
    if out_dir.exists() and confirmatory:
        raise SystemExit(f"{out_dir} 已存在：test3 只允许跑一次，拒绝覆盖")
    out_dir.mkdir(parents=True, exist_ok=True)

    initial = train_adaptive(cfg, structure, val_train, episodes=200, seed=0,
                             **selected["adaptive_contextual"])
    arms = {
        "adaptive_frozen": initial.clone(online=False, name="adaptive_frozen"),
        "adaptive_online": initial.clone(online=True, name="adaptive_online"),
        "fix_pipeline": build_arm("fix_pipeline", selected["fix_pipeline"]),
    }

    per_seed: dict[str, dict[str, dict[int, float]]] = {}
    rows: list[dict] = []
    for pattern_name, pattern in patterns.items():
        tasks = TaskGenerator(cfg, pattern=pattern).sample_many(args.split)
        for arm_name, policy in arms.items():
            for seed in seeds:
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
                for r in records:
                    rows.append({"pattern": pattern_name, "arm": arm_name, "seed": seed,
                                 "task_id": r.task_id, "success": r.success,
                                 "compute": r.compute, "latency": r.latency,
                                 "violations": r.violations, "J": round(utility(r, cfg.utility), 8)})

    arm_summary = {}
    for key, metrics in per_seed.items():
        arm_summary[key] = {
            "mean_J": interval(list(metrics["mean_J"].values()), seed=0),
            "SR": float(np.mean(list(metrics["SR"].values()))),
            "recovery": float(np.mean(list(metrics["mean_recovery"].values()))),
            "censoring": float(np.mean(list(metrics["censoring_rate"].values()))),
            "mean_C": float(np.mean(list(metrics["mean_C"].values()))),
        }

    diffs = {}
    for pattern_name in patterns:
        frozen = per_seed[f"{pattern_name}:adaptive_frozen"]["mean_J"]
        online = per_seed[f"{pattern_name}:adaptive_online"]["mean_J"]
        diffs[pattern_name] = [online[s] - frozen[s] for s in seeds]

    interactions = {}
    for other in ("difficulty", "budget"):
        label = f"cue_vs_{other}"
        values = [diffs["cue_mapping"][i] - diffs[other][i] for i in range(len(seeds))]
        interactions[label] = {"delta": interval(values, seed=1),
                               "p": permutation_p(values, seed=1),
                               "tost": tost(values, prereg["delta_eq_interaction"], seed=1),
                               "sd": float(np.std(values, ddof=1))}

    pvals = [interactions[f"cue_vs_{o}"]["p"] for o in ("difficulty", "budget")]
    rejected = holm([p if p is not None else 1.0 for p in pvals], prereg["alpha"])
    verdicts = []
    for (label, result), rej in zip(interactions.items(), rejected):
        result["holm_rejected"] = bool(rej)
        v = interaction_verdict(result["delta"]["mean"], result["delta"], result["tost"],
                                result["p"], prereg["delta_min_interaction"],
                                prereg["delta_eq_interaction"], False)
        result["verdict"] = v
        verdicts.append(v)
    h2b = merge(verdicts)

    (out_dir / "config.json").write_text(json.dumps(
        {"config_hash": cfg.hash, "raw": cfg.raw, "prereg": prereg,
         "selected_configs": selected, "patterns": {k: vars(v) for k, v in patterns.items()},
         "split": args.split, "seeds": seeds}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    statistics = {"run_id": out_dir.name, "split": args.split, "config_hash": cfg.hash,
                  "n_seeds": len(seeds), "n_tasks": len(TaskGenerator(cfg).sample_many(args.split)),
                  "arms": arm_summary, "per_pattern_diff": {k: interval(v, seed=0) for k, v in diffs.items()},
                  "interactions": interactions, "h2b_verdict": h2b, "prereg": prereg}
    (out_dir / "statistics.json").write_text(json.dumps(statistics, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    (out_dir / "log.txt").write_text(f"split={args.split} seeds={len(seeds)} config_hash={cfg.hash}\n"
                                     f"h2b_verdict={h2b}\n", encoding="utf-8")

    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)), "h2b_verdict": h2b,
                      "interactions": {k: {"delta": round(v["delta"]["mean"], 4),
                                           "ci": [round(v["delta"]["lo"], 4), round(v["delta"]["hi"], 4)],
                                           "p": v["p"], "verdict": v["verdict"]}
                                       for k, v in interactions.items()},
                      "per_pattern_diff": {k: round(statistics["per_pattern_diff"][k]["mean"], 4)
                                           for k in diffs}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
