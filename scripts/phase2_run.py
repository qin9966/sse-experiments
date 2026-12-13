#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 正式运行：冻结配置 → 一次性评估 test → 统计与判定（docs/phase2/03-freeze-plan.md）。

规则：
- 只使用 ``pilot.json`` 里冻结的配置；不重新调参；
- ``test`` 只允许跑一次：若 ``results/phase2/<run_id>`` 已存在，脚本拒绝覆盖；
- 判定按 04 §3 + 冻结时的三项决定：
  * 主要对照 ``ada − fix``：Holm 显著、点估计 ≥ ``δ_min(J)=0.05``、95% CI 下界 > 0；
  * 限定对照 ``ada − budget``：Holm 显著、95% CI 下界 > 0（优越性判据）；
  * 敏感性臂 ``adaptive_full_budget`` 只作描述性报告。

    C:\\Python313\\python.exe scripts/phase2_run.py --split test
    C:\\Python313\\python.exe scripts/phase2_run.py --split dev --out results/phase2-devcheck
"""

from __future__ import annotations

import argparse
import csv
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

from sse.agents.runner import run_many  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import load_env_config  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import summarize, utility  # noqa: E402
from sse.evaluation.statistics import holm, paired_bootstrap  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

Z = NormalDist()


def j_of(records, utility_spec) -> float:
    return float(np.mean([utility(r, utility_spec) for r in records]))


def sr_of(records) -> float:
    return float(np.mean([r.success for r in records]))


def permutation_p(diffs: list[float], n_perm: int = 10000, seed: int = 0) -> float:
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, arr.size))
    sums = np.abs((signs * arr).sum(axis=1))
    observed = abs(arr.sum())
    return float((np.sum(sums >= observed) + 1) / (n_perm + 1))


def interval(diffs: list[float], alpha: float = 0.05, n_boot: int = 10000, seed: int = 0) -> dict:
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def tost(diffs: list[float], delta_eq: float, seed: int = 0) -> dict:
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return {"lo90": float(lo), "hi90": float(hi), "equivalent": bool(lo > -delta_eq and hi < delta_eq)}


def verdict(point: float, ci: dict, tost_res: dict, adj_p, 
            delta_min: float, delta_eq: float, criterion: str, invalid: bool) -> str:
    if invalid:
        return "无效"
    if adj_p is None:
        return "无定论"  # 种子层无变异（两个确定性臂），不能做种子层推断
    significant = adj_p < 0.05 and ci["lo"] > 0
    if criterion == "superiority":
        supported = significant
    else:
        supported = significant and point >= delta_min
    if supported:
        return "支持"
    if tost_res["equivalent"] or ci["hi"] <= -delta_min:
        return "未支持"
    return "无定论"


def merge(verdicts: list[str]) -> str:
    order = {"无效": 0, "未支持": 1, "无定论": 2, "支持": 3}
    return sorted(verdicts, key=lambda v: order[v])[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 2 正式运行（test 只跑一次）")
    ap.add_argument("--split", default="test", choices=["test", "dev", "val"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args(argv)

    cfg = load_env_config()
    structure = Structure.from_config(cfg)
    gen = TaskGenerator(cfg)
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    prereg = exp_cfg["pre_registration"]
    if not prereg.get("frozen"):
        raise SystemExit("预注册未冻结，拒绝运行正式评估（见 docs/phase2/03-freeze-plan.md）")

    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out).resolve() if args.out else ROOT / "results" / "phase2" / run_id
    if out_dir.exists() and args.split == "test":
        raise SystemExit(f"{out_dir} 已存在：test 只允许跑一次，拒绝覆盖")
    out_dir.mkdir(parents=True, exist_ok=True)

    split = args.split
    n_seeds = prereg["n_seeds"] if split == "test" else 5
    seeds = prereg["seeds"][:n_seeds] if split == "test" else list(range(n_seeds))
    tasks = gen.sample_many(split, n=cfg.splits[split].size)
    val_train = gen.sample_many("val", n=400, offset=200)

    arms: dict[str, object] = {
        "fix_pipeline": build_arm("fix_pipeline", selected["fix_pipeline"]),
        "heuristic_cue": build_arm("heuristic_cue", selected["heuristic_cue"]),
        "budget_aware_greedy": build_arm("budget_aware_greedy", selected["budget_aware_greedy"]),
        "adaptive_contextual": train_adaptive(cfg, structure, val_train, episodes=200, seed=0,
                                             **selected["adaptive_contextual"]),
        "adaptive_full_budget": train_adaptive(cfg, structure, val_train, episodes=5000, seed=0,
                                               **selected["adaptive_full_budget"]),
    }
    from sse.scheduling.random_policy import RandomPolicy
    arms["random_uniform"] = RandomPolicy()

    # ---- 逐任务运行 ----
    rows: list[dict] = []
    records: dict[tuple[str, int], list] = {}
    for name, policy in arms.items():
        for seed in seeds:
            recs = run_many(policy, tasks, structure, cfg, seed=seed, policy_name=name)
            records[(name, seed)] = recs
            for r in recs:
                rows.append({"arm": name, "seed": seed, "split": split, "task_id": r.task_id,
                             "difficulty": r.difficulty, "chain_len": r.chain_len,
                             "success": r.success, "partial": round(r.partial, 6),
                             "compute": r.compute, "latency": r.latency, "steps": r.steps,
                             "violations": r.violations,
                             "J": round(utility(r, cfg.utility), 8),
                             "budget_utilization": round(r.budget_utilization, 6)})

    # ---- 每臂 × 种子汇总 ----
    summary_rows = []
    arm_stats: dict[str, dict] = {}
    for name in arms:
        for seed in seeds:
            stats = summarize(records[(name, seed)], cfg.utility)
            summary_rows.append({"arm": name, "seed": seed, **{k: stats[k] for k in
                                ("SR", "E_J", "E_C", "E_L", "violation_rate", "budget_utilization")}})
        all_recs = [r for s in seeds for r in records[(name, s)]]
        arm_stats[name] = summarize(all_recs, cfg.utility)

    # ---- 对比与判定 ----
    contrasts_cfg = {c["name"]: c["arms"] for c in exp_cfg["experiments"]["phase2_separation"]["contrasts"]}
    primary_names = ["ada_minus_fix", "ada_minus_budget_aware"]
    delta_min_j, delta_eq_j = prereg["delta_min_j"], prereg["delta_eq_j"]
    delta_min_sr, delta_eq_sr = prereg["delta_min_sr"], prereg["delta_eq_sr"]
    violation_threshold = exp_cfg["analysis_policy"]["invalid_run_violation_rate"]

    results = {}
    for label, (a_name, b_name) in contrasts_cfg.items():
        dj = [j_of(records[(a_name, s)], cfg.utility) - j_of(records[(b_name, s)], cfg.utility)
              for s in seeds]
        d_sr = [sr_of(records[(a_name, s)]) - sr_of(records[(b_name, s)]) for s in seeds]
        invalid = any(summarize(records[(a_name, s)], cfg.utility)["violation_rate"] > violation_threshold
                      or summarize(records[(b_name, s)], cfg.utility)["violation_rate"] > violation_threshold
                      for s in seeds)
        degenerate = bool(np.allclose(dj, dj[0]))  # 两个确定性臂：种子层没有变异
        results[label] = {
            "arms": [a_name, b_name],
            "delta_j": interval(dj, seed=0),
            "delta_sr": interval(d_sr, seed=1),
            "p_j": None if degenerate else permutation_p(dj, seed=0),
            "p_sr": None if np.allclose(d_sr, d_sr[0]) else permutation_p(d_sr, seed=1),
            "tost_j": tost(dj, delta_eq_j, seed=0),
            "tost_sr": tost(d_sr, delta_eq_sr, seed=1),
            "degenerate_seed_variance": degenerate,
            "invalid": invalid,
        }

    # 主族 Holm(2)
    pj = [results[n]["p_j"] for n in primary_names]
    ph = [p if p is not None else 1.0 for p in pj]
    rejected = holm(ph, prereg["alpha"])
    for name, rej, raw in zip(primary_names, rejected, pj):
        results[name]["p_j_holm_rejected"] = bool(rej)
        results[name]["p_j_raw"] = raw

    criterion = prereg.get("qualifying_criterion", "delta_min")
    verdicts = {}
    for name in primary_names:
        res = results[name]
        crit = "delta_min" if name == "ada_minus_fix" else criterion
        verdicts[name] = verdict(res["delta_j"]["mean"], res["delta_j"],
                                 res["tost_j"], res["p_j"], delta_min_j, delta_eq_j,
                                 crit, res["invalid"])
    h1 = merge([verdicts[n] for n in primary_names])

    # 次要族 SR（Holm 2），只报告
    p_sr = [results[n]["p_sr"] for n in primary_names]
    sr_rej = holm(p_sr, prereg["alpha"])
    secondary = {n: {"delta_sr": results[n]["delta_sr"], "p_sr": results[n]["p_sr"],
                     "holm_rejected": bool(r)} for n, r in zip(primary_names, sr_rej)}

    statistics = {
        "run_id": out_dir.name, "split": split, "config_hash": cfg.hash,
        "n_seeds": len(seeds), "seeds": seeds, "n_tasks": len(tasks),
        "prereg": {k: prereg[k] for k in ("frozen", "status", "frozen_at", "primary_endpoint",
                                          "primary_contrast", "qualifying_contrast",
                                          "qualifying_criterion", "delta_min_j", "delta_eq_j",
                                          "delta_min_sr", "delta_eq_sr", "alpha", "n_seeds")},
        "arms": arm_stats, "contrasts": results,
        "primary_family": {n: {"verdict": verdicts[n]} for n in primary_names},
        "h1_verdict": h1,
        "key_secondary": secondary,
        "descriptive": {n: {"delta_j": results[n]["delta_j"], "delta_sr": results[n]["delta_sr"]}
                        for n in ("ada_minus_heur", "heur_minus_fix", "full_minus_fix")},
        "analysis_policy": exp_cfg["analysis_policy"],
    }

    # ---- 落盘 ----
    (out_dir).mkdir(parents=True, exist_ok=True)
    cfg_snapshot = {"config_hash": cfg.hash, "raw": cfg.raw, "budget": cfg.budget.as_tuple(),
                    "utility": {"lambda_c": cfg.utility.lambda_c, "lambda_l": cfg.utility.lambda_l,
                                "lambda_f": cfg.utility.lambda_f},
                    "prereg": prereg, "selected_configs": selected}
    (out_dir / "config.json").write_text(json.dumps(cfg_snapshot, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    # runs.csv：体积大时按臂分片
    total_bytes = len(rows) * 120
    if total_bytes > 5_000_000:
        import hashlib
        manifest = []
        for name in arms:
            path = out_dir / f"runs-{name}.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows([r for r in rows if r["arm"] == name])
            manifest.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    else:
        with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    (out_dir / "statistics.json").write_text(json.dumps(statistics, ensure_ascii=False, indent=2),
                                             encoding="utf-8")

    accounting = [{"arm": name, "SR": s["SR"], "E_J": s["E_J"], "E_C": s["E_C"],
                   "E_L": s["E_L"], "violation_rate": s["violation_rate"],
                   "budget_utilization": s["budget_utilization"]} for name, s in arm_stats.items()]
    with (out_dir / "accounting.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(accounting[0].keys()))
        writer.writeheader()
        writer.writerows(accounting)

    (out_dir / "log.txt").write_text(
        f"split={split} seeds={len(seeds)} tasks={len(tasks)} config_hash={cfg.hash}\n"
        f"h1_verdict={h1}\nprimary={verdicts}\n", encoding="utf-8")

    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)), "h1_verdict": h1,
                      "primary": verdicts,
                      "contrasts": {k: {"dJ": round(v["delta_j"]["mean"], 4),
                                        "ci": [round(v["delta_j"]["lo"], 4), round(v["delta_j"]["hi"], 4)],
                                        "p_raw": (round(v["p_j"], 6) if v["p_j"] is not None else None),
                                        "degenerate": v["degenerate_seed_variance"]}
                                    for k, v in results.items()}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
