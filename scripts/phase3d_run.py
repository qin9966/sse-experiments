#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3d：反馈可学习性 × 在线更新。

    python scripts/phase3d_run.py --split dev --seeds 5 --out results/phase3d-pilot/run
    python scripts/phase3d_run.py --split test5

三种反馈条件（同一批任务、同一初始 θ、每种子重置 θ）：
- available：feedback 正常；
- shuffled：反馈 0.5 概率翻转（信号在、不可学）；
- masked：不提供 last_outcome。

主检验：`(online−frozen | available) − (online−frozen | 对照)`，两个对照 Holm(2)。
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

from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import (NonstationaritySpec, load_env_config, with_feedback_shuffle,  # noqa: E402
                        with_observation_mask, with_split)
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.evaluation.nonstationary import summarize_sequence  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def interval(v, seed=0):
    a = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(10000, a.size))
    m = a[idx].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {"mean": float(a.mean()), "lo": float(lo), "hi": float(hi), "n": int(a.size)}


def perm_p(v, seed=0):
    a = np.asarray(v, dtype=float)
    if np.allclose(a, a[0]):
        return None
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(10000, a.size))
    sums = np.abs((s * a).sum(axis=1))
    return float((np.sum(sums >= abs(a.sum())) + 1) / 10001)


def required(sd, dmin, deq, alpha=0.05, power=0.80):
    z = NormalDist()
    n_sig = math.ceil(((z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) ** 2) * sd ** 2 / dmin ** 2)
    n_eq = math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / deq ** 2)
    return {"n_significance": n_sig, "n_tost": n_eq, "n_seeds": math.ceil(1.2 * max(n_sig, n_eq))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test5")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    args = ap.parse_args(argv)

    base = load_env_config()
    exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp["experiments"]["phase3d_feedback_learnability"]
    prereg = block["preregistration"]
    confirm = args.split == "test5"
    if confirm and not prereg.get("frozen"):
        raise SystemExit("阶段 3d 预注册未冻结，拒绝运行确认性评估")

    sp = block.get("new_split") or block["design"]["new_split"]
    cfg = with_split(base, sp["name"], sp["size"], sp["seed_base"])
    drift = block["design"]["drift"]
    pattern = NonstationaritySpec(drift["mode"], drift["switch_every_tasks"], drift["drift"],
                                  drift["difficulty_shift"], drift.get("budget_factor", 1.0))
    cfgs = {
        "available": cfg,
        "shuffled": with_feedback_shuffle(cfg),
        "masked": with_observation_mask(cfg, ("last_outcome",)),
    }
    assert len({c.hash for c in cfgs.values()}) == 1, "三种反馈条件必须共享任务哈希"

    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(selected["adaptive_contextual"])
    params["feature_mode"] = "with_last_outcome"   # 3c-R 修复：反馈特征必须进入
    val = TaskGenerator(cfg).sample_many("val", n=400, offset=200)
    initial = train_adaptive(cfg, structure, val, episodes=200, seed=0, **params)
    tasks = TaskGenerator(cfg, pattern=pattern).sample_many(args.split)
    seeds = list(range(args.seeds)) if args.seeds else (
        list(range(prereg["n_seeds"])) if confirm and prereg.get("n_seeds") else list(range(5)))

    arms = {
        "adaptive_frozen": initial.clone(online=False, name="adaptive_frozen"),
        "adaptive_online": initial.clone(online=True, name="adaptive_online"),
        "fix_pipeline": build_arm("fix_pipeline", selected["fix_pipeline"]),
    }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out).resolve() if args.out else ROOT / "results" / "phase3d" / run_id
    if confirm and out_dir.exists():
        raise SystemExit(f"{out_dir} 已存在：test5 只允许跑一次")
    out_dir.mkdir(parents=True, exist_ok=True)

    per: dict[str, dict[int, float]] = {}
    rows = []
    for cond, ccfg in cfgs.items():
        for arm, base_pol in arms.items():
            for seed in seeds:
                pol = base_pol.clone(online=base_pol.online, name=arm) if hasattr(base_pol, "clone") else base_pol
                recs = run_sequence(pol, tasks, structure, ccfg, seed, policy_name=arm)
                st = summarize_sequence(recs, ccfg.utility, pattern.switch_every_tasks,
                                        ref=20, window=20, eps=0.02, recovery_window=10, step=5)
                per.setdefault(f"{cond}:{arm}", {})[seed] = st["mean_J"]
                for r in recs:
                    rows.append({"condition": cond, "arm": arm, "seed": seed, "task_id": r.task_id,
                                 "success": r.success, "compute": r.compute, "latency": r.latency,
                                 "violations": r.violations, "J": round(utility(r, ccfg.utility), 8)})

    diffs = {c: [per[f"{c}:adaptive_online"][s] - per[f"{c}:adaptive_frozen"][s] for s in seeds]
             for c in cfgs}
    out = {"run_id": out_dir.name, "split": args.split, "config_hash": cfg.hash,
           "n_seeds": len(seeds), "conditions": list(cfgs), "pattern": vars(pattern),
           "per_condition_diff": {c: interval(v, seed=0) for c, v in diffs.items()},
           "interactions": {}, "prereg": prereg}
    for other in ("masked", "shuffled"):
        label = f"available_vs_{other}"
        vals = [diffs["available"][i] - diffs[other][i] for i in range(len(seeds))]
        out["interactions"][label] = {"estimate": interval(vals, seed=1), "p": perm_p(vals, seed=1),
                                      "sd": float(np.std(vals, ddof=1))}
    if not confirm:
        sd = max(v["sd"] for v in out["interactions"].values())
        out["power"] = required(sd, prereg["delta_min_interaction"], prereg["delta_eq_interaction"])

    (out_dir / "statistics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out_dir / "config.json").write_text(json.dumps(
        {"config_hash": cfg.hash, "raw": cfg.raw, "prereg": prereg, "pattern": vars(pattern),
         "conditions": list(cfgs), "selected_configs": selected}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)),
                      "per_condition_diff": {c: {"mean": round(v["mean"], 4),
                                                 "ci": [round(v["lo"], 4), round(v["hi"], 4)]}
                                             for c, v in out["per_condition_diff"].items()},
                      "interactions": {k: {"estimate": round(v["estimate"]["mean"], 4),
                                           "ci": [round(v["estimate"]["lo"], 4), round(v["estimate"]["hi"], 4)],
                                           "sd": round(v["sd"], 4), "p": v["p"]}
                                       for k, v in out["interactions"].items()},
                      "power": out.get("power")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
