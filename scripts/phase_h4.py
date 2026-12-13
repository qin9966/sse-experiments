#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H4：结构扩展是否扩大「可完成集合」，以及调度能否利用它（S × C）。

S=0：结构**不含** `analysis` 能力（需要 analysis 子任务的任务不可完成）
S=1：结构含 `analysis`（可完成集合扩大）
C=0 固定管线；C=1 自适应。

主终点（分层）：**含 analysis 子任务的任务**上的成功率 `SR_stratum`。
次终点：总体 SR、Δd*（分层 SR ≥ 0.5 的最高难度）、J。
"""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import (NonstationaritySpec, load_env_config, with_nonstationarity,  # noqa: E402
                        with_split)
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def subset(cfg, drop):
    caps = tuple(c for c in cfg.capabilities if c.name not in drop)
    return dataclasses.replace(cfg, capabilities=caps, capability_count=len(caps))


def req_n(sd, dmin, deq, alpha=0.05, power=0.80):
    z = NormalDist()
    return math.ceil(1.2 * max(
        math.ceil(((z.inv_cdf(1 - alpha / 4) + z.inv_cdf(power)) ** 2) * sd ** 2 / dmin ** 2),
        math.ceil(((z.inv_cdf(1 - alpha) + z.inv_cdf(power)) ** 2) * sd ** 2 / deq ** 2)))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = load_env_config()
    if args.split != "dev":
        base = with_split(base, args.split, 500, 1200000)
    cfg_full = with_nonstationarity(base, NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1))
    cfg_s0 = subset(cfg_full, ("analysis",))
    tasks = TaskGenerator(cfg_full).sample_many(args.split)
    stratum = [("analysis" in {s.kind for s in t.chain}) for t in tasks]

    pilot = json.loads((ROOT / "results/phase2-pilot/pilot.json").read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    ada = dict(sel["adaptive_contextual"]); ada["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg_full).sample_many("val", n=200)
    initial = train_adaptive(cfg_full, Structure.from_config(cfg_full), val, episodes=100, seed=0, **ada)
    seeds = list(range(args.seeds))

    cells, per_seed = {}, {}
    for s in (0, 1):
        ccfg = cfg_full if s == 1 else cfg_s0
        structure = Structure.from_config(ccfg)
        for c in (0, 1):
            sr_all, sr_str, js = [], [], []
            dstar = {}
            for seed in seeds:
                srs, srs_str, seed_js = [], [], []
                for task, is_str in zip(tasks, stratum):
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0
                              else initial.clone(online=False))
                    rec = run_episode(policy, task, structure, ccfg, seed, policy_name=f"s{s}c{c}")
                    srs.append(rec.success)
                    if is_str:
                        srs_str.append(rec.success)
                        dstar.setdefault(task.difficulty, []).append(rec.success)
                    seed_js.append(utility(rec, ccfg.utility))
                sr_all.append(float(np.mean(srs)))
                sr_str.append(float(np.mean(srs_str)) if srs_str else float("nan"))
                js.append(float(np.mean(seed_js)))
            ok = [d for d, v in sorted(dstar.items()) if np.mean(v) >= 0.5]
            cells[f"S{s}C{c}"] = {"SR": float(np.mean(sr_all)), "SR_stratum": float(np.nanmean(sr_str)),
                                  "J": float(np.mean(js)), "d_star": max(ok) if ok else None}
            per_seed[f"S{s}C{c}"] = {"SR_stratum": sr_str}

    def eff(name):
        a = np.array(per_seed["S1C1"]["SR_stratum"]); b = np.array(per_seed["S0C0"]["SR_stratum"])
        cc = np.array(per_seed["S1C0"]["SR_stratum"]); d = np.array(per_seed["S0C1"]["SR_stratum"])
        if name == "S":
            return (a + cc) / 2 - (b + d) / 2
        if name == "C":
            return (a + d) / 2 - (b + cc) / 2
        return (a + b - cc - d) / 2

    effects = {}
    for n in ("S", "C", "SxC"):
        v = eff(n); v = v[~np.isnan(v)]
        effects[n] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "values": v.tolist()}
    a = np.array(per_seed["S1C1"]["SR_stratum"]); b = np.array(per_seed["S0C1"]["SR_stratum"])
    mask = ~(np.isnan(a) | np.isnan(b))
    diff = a[mask] - b[mask]
    rng = np.random.default_rng(0)
    boot = diff[rng.integers(0, diff.size, size=(10000, diff.size))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    sgn = rng.choice([-1.0, 1.0], size=(10000, diff.size))
    pval = float((np.abs((sgn * diff).sum(axis=1)) >= abs(diff.sum())).mean())
    lo90, hi90 = np.quantile(boot, [0.05, 0.95])
    out_contrast = {"B_minus_A_SR_stratum": {"mean": float(diff.mean()), "lo": lo, "hi": hi,
                    "p": pval, "tost_equivalent_0.025": bool(lo90 > -0.025 and hi90 < 0.025)}}
    max_sd = max(e["sd"] for e in effects.values())
    out = {"contrast": out_contrast, "split": args.split, "config_hash": base.hash, "n_tasks": len(tasks), "n_stratum": int(sum(stratum)),
           "seeds": seeds, "cells": cells, "effects": effects,
           "power": {"max_sd": max_sd, "delta_min_0.05": req_n(max_sd * 1.25, 0.05, 0.025),
                     "delta_min_0.02": req_n(max_sd * 1.25, 0.02, 0.01)}}
    path = Path(args.out) if args.out else ROOT / "results" / "h4-pilot" / f"pilot-{args.split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_stratum": out["n_stratum"], "cells": cells,
                      "effects": {k: {"mean": round(v["mean"], 4), "sd": round(v["sd"], 4)}
                                  for k, v in effects.items()}, "power": out["power"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
