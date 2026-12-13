#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""路线 A 确认性运行（test8，一次性）：A / V0 / V1 / V2 × {固定, 自适应}。

    python scripts/phase43_confirm.py --split test8

预注册：`configs/experiments.yaml#phase4c_routeA.preregistration`（已冻结）。
C=1 用种子层配对推断；C=0 的固定管线对种子确定（σ=0），用任务层 bootstrap。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.runner import run_episode  # noqa: E402
from sse.agents.sse_agent import train_adaptive  # noqa: E402
from sse.config import NonstationaritySpec, load_env_config, with_split  # noqa: E402
from sse.environment.task import Action  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

BLOCK = 40


class StopTrust:
    def __init__(self, value: float = 0.5, rate: float = 0.2):
        self.value, self.rate = value, rate

    def update(self, correct: bool) -> None:
        self.value += self.rate * ((1.0 if correct else 0.0) - self.value)

    def threshold(self) -> int:
        return 4 if self.value >= 0.5 else 5


class CheckPolicy:
    def __init__(self, base, version: str, threshold: int = 4):
        self.base, self.version, self.threshold = base, version, threshold
        self.checked = False
        self.result: int | None = None
        self.stopped = False

    def begin(self, tid, seed):
        self.checked, self.result, self.stopped = False, None, False
        if hasattr(self.base, "begin"):
            self.base.begin(tid, seed)

    def act(self, obs, structure):
        if self.version != "A" and not self.checked and obs.step_index == 0:
            self.checked = True
            return Action.check()
        if self.version != "A" and self.checked and self.result is None:
            self.result = obs.check_result
            if self.version in {"V1", "V2"} and obs.check_result is not None \
                    and obs.check_result >= self.threshold:
                self.stopped = True
                return Action.stop()
        return self.base.act(obs, structure)


def interval(values, seed=0):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, a.size, size=(10000, a.size))].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {"mean": float(a.mean()), "lo": float(lo), "hi": float(hi), "n": int(a.size)}


def tost(values, delta_eq: float, seed=0):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, a.size, size=(10000, a.size))].mean(axis=1)
    lo, hi = np.quantile(m, [0.05, 0.95])
    return {"lo90": float(lo), "hi90": float(hi), "equivalent": bool(lo > -delta_eq and hi < delta_eq)}


def perm_p(values, seed=0):
    a = np.asarray(values, dtype=float)
    if np.allclose(a, a[0]):
        return None
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(10000, a.size))
    sums = np.abs((s * a).sum(axis=1))
    return float((np.sum(sums >= abs(a.sum())) + 1) / 10001)


def task_level_diff(tasks_j: dict[str, np.ndarray], a: str, b: str, seed=0):
    """任务层配对 bootstrap：先用每任务跨种子均值，再按任务重抽样。"""
    d = tasks_j[a] - tasks_j[b]
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, d.size, size=(10000, d.size))].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(d.size)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test8")
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    args = ap.parse_args(argv)

    base = load_env_config()
    exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp["experiments"]["phase4c_routeA"]
    prereg = block["preregistration"]
    if not prereg.get("frozen"):
        raise SystemExit("路线 A 预注册未冻结，拒绝运行")

    sp = block["new_split"]
    cfg = with_split(base, sp["name"], sp["size"], sp["seed_base"])
    drift = block["drift"]
    cfg = __import__("sse.config", fromlist=["with_nonstationarity"]).with_nonstationarity(
        cfg, NonstationaritySpec(drift["mode"], drift["switch_every_tasks"], drift["drift"],
                                 drift["difficulty_shift"]))
    structure = Structure.from_config(cfg)
    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    sel = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(sel["adaptive_contextual"])
    params["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(cfg).sample_many("val", n=200)
    initial = train_adaptive(cfg, structure, val, episodes=100, seed=0, **params)
    tasks = TaskGenerator(cfg).sample_many(args.split)
    seeds = list(range(prereg["n_seeds"]))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "results" / "phase43" / run_id
    if out_dir.exists():
        raise SystemExit("运行目录已存在：test8 只允许跑一次")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed: dict[str, list[float]] = {}
    task_j: dict[str, list[list[float]]] = {}
    rows = []
    for version in ("A", "V0", "V1", "V2"):
        for c in (0, 1):
            trust = StopTrust() if version == "V2" else None
            seed_means = []
            task_rows: list[list[float]] = []
            for seed in seeds:
                seed_js = []
                for task in tasks:
                    threshold = trust.threshold() if trust is not None else 4
                    policy = (build_arm("fix_pipeline", sel["fix_pipeline"]) if c == 0
                              else initial.clone(online=False))
                    pol = CheckPolicy(policy, version, threshold=threshold)
                    rec = run_episode(pol, task, structure, cfg, seed, policy_name=version)
                    j = utility(rec, cfg.utility)
                    seed_js.append(j)
                    if trust is not None and not pol.stopped:
                        trust.update(rec.success)
                    rows.append({"version": version, "C": c, "seed": seed, "task": rec.task_id,
                                 "J": round(j, 8), "success": rec.success,
                                 "compute": rec.compute})
                seed_means.append(float(np.mean(seed_js)))
                task_rows.append(seed_js)
            per_seed[f"{version}_C{c}"] = seed_means
            task_j[f"{version}_C{c}"] = np.mean(np.array(task_rows), axis=0)

    stats: dict = {"run_id": run_id, "split": args.split, "n_seeds": len(seeds),
                   "n_tasks": len(tasks), "cells": {k: float(np.mean(v)) for k, v in per_seed.items()},
                   "contrasts": {}, "prereg": prereg}

    for c in (0, 1):
        v0 = per_seed[f"V0_C{c}"]
        for a in ("V1", "V2"):
            diffs = [per_seed[f"{a}_C{c}"][i] - v0[i] for i in range(len(seeds))]
            if c == 0:
                est = task_level_diff(task_j, f"{a}_C0", "V0_C0", seed=0)
                stats["contrasts"][f"{a}_minus_V0_C0"] = {"estimate": est, "method": "task_bootstrap"}
            else:
                stats["contrasts"][f"{a}_minus_V0_C1"] = {
                    "estimate": interval(diffs, seed=0), "p": perm_p(diffs, seed=0),
                    "tost": tost(diffs, prereg["delta_eq_j"], seed=0), "method": "seed"}
        # 对 A 的非劣效（单侧：差值 > -δ_NI）
        for a in ("V1", "V2"):
            diffs = [per_seed[f"{a}_C{c}"][i] - per_seed[f"A_C{c}"][i] for i in range(len(seeds))]
            if c == 1:
                est = interval(diffs, seed=1)
                stats["contrasts"][f"{a}_vs_A_C1"] = {
                    "estimate": est, "ni_pass": bool(est["lo"] > -prereg["delta_ni_j"]),
                    "method": "seed"}
            else:
                est = task_level_diff(task_j, f"{a}_C0", "A_C0", seed=1)
                stats["contrasts"][f"{a}_vs_A_C0"] = {
                    "estimate": est, "ni_pass": bool(est["lo"] > -prereg["delta_ni_j"]),
                    "method": "task_bootstrap"}

    (out_dir / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)), "cells": stats["cells"],
                      "contrasts": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                        for kk, vv in v.items() if kk in ("estimate", "p", "ni_pass", "method")}
                                    for k, v in stats["contrasts"].items()}},
                     ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
