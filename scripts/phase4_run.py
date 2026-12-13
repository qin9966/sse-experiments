#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 4：2×2×2 析因运行器（S=结构宽度, C=自适应调度, E=修复后的在线更新）。

    python scripts/phase4_run.py --split dev --seeds 5 --out results/phase4-pilot/run
    python scripts/phase4_run.py --split test6

任务由**基础配置**生成，8 个配置共享同一批任务；S=1 只给调度器多一个 verify_strict 选项。
E=1 的 θ 在每个种子前重置（3c-R 的修复）。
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
from sse.config import (NonstationaritySpec, load_env_config, with_capability_count,
                        with_extra_capability, with_nonstationarity, with_split)  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import utility  # noqa: E402
from sse.experiments.sequence import run_sequence  # noqa: E402
from sse.experiments.tuning import build_arm  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402
from sse.scheduling.feedback_state import FeedbackState, PlannedPolicy, VerificationPlanner  # noqa: E402


def interval(v, seed=0):
    a = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, a.size, size=(10000, a.size))].mean(axis=1)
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


def effects(values: dict[str, float]) -> dict[str, float]:
    """values: 8 个配置标签（S,C,E 顺序）→ mean_J。效应编码 ±1/2。"""
    def cell(s, c, e):
        return values[f"{s}{c}{e}"]
    out = {}
    for f in ("S", "C", "E"):
        pos = neg = 0.0
        for s in (0, 1):
            for c in (0, 1):
                for e in (0, 1):
                    lvl = {"S": s, "C": c, "E": e}[f]
                    val = cell(s, c, e)
                    if lvl == 1:
                        pos += val
                    else:
                        neg += val
        out[f] = (pos - neg) / 4.0
    for a, b in (("S", "C"), ("S", "E"), ("C", "E")):
        pos = neg = 0.0
        for s in (0, 1):
            for c in (0, 1):
                for e in (0, 1):
                    lv = {"S": s, "C": c, "E": e}
                    sign = (1 if lv[a] == 1 else -1) * (1 if lv[b] == 1 else -1)
                    if sign > 0:
                        pos += cell(s, c, e)
                    else:
                        neg += cell(s, c, e)
        out[f"{a}x{b}"] = (pos - neg) / 4.0
    pos = neg = 0.0
    for s in (0, 1):
        for c in (0, 1):
            for e in (0, 1):
                sign = (1 if s else -1) * (1 if c else -1) * (1 if e else -1)
                if sign > 0:
                    pos += cell(s, c, e)
                else:
                    neg += cell(s, c, e)
    out["SxCxE"] = (pos - neg) / 4.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test6")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pilot", default="results/phase2-pilot/pilot.json")
    args = ap.parse_args(argv)

    base = load_env_config()
    exp = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    block = exp["experiments"]["phase4_factorial_codesign"]
    prereg = block.get("preregistration_test7") or block.get("preregistration") or {}
    confirm = args.split == "test7"
    if confirm:
        if not prereg.get("frozen"):
            raise SystemExit("阶段 4 预注册未冻结，拒绝运行确认性评估")

    base = with_split(base, "test7", 500, 880000)
    nscfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", 40, "difficulty_shift", 1))
    s_cfg = with_extra_capability(nscfg)
    cfgs = {(s, 0): base if not s else s_cfg for s in (0, 1) for _ in (0,)}
    structures = {s: Structure.from_config(c if s else base) for s, c in [(0, base), (1, s_cfg)]}

    pilot = json.loads((ROOT / args.pilot).read_text(encoding="utf-8"))
    selected = {k: v["selected"] for k, v in pilot["tuning"].items()}
    params = dict(selected["adaptive_contextual"])
    params["feature_mode"] = "with_last_outcome"
    val = TaskGenerator(nscfg).sample_many("val", n=400, offset=200)
    initial = train_adaptive(nscfg, Structure.from_config(nscfg), val, episodes=200, seed=0, **params)
    tasks = TaskGenerator(nscfg).sample_many(args.split)
    est_threshold = float(np.median([t.difficulty_estimate for t in tasks]))
    seeds = list(range(args.seeds)) if args.seeds else (
        list(range(prereg["n_seeds"])) if confirm and prereg.get("n_seeds") else list(range(5)))

    cells: dict[str, list[float]] = {}
    rows = []
    switches: list[dict] = []
    gate_counts: list[dict] = []
    for s in (0, 1):
        for c in (0, 1):
            for e in (0, 1):
                label = f"{s}{c}{e}"
                for seed in seeds:
                    if c == 0:
                        policy = build_arm("fix_pipeline", selected["fix_pipeline"])
                    else:
                        policy = initial.clone(online=bool(e), name="adaptive")
                    planner = None
                    if e == 1:
                        planner = VerificationPlanner(FeedbackState())
                        policy = PlannedPolicy(policy, planner)
                    # S=1：块边界（每 40 任务）按上一块 SR 启用/停用 verify_strict
                    enabled = False
                    sr_by_state: dict[bool, list[float]] = {}
                    recs = []
                    for start in range(0, len(tasks), 40):
                        block = tasks[start:start + 40]
                        if s == 1 and start > 0:
                            # 路线 1：基于可观测状态的规则（不依赖未来、不看 test）
                            est = float(np.mean([t.difficulty_estimate for t in block]))
                            new_state = est > est_threshold
                            if new_state != enabled:
                                switches.append({"config": label, "seed": seed, "block": start // 40,
                                                 "to": "on" if new_state else "off",
                                                 "trigger_mean_estimate": est})
                            enabled = new_state
                        count = 7 if (s == 1 and enabled) else 6
                        ccfg = with_capability_count(s_cfg, count)
                        structure = Structure.from_config(ccfg)
                        recs.extend(run_sequence(policy, block, structure, ccfg, seed, policy_name=label))
                    if planner is not None:
                        gate_counts.append({"config": label, "seed": seed, **planner.counters.__dict__})
                    j = float(np.mean([utility(r, with_capability_count(s_cfg, 6).utility)
                                       for r in recs]))
                    cells.setdefault(label, []).append(j)
                    rows.append({"config": label, "S": s, "C": c, "E": e, "seed": seed,
                                 "mean_J": j, "SR": float(np.mean([r.success for r in recs])),
                                 "E_C": float(np.mean([r.compute for r in recs])),
                                 "violations": int(sum(r.violations for r in recs))})

    means = {k: float(np.mean(v)) for k, v in cells.items()}
    eff = effects(means)
    per_seed_eff = {}
    for seed_idx in range(len(seeds)):
        vals = {k: cells[k][seed_idx] for k in cells}
        for name, value in effects(vals).items():
            per_seed_eff.setdefault(name, []).append(value)

    out = {"run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
           "split": args.split, "n_seeds": len(seeds), "n_tasks": len(tasks),
           "config_hashes": {"base": base.hash, "structure_extended": s_cfg.hash},
           "cell_means": means, "effects": eff, "prereg": prereg, "effects_ci": {},
           "switches": switches, "n_switches": len(switches), "gate_counts": gate_counts,
           "est_threshold": est_threshold,
           "accounting": {k: {"E_C": float(np.mean([r["E_C"] for r in rows if r["config"] == k])),
                              "SR": float(np.mean([r["SR"] for r in rows if r["config"] == k]))}
                          for k in cells}}
    for name, vals in per_seed_eff.items():
        out["effects_ci"][name] = {"estimate": interval(vals, seed=0), "p": perm_p(vals, seed=0),
                                   "sd": float(np.std(vals, ddof=1))}
    out_dir = Path(args.out).resolve() if args.out else ROOT / "results" / "phase4" / out["run_id"]
    if confirm and out_dir.exists():
        raise SystemExit(f"{out_dir} 已存在：test6 只允许跑一次")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "statistics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out_dir / "config.json").write_text(json.dumps(
        {"base_hash": base.hash, "structure_extended_hash": s_cfg.hash, "prereg": prereg,
         "split": args.split, "seeds": seeds}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"run_dir": str(out_dir.relative_to(ROOT)), "cell_means": {k: round(v, 4) for k, v in means.items()},
                      "effects": {k: round(v, 4) for k, v in eff.items()},
                      "sd": {k: round(v["sd"], 4) for k, v in out["effects_ci"].items()}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
