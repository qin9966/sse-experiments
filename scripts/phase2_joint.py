#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 的联合推断：任务 × 种子双向 cluster bootstrap（反馈 §三.1/§三.4）。

只读已归档的 ``runs-*.csv``，不重新运行 test。

为什么需要它：种子层 CI 只覆盖策略随机性，任务层 CI 只覆盖任务抽样；两者回答不同问题。
双向 bootstrap 同时重抽样任务与种子，给出「对任务分布与策略随机性联合稳健」的区间，
作为主分析（种子层）与任务层补充之外的稳健性检验。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_matrix(run_dir: Path, arm: str, field: str = "J") -> tuple[np.ndarray, list[int], list[int]]:
    path = run_dir / f"runs-{arm}.csv"
    if not path.exists():
        path = run_dir / "runs.csv"
    if not path.exists():
        raise SystemExit(f"找不到 {arm} 的结果文件")
    data: dict[tuple[int, int], float] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("arm") not in (None, arm):
                continue
            data[(int(row["task_id"]), int(row["seed"]))] = float(row[field])
    tasks = sorted({k[0] for k in data})
    seeds = sorted({k[1] for k in data})
    matrix = np.array([[data[(t, s)] for s in seeds] for t in tasks])
    return matrix, tasks, seeds


def joint_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    if a.shape != b.shape:
        raise ValueError("两个臂的任务×种子矩阵形状不一致")
    diff = a - b
    rng = np.random.default_rng(seed)
    n_tasks, n_seeds = diff.shape
    stats = np.empty(n_boot)
    for i in range(n_boot):
        ti = rng.integers(0, n_tasks, n_tasks)
        si = rng.integers(0, n_seeds, n_seeds)
        stats[i] = diff[np.ix_(ti, si)].mean()
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi),
            "n_tasks": int(n_tasks), "n_seeds": int(n_seeds)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="任务 × 种子双向 bootstrap")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    contrasts = {
        "ada_minus_fix": ("adaptive_contextual", "fix_pipeline"),
        "ada_minus_budget_aware": ("adaptive_contextual", "budget_aware_greedy"),
        "ada_minus_heur": ("adaptive_contextual", "heuristic_cue"),
        "full_minus_fix": ("adaptive_full_budget", "fix_pipeline"),
    }
    out = {"run_dir": str(run_dir), "method": "two-way cluster bootstrap (task × seed)",
           "n_boot": 5000, "contrasts": {}}
    for label, (a_name, b_name) in contrasts.items():
        for field in ("J", "success"):
            a, tasks, seeds = load_matrix(run_dir, a_name, field)
            b, tasks_b, seeds_b = load_matrix(run_dir, b_name, field)
            if tasks != tasks_b or seeds != seeds_b:
                raise SystemExit(f"{label}/{field}: 两臂的任务或种子集合不一致")
            out["contrasts"].setdefault(label, {})[field] = joint_bootstrap(a, b)

    out_path = Path(args.out) if args.out else run_dir / "joint_bootstrap.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {f: {kk: round(vv, 4) if isinstance(vv, float) else vv
                              for kk, vv in v.items()} for f, v in fields.items()}
                      for k, fields in out["contrasts"].items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
