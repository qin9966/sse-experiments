#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 的补充分析：任务层配对 bootstrap（不重新运行 test，只读已归档的 runs）。

用途：`docs/phase0/04` §2.3 要求的「换一批任务会怎样」的描述性区间。
它不是主推断（主推断是种子层），只是稳健性补充。

    C:\\Python313\\python.exe scripts\\phase2_tasklevel.py --run results/phase2/<run_id>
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


def load_rows(run_dir: Path) -> list[dict]:
    files = sorted(run_dir.glob("runs-*.csv"))
    if not files:
        single = run_dir / "runs.csv"
        if not single.exists():
            raise SystemExit(f"{run_dir} 里没有 runs*.csv")
        files = [single]
    rows: list[dict] = []
    for path in files:
        with path.open(encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def per_task(rows: list[dict], arm: str, field: str = "J") -> dict[int, float]:
    """每个任务在全部种子上的均值。"""
    bucket: dict[int, list[float]] = {}
    for row in rows:
        if row["arm"] != arm:
            continue
        bucket.setdefault(int(row["task_id"]), []).append(float(row[field]))
    return {task: float(np.mean(values)) for task, values in bucket.items()}


def bootstrap_mean(values: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "n_tasks": int(values.size)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="任务层配对 bootstrap（只读归档结果）")
    ap.add_argument("--run", required=True, help="results/phase2/<run_id> 目录")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    rows = load_rows(run_dir)
    arms = sorted({r["arm"] for r in rows})
    task_j = {arm: per_task(rows, arm, "J") for arm in arms}
    task_sr = {arm: per_task(rows, arm, "success") for arm in arms}

    contrasts = {
        "ada_minus_fix": ("adaptive_contextual", "fix_pipeline"),
        "ada_minus_budget_aware": ("adaptive_contextual", "budget_aware_greedy"),
        "ada_minus_heur": ("adaptive_contextual", "heuristic_cue"),
        "full_minus_fix": ("adaptive_full_budget", "fix_pipeline"),
    }
    out: dict = {"run_dir": str(run_dir), "n_tasks": len(next(iter(task_j.values()))), "contrasts": {}}
    for label, (a, b) in contrasts.items():
        common = sorted(set(task_j[a]) & set(task_j[b]))
        d_j = np.array([task_j[a][t] - task_j[b][t] for t in common])
        d_sr = np.array([task_sr[a][t] - task_sr[b][t] for t in common])
        out["contrasts"][label] = {"delta_j": bootstrap_mean(d_j, seed=0),
                                   "delta_sr": bootstrap_mean(d_sr, seed=1)}

    out_path = Path(args.out) if args.out else run_dir / "task_level.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
