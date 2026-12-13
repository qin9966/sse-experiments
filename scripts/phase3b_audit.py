#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3b 反馈后的复核（只读已归档 runs，不重新运行任何 test/test3）。

三件事（反馈 §五）：

1. **分析单位**：确认交互、置换检验、CI、Holm 都以「种子」为配对单位，
   而不是把 500 个任务当成独立样本；
2. **增益分解**：把 `ΔJ` 拆成 `ΔSR − λc·ΔC − λl·ΔL`，确认收益来自成功率还是成本；
3. **阶段 3 vs 3b 的差异来源**：对同一难度漂移对比做
   (i) 3b 的 102 种子 vs 前 26 种子子样本；(ii) 任务层 / 任务×种子联合 bootstrap，
   看零结果是否可能由任务抽样解释。

    C:\\Python313\\python.exe scripts\\phase3b_audit.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.config import load_env_config  # noqa: E402

LAMBDA_C = load_env_config().utility.lambda_c
LAMBDA_L = load_env_config().utility.lambda_l


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def per_seed(rows: list[dict], key_filter: dict[str, str], field: str) -> dict[int, float]:
    bucket: dict[int, list[float]] = {}
    for row in rows:
        if any(row.get(k) != v for k, v in key_filter.items()):
            continue
        bucket.setdefault(int(row["seed"]), []).append(float(row[field]))
    return {seed: float(np.mean(v)) for seed, v in bucket.items()}


def paired_diff(rows: list[dict], cond: dict[str, str], a: str, b: str,
                field: str = "J") -> dict[int, float]:
    fa = {**cond, "arm": a}
    fb = {**cond, "arm": b}
    da = per_seed(rows, fa, field)
    db = per_seed(rows, fb, field)
    return {s: da[s] - db[s] for s in sorted(set(da) & set(db))}


def mean_ci(values, seed=0) -> dict:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def joint_bootstrap(matrix_a: np.ndarray, matrix_b: np.ndarray, seed: int = 0) -> dict:
    diff = matrix_a - matrix_b
    rng = np.random.default_rng(seed)
    n_tasks, n_seeds = diff.shape
    stats = np.empty(5000)
    for i in range(5000):
        ti = rng.integers(0, n_tasks, n_tasks)
        si = rng.integers(0, n_seeds, n_seeds)
        stats[i] = diff[np.ix_(ti, si)].mean()
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi)}


def matrix(rows: list[dict], cond: dict[str, str], field: str = "J") -> np.ndarray:
    data: dict[tuple[int, int], float] = {}
    for row in rows:
        if any(row.get(k) != v for k, v in cond.items()):
            continue
        data[(int(row["task_id"]), int(row["seed"]))] = float(row[field])
    tasks = sorted({k[0] for k in data})
    seeds = sorted({k[1] for k in data})
    return np.array([[data[(t, s)] for s in seeds] for t in tasks])


def main() -> int:
    p3b_dir = ROOT / "results" / "phase3b" / "20261024T034049Z"
    p3_dir = ROOT / "results" / "phase3" / "20261022T150123Z"
    rows_b = load_rows(p3b_dir / "runs.csv")
    rows_3 = load_rows(p3_dir / "runs.csv")
    stats_b = json.loads((p3b_dir / "statistics.json").read_text(encoding="utf-8"))
    out: dict = {"unit": {}, "decomposition": {}, "sensitivity": {}}

    # 1) 分析单位：按种子配对
    for pattern in ("cue_mapping", "difficulty", "budget"):
        d = paired_diff(rows_b, {"pattern": pattern}, "adaptive_online", "adaptive_frozen")
        out["unit"][pattern] = {"n_seeds": len(d), "mean": float(np.mean(list(d.values()))),
                                "recomputed": mean_ci(list(d.values()), seed=0)}
    diffs = {
        "cue_vs_difficulty": [out["unit"]["cue_mapping"]["n_seeds"]],
    }
    seed_val = {p: paired_diff(rows_b, {"pattern": p}, "adaptive_online", "adaptive_frozen")
                for p in ("cue_mapping", "difficulty", "budget")}
    inter = {s: seed_val["cue_mapping"][s] - seed_val["difficulty"][s] for s in seed_val["difficulty"]}
    out["unit"]["interaction_cue_vs_difficulty"] = {
        "n_seeds": len(inter), "recomputed": mean_ci(list(inter.values()), seed=0),
        "statistics_json_value": stats_b["interactions"]["cue_vs_difficulty"]["delta"],
    }

    # 2) 增益分解：ΔJ = ΔSR − λc·ΔC − λl·ΔL
    for pattern in ("cue_mapping", "difficulty", "budget"):
        comp = {}
        for arm in ("adaptive_frozen", "adaptive_online"):
            comp[arm] = {
                "SR": float(np.mean(list(per_seed(rows_b, {"pattern": pattern, "arm": arm}, "success").values()))),
                "C": float(np.mean(list(per_seed(rows_b, {"pattern": pattern, "arm": arm}, "compute").values()))),
                "L": float(np.mean(list(per_seed(rows_b, {"pattern": pattern, "arm": arm}, "latency").values()))),
                "J": float(np.mean(list(per_seed(rows_b, {"pattern": pattern, "arm": arm}, "J").values()))),
            }
        d_sr = comp["adaptive_online"]["SR"] - comp["adaptive_frozen"]["SR"]
        d_c = comp["adaptive_online"]["C"] - comp["adaptive_frozen"]["C"]
        d_l = comp["adaptive_online"]["L"] - comp["adaptive_frozen"]["L"]
        out["decomposition"][pattern] = {
            "arms": comp, "delta_SR": d_sr, "delta_C": d_c, "delta_L": d_l,
            "predicted_delta_J": d_sr - LAMBDA_C * d_c - LAMBDA_L * d_l,
            "observed_delta_J": comp["adaptive_online"]["J"] - comp["adaptive_frozen"]["J"],
        }

    # 3) 阶段 3 vs 3b：种子数敏感性与联合 bootstrap
    d3 = paired_diff(rows_3, {"arm": "adaptive_online"}, "adaptive_online", "adaptive_frozen")
    d3 = paired_diff(rows_3, {}, "adaptive_online", "adaptive_frozen")
    d3b = seed_val["difficulty"]
    first26 = {s: d3b[s] for s in range(26)}
    out["sensitivity"]["phase3_difficulty_26seeds"] = mean_ci(list(d3.values()), seed=0)
    out["sensitivity"]["phase3b_difficulty_102seeds"] = mean_ci(list(d3b.values()), seed=0)
    out["sensitivity"]["phase3b_difficulty_first26seeds"] = mean_ci(list(first26.values()), seed=0)
    out["sensitivity"]["phase3_joint_task_seed"] = joint_bootstrap(
        matrix(rows_3, {"arm": "adaptive_online"}), matrix(rows_3, {"arm": "adaptive_frozen"}))
    out["sensitivity"]["phase3b_difficulty_joint_task_seed"] = joint_bootstrap(
        matrix(rows_b, {"pattern": "difficulty", "arm": "adaptive_online"}),
        matrix(rows_b, {"pattern": "difficulty", "arm": "adaptive_frozen"}))

    path = ROOT / "results" / "phase3b-audit" / "audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "unit_check": {k: {"n_seeds": v["n_seeds"], "mean": round(v["recomputed"]["mean"], 6),
                           "ci": [round(v["recomputed"]["lo"], 6), round(v["recomputed"]["hi"], 6)]}
                       for k, v in out["unit"].items() if "recomputed" in v},
        "decomposition": {k: {"delta_SR": round(v["delta_SR"], 4), "delta_C": round(v["delta_C"], 3),
                              "predicted": round(v["predicted_delta_J"], 4),
                              "observed": round(v["observed_delta_J"], 4)}
                          for k, v in out["decomposition"].items()},
        "sensitivity": {k: {kk: (round(vv, 4) if isinstance(vv, float) else
                                 [round(x, 4) for x in vv] if isinstance(vv, list) else vv)
                            for kk, vv in v.items()}
                        for k, v in out["sensitivity"].items()},
    }, ensure_ascii=False, indent=2))
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
