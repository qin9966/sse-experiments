#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3d 反馈后的补充检验：次要对比的等价性（只读 runs.csv）。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "results" / "phase3d" / "20261024T090333Z"
rows = list(csv.DictReader((run / "runs.csv").open(encoding="utf-8")))
per: dict[tuple[str, str, int], list[float]] = {}
for r in rows:
    per.setdefault((r["condition"], r["arm"], int(r["seed"])), []).append(float(r["J"]))
mean_j = {k: float(np.mean(v)) for k, v in per.items()}
seeds = sorted({k[2] for k in mean_j})
d = {c: [mean_j[(c, "adaptive_online", s)] - mean_j[(c, "adaptive_frozen", s)] for s in seeds]
     for c in ("available", "shuffled", "masked")}
out = {}
for label, vals in {
    "available_vs_masked": [d["available"][i] - d["masked"][i] for i in range(len(seeds))],
    "available_vs_shuffled": [d["available"][i] - d["shuffled"][i] for i in range(len(seeds))],
}.items():
    arr = np.asarray(vals)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, arr.size, size=(10000, arr.size))
    m = arr[idx].mean(axis=1)
    lo90, hi90 = np.quantile(m, [0.05, 0.95])
    out[label] = {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
                  "ci90": [float(lo90), float(hi90)],
                  "tost_equivalent_0.01": bool(lo90 > -0.01 and hi90 < 0.01)}
(run / "tost.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
