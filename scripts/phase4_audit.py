#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""test7 审计：E 的收益/成本分解（只读已归档 runs，不重新运行）。"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "phase4" / "20261024T132836Z"
LAM_C = 0.02

rows = list(csv.DictReader((RUN / "runs.csv").open(encoding="utf-8")))
stats = json.loads((RUN / "statistics.json").read_text(encoding="utf-8"))
per = {}
for r in rows:
    per.setdefault(r["config"], []).append(
        {"J": float(r["mean_J"]), "SR": float(r["SR"]), "C": float(r["E_C"])})

def contrast(a, b):
    A, B = per[a], per[b]
    dJ = float(np.mean([x["J"] for x in A]) - np.mean([x["J"] for x in B]))
    dSR = float(np.mean([x["SR"] for x in A]) - np.mean([x["SR"] for x in B]))
    dC = float(np.mean([x["C"] for x in A]) - np.mean([x["C"] for x in B]))
    return {"dJ": dJ, "dSR": dSR, "dC": dC,
            "success_gain": dSR, "cost_penalty": -LAM_C * dC,
            "check": dSR - LAM_C * dC}

ins = {}
for g in stats.get("gate_counts", []):
    ins[g["config"]] = ins.get(g["config"], 0) + int(g.get("inserted", 0))

out = {"run": str(RUN), "inserted": ins,
       "E_under_C0": contrast("001", "000"),
       "E_under_C1": contrast("011", "010"),
       "E_under_C0_S1": contrast("101", "100"),
       "E_under_C1_S1": contrast("111", "110"),
       "C_under_E0": contrast("010", "000"),
       "C_under_E1": contrast("011", "001")}
path = RUN / "audit_e.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
