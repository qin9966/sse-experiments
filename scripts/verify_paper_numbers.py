#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""论文数字对账：把 §5–§9 引用的关键数字与 results/ 下的 JSON 逐一比对。

用法：python scripts/verify_paper_numbers.py
输出：results/paper-check.json + 终端 PASS/FAIL 表。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 5e-3

checks: list[tuple[str, float, float]] = []


def add(label: str, actual: float, expected: float) -> None:
    checks.append((label, float(actual), float(expected)))


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


# ---------------- §5 H1（phase 2） ----------------
p2 = load("results/phase2/20261022T124744Z/statistics.json")
arms = p2["arms"]
add("H1 fix J", arms["fix_pipeline"]["E_J"], 0.2460)
add("H1 budget J", arms["budget_aware_greedy"]["E_J"], 0.3064)
add("H1 ada J", arms["adaptive_contextual"]["E_J"], 0.3447)
add("H1 fix SR", arms["fix_pipeline"]["SR"], 0.424)
add("H1 budget SR", arms["budget_aware_greedy"]["SR"], 0.446)
add("H1 ada SR", arms["adaptive_contextual"]["SR"], 0.507)
add("H1 ada C", arms["adaptive_contextual"]["E_C"], 7.74)
add("H1 budget C", arms["budget_aware_greedy"]["E_C"], 6.65)
c = p2["contrasts"]
add("H1 ada-fix dJ", c["ada_minus_fix"]["delta_j"]["mean"], 0.0987)
add("H1 ada-fix lo", c["ada_minus_fix"]["delta_j"]["lo"], 0.0932)
add("H1 ada-fix hi", c["ada_minus_fix"]["delta_j"]["hi"], 0.1042)
add("H1 ada-budget dJ", c["ada_minus_budget_aware"]["delta_j"]["mean"], 0.0383)
add("H1 ada-budget lo", c["ada_minus_budget_aware"]["delta_j"]["lo"], 0.0329)
add("H1 ada-budget hi", c["ada_minus_budget_aware"]["delta_j"]["hi"], 0.0438)

# ---------------- §6 H2（test11 / test12） ----------------
t11 = load("results/h2/test11.json")
add("H2a stat_fix", t11["cells"]["stat_fix"], 0.1876)
add("H2a stat_ada", t11["cells"]["stat_ada"], 0.2758)
add("H2a nonstat_fix", t11["cells"]["nonstat_fix"], 0.1784)
add("H2a nonstat_ada", t11["cells"]["nonstat_ada"], 0.2653)
add("H2a d_stat", t11["contrasts"]["delta_stat"]["mean"], 0.0882)
add("H2a d_nonstat", t11["contrasts"]["delta_nonstat"]["mean"], 0.0869)
add("H2a interaction", t11["contrasts"]["interaction"]["mean"], -0.0014)
add("H2a inter lo", t11["contrasts"]["interaction"]["lo"], -0.0027)
add("H2a inter hi", t11["contrasts"]["interaction"]["hi"], -0.0001)

t12 = load("results/h2/test12.json")
add("H2b stat_fix", t12["cells"]["stat_fix"], 0.2009)
add("H2b stat_ada", t12["cells"]["stat_ada"], 0.2992)
add("H2b nonstat_fix", t12["cells"]["nonstat_fix"], 0.2009)
add("H2b nonstat_ada", t12["cells"]["nonstat_ada"], 0.1750)
add("H2b d_stat", t12["contrasts"]["delta_stat"]["mean"], 0.0983)
add("H2b d_nonstat", t12["contrasts"]["delta_nonstat"]["mean"], -0.0260)
add("H2b interaction", t12["contrasts"]["interaction"]["mean"], -0.1242)

# ---------------- §7 H4（test10） ----------------
h4 = load("results/h4/test10.json")
add("H4 n_stratum", h4["n_stratum"], 147)
add("H4 A overall", h4["cells"]["S0C1"]["SR"], 0.2664)
add("H4 A stratum", h4["cells"]["S0C1"]["SR_stratum"], 0.0)
add("H4 B overall", h4["cells"]["S1C1"]["SR"], 0.3102)
add("H4 B stratum", h4["cells"]["S1C1"]["SR_stratum"], 0.1986)
add("H4 C overall", h4["cells"]["S1C0"]["SR"], 0.2920)
add("H4 C stratum", h4["cells"]["S1C0"]["SR_stratum"], 0.0)
add("H4 B-A", h4["contrast"]["B_minus_A_SR_stratum"]["mean"], 0.1986)
add("H4 B-A lo", h4["contrast"]["B_minus_A_SR_stratum"]["lo"], 0.1867)
add("H4 B-A hi", h4["contrast"]["B_minus_A_SR_stratum"]["hi"], 0.2105)

# 泄漏实验
leak = load("results/h4-pilot/pilot-kindmatch.json")
add("H4 leak SR_stratum", leak["cells"]["S1C1"]["SR_stratum"], 0.826)
add("H4 leak SR", leak["cells"]["S1C1"]["SR"], 0.890)

# 失败分解
diag = load("results/h4-diagnostics/dev.json")
n_total = sum(v["n"] for v in diag["classes"].values())
add("H4 diag total", n_total, 610)
for key, pct in (("success", 0.170), ("never_invoked", 0.461),
                 ("invoked_failed", 0.280), ("invoked_success_task_failed", 0.089)):
    add(f"H4 diag {key}", diag["classes"][key]["n"] / n_total, pct)

# ---------------- §8 H3（test7 / test9） ----------------
t7 = load("results/phase4/20261024T132836Z/statistics.json")
for name, expected in (("S", -0.0025), ("C", 0.0449), ("E", -0.0131),
                       ("SxC", -0.0025), ("CxE", 0.0147), ("SxCxE", -0.0000)):
    add(f"H3 test7 {name}", t7["effects"][name], expected)

t9 = load("results/phase6-sc/test9.json")
add("H3 test9 S", t9["effects"]["S"]["mean"], -0.0209)
add("H3 test9 C", t9["effects"]["C"]["mean"], -0.0018)
add("H3 test9 SxC", t9["effects"]["SxC"]["mean"], 0.0106)

# ---------------- §9 E（test13） ----------------
e = load("results/e-phase/test13.json")
add("E A", e["arms"]["A"], 0.2956)
add("E B", e["arms"]["B"], 0.1777)
add("E C", e["arms"]["C"], 0.1712)
add("E C-B", e["contrasts"]["C_minus_B"]["mean"], -0.0065)
add("E C-B lo", e["contrasts"]["C_minus_B"]["lo"], -0.0104)
add("E C-B hi", e["contrasts"]["C_minus_B"]["hi"], -0.0029)
add("E B-A", e["contrasts"]["B_minus_A"]["mean"], -0.1179)

# ---------------- §6 实验 C：H5 阶段 A（test14） ----------------
h5a = load("results/h5/test14.json")
add("H5A high_fix", h5a["cell_J"]["high_fix"], 0.2177)
add("H5A high_ada", h5a["cell_J"]["high_ada"], 0.3822)
add("H5A mid_ada", h5a["cell_J"]["mid_ada"], 0.2323)
add("H5A low_ada", h5a["cell_J"]["low_ada"], 0.1297)
add("H5A delta_high", h5a["delta"]["high"]["mean"], 0.1645)
add("H5A delta_mid", h5a["delta"]["mid"]["mean"], 0.0146)
add("H5A delta_low", h5a["delta"]["low"]["mean"], -0.0880)
add("H5A trend", h5a["linear_contrast"]["mean"], 0.1262)
add("H5A high_minus_low", h5a["high_minus_low"]["mean"], 0.2524)

# ---------------- §6 实验 D：H5 阶段 B（test15） ----------------
h5b = load("results/h5b/test15.json")
for cell, fix, ada in (("high_b8", 0.1595, 0.2162), ("low_b8", 0.1595, 0.0992),
                       ("high_b12", 0.1685, 0.2764), ("low_b12", 0.1685, 0.1226),
                       ("high_b16", 0.1588, 0.2945), ("low_b16", 0.1588, 0.1271)):
    add(f"H5B {cell} fix", h5b["cells"][cell]["fix"], fix)
    add(f"H5B {cell} ada", h5b["cells"][cell]["ada"], ada)
add("H5B interaction", h5b["budget_x_obs_interaction"]["mean"], 0.0504)
add("H5B obs b8", h5b["obs_effect_by_budget"]["b8"]["mean"], 0.1170)
add("H5B obs b12", h5b["obs_effect_by_budget"]["b12"]["mean"], 0.1538)
add("H5B obs b16", h5b["obs_effect_by_budget"]["b16"]["mean"], 0.1673)

# ---------------- 报告 ----------------
failures = [{"label": l, "actual": a, "expected": e, "diff": a - e}
            for l, a, e in checks if abs(a - e) > TOL]
out = {"n_checks": len(checks), "n_failures": len(failures), "tolerance": TOL,
       "failures": failures}
(ROOT / "results" / "paper-check.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"checked {len(checks)} values; failures {len(failures)} (tol={TOL})")
for f in failures:
    print(f"FAIL {f['label']}: actual {f['actual']:.6f} vs paper {f['expected']:.4f} "
          f"(diff {f['diff']:+.6f})")
sys.exit(0 if not failures else 1)
