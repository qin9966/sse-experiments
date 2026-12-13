#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2 的冻结前审计：文档↔代码一致性 + 公平性（信息/能力/资源/训练成本）。

对应反馈意见 §六 的三项审查：

1. 检查 docs/phase0/01、02、04 与代码是否在 H1 定义、调参规则、效用函数、统计方法上一致；
2. 检查自适应臂与对照臂在信息、能力、资源计量、训练成本上是否公平可比；
3. 基于 pilot 的配对数据重算样本量（由 ``scripts/phase2_pilot.py`` 产出）。

本脚本只读、只报告，不修改配置、不写 test。

    C:\\Python313\\python.exe scripts/phase2_audit.py --out results/phase2-audit/audit.json
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.agents.baseline_agent import baseline_arms  # noqa: E402
from sse.agents.runner import run_many  # noqa: E402
from sse.config import load_env_config  # noqa: E402
from sse.environment.task import Observation  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402
from sse.evaluation.metrics import summarize, utility, utility_from_log  # noqa: E402
from sse.scheduling.adaptive import FEATURE_NAMES  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402

DOCUMENTED_OBSERVATION_FIELDS = [
    "difficulty_estimate", "cues", "remaining_compute", "remaining_calls",
    "remaining_tools", "remaining_memory", "step_index", "last_outcome",
    # 路线 B（阶段 4.2）：暴露当前子任务 kind，使 verify 只在机会出现时可用；
    # 对所有策略一视同仁，不改变任务/奖励/预算。
    "verify_available",
    "check_result",
]

FORBIDDEN_TOKENS = ("chain", "uniforms", "alpha_shift", "snapshot", "privileged", "ground_truth")


def harness_sources() -> list[Path]:
    return sorted((ROOT / "sse" / "scheduling").glob("*.py"))


def audit_observation_contract() -> dict:
    fields = [f.name for f in dataclasses.fields(Observation)]
    return {"ok": fields == DOCUMENTED_OBSERVATION_FIELDS,
            "fields": fields, "documented": DOCUMENTED_OBSERVATION_FIELDS}


def audit_policy_hidden_access() -> dict:
    """用 AST 检查策略代码有没有读取隐藏字段（文档字符串不算）。"""
    import ast

    hits = []
    for path in harness_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_TOKENS:
                hits.append({"file": path.name, "token": node.attr, "line": node.lineno})
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    node.func.attr in {"snapshot", "ground_truth"}:
                hits.append({"file": path.name, "token": node.func.attr, "line": node.lineno})
    return {"ok": not hits, "hits": hits}


def audit_budget_equality(cfg, structure) -> dict:
    arms = baseline_arms(cfg, structure)
    bad = []
    for name, policy in arms.items():
        sig = inspect.signature(type(policy).__init__)
        if "budget" in sig.parameters:
            bad.append({"arm": name, "reason": "构造器接受 budget 参数，可能绕过共享预算"})
    return {"ok": not bad, "arms": list(arms), "budget": cfg.budget.as_tuple(), "violations": bad}


def audit_utility_consistency(cfg, structure) -> dict:
    tasks = TaskGenerator(cfg).sample_many("dev", n=30)
    policy = baseline_arms(cfg, structure)["heuristic_cue"]
    records = run_many(policy, tasks, structure, cfg, seed=0)
    diffs = []
    for r in records:
        row = {"success": r.success, "compute": r.compute, "latency": r.latency,
               "violations": r.violations}
        diffs.append(abs(utility(r, cfg.utility) - utility_from_log(row, cfg.utility)))
    lam = cfg.utility
    return {"ok": max(diffs) < 1e-12, "max_diff": max(diffs),
            "lambda_c": lam.lambda_c, "lambda_l": lam.lambda_l, "lambda_f": lam.lambda_f}


def audit_tuning(exp_cfg, baselines) -> dict:
    tuning = baselines["tuning"]
    arms = baselines["arms"]
    products = {}
    for arm in arms:
        grid = arm.get("tuning_grid") or {}
        product = 1
        for values in grid.values():
            product *= len(values)
        products[arm["id"]] = product
    ok = (len(set(products.values())) == 1
          and all(p == tuning["n_eval_max"] for p in products.values())
          and tuning.get("split") == "val"
          and tuning.get("compute_units_per_task") == "same_as_budget")
    return {"ok": ok, "n_eval_max": tuning["n_eval_max"], "products": products,
            "split": tuning.get("split")}


def audit_preregistration(exp_cfg) -> dict:
    prereg = exp_cfg["pre_registration"]
    phase2 = exp_cfg["experiments"]["phase2_separation"]
    contrasts = {c["name"] for c in phase2["contrasts"]}
    family = phase2["family"]
    family_names = {entry["name"] for entry in family}
    size = sum(len(entry["outcomes"]) for entry in family)
    secondary = phase2.get("key_secondary_family") or []
    sec_size = sum(len(e["outcomes"]) for e in secondary)
    checks = {
        "primary_endpoint_E_J": prereg["primary_endpoint"] == "E_J",
        "primary_contrast_exists": prereg["primary_contrast"] in contrasts,
        "qualifying_contrast_exists": prereg["qualifying_contrast"] in contrasts,
        "family_names_are_contrasts": family_names <= contrasts,
        "family_size_2": size == 2,
        "secondary_family_size_2": sec_size == 2,
        "seeds_match": prereg["n_seeds"] == len(prereg["seeds"]),
        "frozen_consistent": (not prereg["frozen"]) or
                             (prereg.get("status") == "frozen" and bool(prereg.get("frozen_at"))),
        "qualifying_criterion_set": prereg.get("qualifying_criterion") in {"superiority", "delta_min"},
    }
    return {"ok": all(checks.values()), "checks": checks, "family_size": size,
            "secondary_family_size": sec_size, "status": prereg.get("status"),
            "frozen": prereg["frozen"], "qualifying_criterion": prereg.get("qualifying_criterion")}


def audit_adaptive_features() -> dict:
    return {"ok": len(FEATURE_NAMES) >= 6, "features": list(FEATURE_NAMES),
            "note": "特征只来自 Observation；不含需求链、成败抽样与评估器内部状态"}


def audit_training_cost(exp_cfg, baselines) -> dict:
    dev = exp_cfg["development_budget"]
    tuning = baselines["tuning"]
    simple_arms = len(baselines["arms"]) - 2  # 减去两个 adaptive 臂
    tuning_runs_per_arm = 1
    for values in (baselines["arms"][0].get("tuning_grid") or {}).values():
        tuning_runs_per_arm *= len(values)
    tuning_runs_per_arm *= tuning["tasks_per_eval"]
    n_configs = tuning["n_eval_max"]
    primary_eps = dev["training"]["adaptive_episodes_per_config"]
    full_eps = dev["training"]["full_episodes_per_config"]
    primary_runs = primary_eps * n_configs
    full_runs = full_eps * n_configs
    return {
        "ok": primary_runs == tuning_runs_per_arm and full_runs > primary_runs,
        "tuning_runs_per_simple_arm": tuning_runs_per_arm,
        "simple_arms_total_tuning_runs": tuning_runs_per_arm * simple_arms,
        "adaptive_primary_episodes": primary_eps,
        "adaptive_primary_training_runs": primary_runs,
        "adaptive_full_episodes": full_eps,
        "adaptive_full_training_runs": full_runs,
        "ratio_full_to_primary": full_runs / max(1, primary_runs),
        "equal_to_tuning": primary_runs == tuning_runs_per_arm,
        "disclosure": "主臂训练量与简单臂调参量相等；full 预算臂单列为敏感性分析，不进确认性族",
    }


def audit_execution_usage(cfg, structure) -> dict:
    tasks = TaskGenerator(cfg).sample_many("dev", n=100)
    out = {}
    for name, policy in baseline_arms(cfg, structure).items():
        records = run_many(policy, tasks, structure, cfg, seed=0)
        stats = summarize(records, cfg.utility)
        out[name] = {"E_C": stats["E_C"], "SR": stats["SR"],
                     "mean_calls": sum(r.steps for r in records) / len(records),
                     "violation_rate": stats["violation_rate"]}
    return {"ok": all(v["violation_rate"] == 0 for v in out.values()), "usage": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 2 冻结前审计")
    ap.add_argument("--out", default="results/phase2-audit/audit.json")
    args = ap.parse_args(argv)

    cfg = load_env_config()
    structure = Structure.from_config(cfg)
    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    baselines = yaml.safe_load((ROOT / "configs" / "baselines.yaml").read_text(encoding="utf-8"))

    audit = {
        "config_hash": cfg.hash,
        "consistency": {
            "observation_contract": audit_observation_contract(),
            "hidden_access": audit_policy_hidden_access(),
            "utility": audit_utility_consistency(cfg, structure),
            "tuning": audit_tuning(exp_cfg, baselines),
            "preregistration": audit_preregistration(exp_cfg),
            "adaptive_features": audit_adaptive_features(),
        },
        "fairness": {
            "budget_equality": audit_budget_equality(cfg, structure),
            "execution_usage": audit_execution_usage(cfg, structure),
            "training_cost": audit_training_cost(exp_cfg, baselines),
        },
    }
    audit["ok"] = all(
        section["ok"] for group in ("consistency", "fairness") for section in audit[group].values()
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"\n写入 {out}")
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
