#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 0 配置校验器。

用途：把 docs/phase0/07-config-schema.md 里声明的约束变成会失败的代码（规范 §12：
「使用清晰的接口和自动化测试」；阶段 0：「将本规范转化为具体的接口、配置模式和测试」）。

运行（需要 PyYAML，仅 C:\\Python313 有）：
    C:\\Python313\\python.exe scripts/phase0/validate_configs.py
    C:\\Python313\\python.exe scripts/phase0/validate_configs.py --json

退出码：0 全部通过；1 有错误。警告不改变退出码，但在输出中显式标注 [WARN]。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"

EFFECT_ENCODING_STATEMENT = "effect coding -1/2,+1/2"

# docs/phase0/04 §2.4 的族大小；配置与文档必须一致（族大小 = Σ len(outcomes)）
EXPECTED_FAMILY_SIZES = {
    "phase2_separation": 2,
    "phase3_nonstationary": 1,
    "phase3b_drift_boundary": 2,
    "phase3c_observability": 1,
    "phase3d_feedback_learnability": 2,
    "phase4_factorial_codesign": 2,
    "phase5_capability_boundary": 4,
    "phase6_boundary_scaling": 0,
}

# 每个实验块预先声明的固定维度（docs/phase0/05 §5、SSE_THEORY §3）
EXPECTED_CONTROLLED = {
    "phase2_separation": {"S": 0, "E": 0},
    "phase3_nonstationary": {"S": 0, "Sch": 1, "E": 1},
}

ALLOWED_FEEDBACK = {"none", "binary", "full"}
ALLOWED_NS_MODES = {"stationary", "periodic_switch", "random_switch", "drift"}
ALLOWED_DRIFTS = {"cue_permutation", "difficulty_shift", "p_threshold_shift", "budget_shift"}
ALLOWED_OBSERVATION_MASKS = {"difficulty_estimate", "cues", "last_outcome"}
ALLOWED_SCHEDULERS = {"fixed", "heuristic", "adaptive", "random", "oracle"}
ALLOWED_HYPOTHESES = {"H1", "H2", "H3", "H4", "H5", "H6"}
ALLOWED_CALIBRATION = {"uncalibrated", "calibrated"}


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        # 每个实验块的确认性检验族大小（= Σ outcomes），用于与 docs/phase0/04 §2.4 对照
        self.family_sizes: dict[str, int] = {}

    def error(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def warn(self, where: str, msg: str) -> None:
        self.warnings.append(f"{where}: {msg}")

    def check(self, cond: bool, where: str, msg: str) -> bool:
        if not cond:
            self.error(where, msg)
        return cond


def logistic(x: float) -> float:
    # 数值稳定的 logistic
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def p_success(alpha: float, gamma: float, difficulty: int) -> float:
    return logistic(alpha - gamma * difficulty)


def load_yaml(name: str, rep: Report) -> dict[str, Any] | None:
    path = CONFIG_DIR / name
    if not path.is_file():
        rep.error(name, "文件不存在")
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # 语法错误
        rep.error(name, f"YAML 解析失败: {exc}")
        return None
    if not isinstance(data, dict):
        rep.error(name, "顶层必须是映射（mapping）")
        return None
    return data


# ---------------------------------------------------------------------------
# environment.yaml
# ---------------------------------------------------------------------------
def validate_environment(cfg: dict[str, Any], rep: Report) -> None:
    w = "environment.yaml"

    rep.check(cfg.get("schema_version") == "0.1", w, "schema_version 必须为 \"0.1\"")

    meta = cfg.get("meta") or {}
    status = meta.get("calibration_status")
    rep.check(status in ALLOWED_CALIBRATION, w, f"meta.calibration_status 必须是 {sorted(ALLOWED_CALIBRATION)}")
    if status == "uncalibrated":
        rep.warn(w, "校准状态为 uncalibrated：按规范 §12 不得据此跑正式实验（只能跑 pilot/冒烟）")

    caps = cfg.get("capabilities") or []
    rep.check(isinstance(caps, list) and len(caps) >= 2, w, "capabilities 至少需要 2 项")
    names, kinds = set(), set()
    max_cost = 0
    for i, cap in enumerate(caps):
        where = f"{w}#capabilities[{i}]"
        if not isinstance(cap, dict):
            rep.error(where, "必须是映射")
            continue
        name, kind = cap.get("name"), cap.get("kind")
        rep.check(isinstance(name, str) and name, where, "name 必须是非空字符串")
        rep.check(isinstance(kind, str) and kind, where, "kind 必须是非空字符串")
        if name in names:
            rep.error(where, f"name 重复: {name}")
        if kind in kinds:
            # 允许同一 kind 的多个能力变体（如 reason_quick / reason_deep）；
            # 线索向量按 kind 去重，能力选择按 name。
            rep.warn(where, f"kind 重复（能力变体，允许）: {kind}")
        names.add(name)
        kinds.add(kind)

        cost = cap.get("cost")
        latency = cap.get("latency_ticks")
        max_calls = cap.get("max_calls")
        alpha, gamma = cap.get("alpha"), cap.get("gamma")
        for field, value in (("cost", cost), ("latency_ticks", latency), ("max_calls", max_calls)):
            rep.check(isinstance(value, int) and value >= 1, where, f"{field} 必须是 ≥1 的整数")
        if isinstance(cost, int):
            max_cost = max(max_cost, cost)
        rep.check(isinstance(alpha, (int, float)), where, "alpha 必须是数值")
        rep.check(isinstance(gamma, (int, float)) and gamma > 0, where, "gamma 必须是 >0 的数值")

        if isinstance(alpha, (int, float)) and isinstance(gamma, (int, float)) and gamma > 0:
            ps = [p_success(float(alpha), float(gamma), d) for d in range(1, 6)]
            rep.check(all(a > b for a, b in zip(ps, ps[1:])), where, "p_success(d) 必须随难度严格递减")
            rep.check(0.05 <= ps[0] <= 0.99, where, f"p_success(1)={ps[0]:.3f} 超出 [0.05,0.99]")
            rep.check(0.01 <= ps[4] <= 0.90, where, f"p_success(5)={ps[4]:.3f} 超出 [0.01,0.90]")

        deps = cap.get("deps")
        rep.check(isinstance(deps, list), where, "deps 必须是列表")
        if isinstance(deps, list):
            for dep in deps:
                rep.check(isinstance(dep, str), where, "deps 的元素必须是字符串")
                # deps 引用 kind；延后到全部解析完再检查（见下）

    # deps 的 kind 必须存在
    for i, cap in enumerate(caps):
        if not isinstance(cap, dict):
            continue
        for dep in cap.get("deps") or []:
            if isinstance(dep, str) and dep not in kinds:
                rep.error(f"{w}#capabilities[{i}]", f"deps 引用了不存在的能力 kind: {dep}")

    tasks = cfg.get("tasks") or {}
    levels = tasks.get("difficulty_levels")
    weights = tasks.get("difficulty_weights")
    rep.check(levels == [1, 2, 3, 4, 5], w, "tasks.difficulty_levels 必须为 [1,2,3,4,5]（本仓库约定）")
    if isinstance(levels, list) and isinstance(weights, list):
        rep.check(len(levels) == len(weights), w, "difficulty_levels 与 difficulty_weights 长度必须相同")
        if len(levels) == len(weights) and weights:
            total = sum(weights)
            rep.check(abs(total - 1.0) < 1e-6, w, f"difficulty_weights 之和必须为 1（当前 {total:.6f}）")
            rep.check(all(wt > 0 for wt in weights), w, "difficulty_weights 必须全为正")

    acc = tasks.get("cue_accuracy")
    rep.check(isinstance(acc, (int, float)) and 0.5 < acc <= 1.0, w, "tasks.cue_accuracy 必须在 (0.5, 1.0]")
    dnoise = tasks.get("difficulty_noise")
    rep.check(isinstance(dnoise, int) and dnoise >= 0, w, "tasks.difficulty_noise 必须是 ≥0 的整数")
    rep.check(tasks.get("feedback") in ALLOWED_FEEDBACK, w, f"tasks.feedback 必须是 {sorted(ALLOWED_FEEDBACK)}")
    if tasks.get("feedback") == "full":
        rep.warn(w, "feedback=full 会泄露隐藏需求类型：只允许预言机/调试使用，不得进入正式比较")

    chain = tasks.get("chain_length") or {}
    base, per_levels, cmax = chain.get("base"), chain.get("per_levels"), chain.get("max")
    for field, value in (("base", base), ("per_levels", per_levels), ("max", cmax)):
        rep.check(isinstance(value, int) and value >= 1, w, f"tasks.chain_length.{field} 必须是 ≥1 的整数")
    if all(isinstance(v, int) for v in (base, per_levels, cmax)):
        rep.check(base <= cmax, w, "chain_length.base 不得大于 chain_length.max")
        k5 = min(base + (5 - 1) // per_levels, cmax)
        rep.check(k5 <= 3, w, f"d=5 时链长 {k5} 超过 3：阶段 1 的预言机穷举会变慢（docs/phase0/01 §4.4）")

    horizon = tasks.get("horizon") or {}
    rep.check(isinstance(horizon.get("base"), int) and horizon.get("base", 0) >= 2, w, "tasks.horizon.base 必须 ≥2")
    rep.check(
        isinstance(horizon.get("per_difficulty"), int) and horizon.get("per_difficulty", -1) >= 0,
        w,
        "tasks.horizon.per_difficulty 必须 ≥0",
    )

    budget = cfg.get("budget") or {}
    scale = budget.get("scale", 1.0)
    rep.check(isinstance(scale, (int, float)) and scale > 0, w, "budget.scale 必须是 >0 的数值")
    for field in ("compute_units", "module_calls", "tool_calls", "memory_slots", "interactions"):
        value = budget.get(field)
        rep.check(isinstance(value, int) and value >= 0, w, f"budget.{field} 必须是 ≥0 的整数")
    compute_units = budget.get("compute_units")
    if isinstance(compute_units, int):
        rep.check(compute_units >= max_cost, w, f"budget.compute_units({compute_units}) 小于最贵能力的成本({max_cost})")
        # 至少要够走完一条最长链
        if isinstance(base, int) and isinstance(per_levels, int) and isinstance(cmax, int):
            rep.check(
                compute_units >= cmax * 1,
                w,
                "budget.compute_units 至少要能覆盖一条最长链（最便宜能力）",
            )
    ticks_cap = budget.get("ticks_cap")
    rep.check(ticks_cap is None or (isinstance(ticks_cap, int) and ticks_cap >= 1), w, "budget.ticks_cap 必须为 null 或 ≥1 整数")

    structure = cfg.get("structure") or {}
    n_enabled = structure.get("capability_count", len(caps))
    rep.check(isinstance(n_enabled, int) and 2 <= n_enabled <= len(caps), w,
              f"structure.capability_count 必须是 2..{len(caps)} 的整数")

    # 预言机性质：DP 忽略 max_calls；若 max_calls 小于总预算，预言机退化为上界
    if isinstance(compute_units, int):
        for i, cap in enumerate(caps):
            mc = cap.get("max_calls") if isinstance(cap, dict) else None
            if isinstance(mc, int) and mc < compute_units:
                rep.warn(w, f"capabilities[{i}].max_calls({mc}) < budget.compute_units({compute_units})："
                            "预言机 DP 忽略 max_calls，此时 π* 与头寸是上界（docs/phase0/01 §4.4）")

    splits = cfg.get("splits") or {}
    for split in ("dev", "val", "test"):
        block = splits.get(split) or {}
        rep.check(isinstance(block.get("size"), int) and block.get("size", 0) > 0, w, f"splits.{split}.size 必须是正整数")
        rep.check(isinstance(block.get("seed_base"), int), w, f"splits.{split}.seed_base 必须是整数")
    seed_bases = [splits.get(s, {}).get("seed_base") for s in ("dev", "val", "test")]
    if all(isinstance(x, int) for x in seed_bases):
        rep.check(len(set(seed_bases)) == 3, w, "三个 split 的 seed_base 必须互不相同（防止任务集重叠）")

    ns = cfg.get("nonstationarity") or {}
    rep.check(ns.get("mode") in ALLOWED_NS_MODES, w, f"nonstationarity.mode 必须是 {sorted(ALLOWED_NS_MODES)}")
    if ns.get("mode") != "stationary":
        rep.check(
            isinstance(ns.get("switch_every_tasks"), int) and ns.get("switch_every_tasks", 0) >= 1,
            w,
            "非平稳模式下 switch_every_tasks 必须 ≥1",
        )
        rep.check(ns.get("drift") in ALLOWED_DRIFTS, w, f"nonstationarity.drift 必须是 {sorted(ALLOWED_DRIFTS)}")
        rep.check(isinstance(ns.get("budget_factor", 1.0), (int, float)) and ns.get("budget_factor", 1.0) > 0,
                  w, "nonstationarity.budget_factor 必须是 >0 的数值（budget_shift 用）")

    utility = cfg.get("utility") or {}
    for field in ("lambda_c", "lambda_l", "lambda_f"):
        value = utility.get(field)
        rep.check(isinstance(value, (int, float)) and value >= 0, w, f"utility.{field} 必须是 ≥0 的数值")


# ---------------------------------------------------------------------------
# baselines.yaml
# ---------------------------------------------------------------------------
def resolve_reference(ref: str, docs: dict[str, dict[str, Any]], rep: Report, where: str) -> Any:
    """解析 "file.yaml#/a/b" 形式的跨文件引用。"""
    if not isinstance(ref, str) or "#" not in ref:
        rep.error(where, f"引用格式必须是 file.yaml#/path，收到 {ref!r}")
        return None
    fname, pointer = ref.split("#", 1)
    if fname not in docs:
        rep.error(where, f"引用的文件未加载: {fname}")
        return None
    node: Any = docs[fname]
    for part in [p for p in pointer.split("/") if p]:
        if not isinstance(node, dict) or part not in node:
            rep.error(where, f"引用路径不存在: {ref}")
            return None
        node = node[part]
    return node


def validate_baselines(cfg: dict[str, Any], docs: dict[str, dict[str, Any]], rep: Report) -> None:
    w = "baselines.yaml"
    rep.check(cfg.get("schema_version") == "0.1", w, "schema_version 必须为 \"0.1\"")

    for key in ("budget_source", "observation_source", "feedback_source"):
        resolve_reference(cfg.get(key), docs, rep, f"{w}#{key}")

    tuning = cfg.get("tuning") or {}
    n_eval_max = tuning.get("n_eval_max")
    rep.check(isinstance(n_eval_max, int) and n_eval_max >= 1, w, "tuning.n_eval_max 必须是正整数")
    rep.check(
        isinstance(tuning.get("tasks_per_eval"), int) and tuning.get("tasks_per_eval", 0) >= 1,
        w,
        "tuning.tasks_per_eval 必须是正整数",
    )
    rep.check(tuning.get("split") == "val", w, "tuning.split 必须是 val（防信息泄漏）")
    rep.check(
        tuning.get("compute_units_per_task") == "same_as_budget",
        w,
        "tuning.compute_units_per_task 必须是 \"same_as_budget\"（docs/phase0/03 §3.2）",
    )

    env_caps = docs.get("environment.yaml", {}).get("capabilities") or []
    cap_names = {c.get("name") for c in env_caps if isinstance(c, dict)}

    arms = cfg.get("arms") or []
    rep.check(len(arms) >= 2, w, "arms 至少需要 2 个")
    arm_ids: set[str] = set()
    n_configs_all: list[int] = []
    for i, arm in enumerate(arms):
        where = f"{w}#arms[{i}]"
        if not isinstance(arm, dict):
            rep.error(where, "必须是映射")
            continue
        arm_id = arm.get("id")
        rep.check(isinstance(arm_id, str) and arm_id, where, "id 必须是非空字符串")
        rep.check(arm_id not in arm_ids, where, f"id 重复: {arm_id}")
        arm_ids.add(arm_id)
        rep.check(arm.get("scheduler") in ALLOWED_SCHEDULERS, where, f"scheduler 必须是 {sorted(ALLOWED_SCHEDULERS)}")
        rep.check(isinstance(arm.get("params"), dict), where, "params 必须是映射")
        rep.check(isinstance(arm.get("hypothesis_role"), str), where, "hypothesis_role 必须写明")
        if "variant" in arm:
            rep.check(isinstance(arm.get("variant"), str) and arm["variant"],
                      where, "variant 若给出必须是非空字符串")

        grid = arm.get("tuning_grid")
        declared = arm.get("n_configs")
        if isinstance(grid, dict) and grid:
            sizes = []
            for key, values in grid.items():
                if not isinstance(values, list) or not values:
                    rep.error(where, f"tuning_grid.{key} 必须是非空列表")
                    sizes.append(0)
                else:
                    sizes.append(len(values))
            product = math.prod(sizes) if sizes else 0
            if isinstance(declared, int):
                rep.check(product == declared, where, f"tuning_grid 组合数 {product} 与声明的 n_configs {declared} 不一致")
                n_configs_all.append(declared)
                if isinstance(n_eval_max, int):
                    rep.check(product <= n_eval_max, where, f"组合数 {product} 超过 tuning.n_eval_max {n_eval_max}")
        else:
            rep.error(where, "tuning_grid 必须是非空映射（调参预算可比性，docs/phase0/03 §3.2）")

        if arm.get("scheduler") == "fixed":
            pipeline = (arm.get("params") or {}).get("pipeline") or []
            rep.check(isinstance(pipeline, list) and len(pipeline) >= 1, where, "fixed 臂必须有非空 params.pipeline")
            for cap in pipeline:
                rep.check(cap in cap_names, where, f"pipeline 中的 {cap!r} 不是 environment.yaml 里的能力名")
            if isinstance(grid, dict):
                for pipe in grid.get("pipeline") or []:
                    for cap in pipe:
                        rep.check(cap in cap_names, where, f"tuning_grid.pipeline 中的 {cap!r} 不是合法能力名")
        if arm.get("scheduler") == "adaptive":
            rep.check(
                arm.get("mode") in {"offline_fit_freeze", "online_update"},
                where,
                "adaptive 的 mode 必须是 offline_fit_freeze（阶段 2）或 online_update（阶段 3）",
            )

    if n_configs_all:
        rep.check(len(set(n_configs_all)) == 1, w, f"各臂调参组合数必须相同，当前 {sorted(set(n_configs_all))}")

    privileged = cfg.get("privileged") or []
    priv_ids = {p.get("id") for p in privileged if isinstance(p, dict)}
    rep.check("oracle" in priv_ids, w, "privileged 中必须声明 oracle（用于头寸与遗憾）")
    rep.check(not (priv_ids & arm_ids), w, "oracle 不得出现在 arms 中（它不是公平基线）")


# ---------------------------------------------------------------------------
# experiments.yaml
# ---------------------------------------------------------------------------
def validate_experiments(cfg: dict[str, Any], docs: dict[str, dict[str, Any]], rep: Report) -> None:
    w = "experiments.yaml"
    rep.check(cfg.get("schema_version") == "0.1", w, "schema_version 必须为 \"0.1\"")

    prereg = cfg.get("pre_registration") or {}
    seeds = prereg.get("seeds") or []
    n_seeds = prereg.get("n_seeds")
    rep.check(isinstance(seeds, list) and len(seeds) > 0, w, "pre_registration.seeds 必须是非空显式列表")
    rep.check(isinstance(n_seeds, int) and n_seeds == len(seeds), w, "pre_registration.n_seeds 必须等于 seeds 长度")
    rep.check(len(set(seeds)) == len(seeds), w, "seeds 必须互不相同（重复种子会伪造功效）")
    rep.check(all(isinstance(s, int) and s >= 0 for s in seeds), w, "seeds 必须是非负整数")
    alpha, power = prereg.get("alpha"), prereg.get("power")
    rep.check(isinstance(alpha, (int, float)) and 0 < alpha < 1, w, "alpha 必须在 (0,1)")
    rep.check(isinstance(power, (int, float)) and 0 < power < 1, w, "power 必须在 (0,1)")
    dmin_sr, deq_sr = prereg.get("delta_min_sr"), prereg.get("delta_eq_sr")
    dmin_j, deq_j = prereg.get("delta_min_j"), prereg.get("delta_eq_j")
    for name, dmin, deq in (("SR", dmin_sr, deq_sr), ("J", dmin_j, deq_j)):
        rep.check(
            isinstance(dmin, (int, float)) and isinstance(deq, (int, float)) and 0 < deq < dmin,
            w,
            f"{name} 口径必须满足 0 < delta_eq < delta_min（判定区间不得重叠，docs/phase0/04 §2.5）",
        )
    rep.check(prereg.get("inference_unit") == "seed", w, "inference_unit 必须是 seed（种子为独立单位）")
    rep.check(prereg.get("multiplicity_correction") == "holm", w, "multiplicity_correction 必须是 holm")
    rep.check(prereg.get("equivalence_method") == "tost_90ci", w, "equivalence_method 必须是 tost_90ci")
    if prereg.get("frozen"):
        rep.check(prereg.get("status") == "frozen", w, "frozen=true 时 status 必须是 frozen")
        rep.check(bool(prereg.get("frozen_at")), w, "frozen=true 时必须记录 frozen_at")
        rep.check(prereg.get("qualifying_criterion") in {"superiority", "delta_min"},
                  w, "qualifying_criterion 必须是 superiority 或 delta_min")
        rep.check(bool(prereg.get("freeze_note")), w, "frozen=true 时必须写明 freeze_note（含披露）")
        rep.warn(w, "预注册已冻结：本次运行将使用 test 划分；冻结后的任何改动都必须新建实验")

    sweep = prereg.get("lambda_c_sweep") or []
    rep.check(isinstance(sweep, list) and len(sweep) >= 3, w, "lambda_c_sweep 至少需要 3 个水平（帕累托前沿）")
    env_utility = (docs.get("environment.yaml") or {}).get("utility") or {}
    lam_c = env_utility.get("lambda_c")
    if isinstance(lam_c, (int, float)) and sweep:
        rep.check(
            any(abs(lam_c - s) < 1e-12 for s in sweep),
            w,
            f"environment.yaml 的 utility.lambda_c={lam_c} 必须出现在 lambda_c_sweep 中（否则主结果落在扫描之外）",
        )

    arm_ids = {a.get("id") for a in (docs.get("baselines.yaml") or {}).get("arms") or [] if isinstance(a, dict)}
    exp = cfg.get("experiments") or {}
    expected = {
        "phase2_separation",
        "phase3_nonstationary",
        "phase4_factorial_codesign",
        "phase5_capability_boundary",
        "phase6_boundary_scaling",
    }
    rep.check(expected.issubset(exp.keys()), w, f"缺少实验块: {sorted(expected - set(exp.keys()))}")

    for name, block in exp.items():
        where = f"{w}#experiments.{name}"
        block_name = name
        if not isinstance(block, dict):
            rep.error(where, "必须是映射")
            continue
        hyps = block.get("hypotheses") or ([block["hypothesis"]] if "hypothesis" in block else [])
        rep.check(bool(hyps), where, "必须声明 hypothesis 或 hypotheses")
        for hyp in hyps:
            rep.check(hyp in ALLOWED_HYPOTHESES, where, f"未知假设: {hyp}")
        rep.check(isinstance(block.get("tasks_per_seed"), int) and block.get("tasks_per_seed", 0) > 0,
                  where, "tasks_per_seed 必须是正整数")
        rep.check(str(block.get("split", "")).startswith("test"), where,
                  "确认性实验的 split 必须以 test 开头（test / test3 等留出划分）")

        if "arms" in block:
            for arm in block["arms"]:
                if arm in arm_ids:
                    continue
                # phase5 用配置 id 引用 phase4
                ids4 = {c.get("id") for c in (exp.get("phase4_factorial_codesign", {}).get("configs") or [])}
                rep.check(arm in ids4, where, f"arms 中的 {arm!r} 既不是 baselines 的臂，也不是 phase4 的配置 id")

        contrasts = block.get("contrasts") or []
        contrast_names = set()
        for i, c in enumerate(contrasts):
            if not isinstance(c, dict) or "name" not in c:
                rep.error(f"{where}.contrasts[{i}]", "每个对比必须含 name")
                continue
            contrast_names.add(c["name"])
            for arm in c.get("arms") or []:
                if arm in arm_ids:
                    continue
                ids4 = {x.get("id") for x in (exp.get("phase4_factorial_codesign", {}).get("configs") or [])}
                rep.check(arm in ids4, f"{where}.contrasts[{i}]", f"未知臂: {arm!r}")

        family = block.get("family")
        if family is None:
            family = []
        if not isinstance(family, list):
            rep.error(where, "family 必须是列表（允许空列表，表示无确认性检验）")
            family = []
        allowed_outcomes = set(block.get("primary_outcomes") or []) | set(block.get("co_primary_outcomes") or [])
        estimands = set(block.get("estimands") or [])
        family_size = 0
        for i, entry in enumerate(family):
            fw = f"{where}.family[{i}]"
            if not isinstance(entry, dict) or "name" not in entry:
                rep.error(fw, "族条目必须是 {name: ..., outcomes: [...]} 形式的映射")
                continue
            entry_name = entry["name"]
            rep.check(entry_name in contrast_names or entry_name in estimands, fw,
                      f"族条目 {entry_name!r} 既不是该实验的 contrast，也不是 estimand（族定义悬空）")
            outcomes = entry.get("outcomes")
            if not isinstance(outcomes, list) or not outcomes:
                rep.error(fw, "族条目必须给出非空 outcomes 列表")
                continue
            for outcome in outcomes:
                rep.check(outcome in allowed_outcomes, fw,
                          f"outcome {outcome!r} 不在 primary_outcomes ∪ co_primary_outcomes 中")
                family_size += 1
        if family:
            rep.family_sizes[block_name] = family_size

        # 关键次要终点族：结构相同，但 outcomes 必须是 co_primary 里的指标
        secondary = block.get("key_secondary_family") or []
        if secondary:
            rep.check(isinstance(secondary, list), where, "key_secondary_family 必须是列表")
            co_primary = set(block.get("co_primary_outcomes") or [])
            for i, entry in enumerate(secondary):
                sw = f"{where}.key_secondary_family[{i}]"
                if not isinstance(entry, dict) or "name" not in entry:
                    rep.error(sw, "族条目必须是 {name, outcomes} 形式")
                    continue
                rep.check(entry["name"] in contrast_names or entry["name"] in estimands, sw,
                          f"族条目 {entry['name']!r} 不是该实验的 contrast/estimand")
                for outcome in entry.get("outcomes") or []:
                    rep.check(outcome in co_primary, sw,
                              f"次要族 outcome {outcome!r} 不在 co_primary_outcomes 中")

        for name_d in block.get("descriptive_contrasts") or []:
            rep.check(name_d in contrast_names, where,
                      f"descriptive_contrasts 里的 {name_d!r} 不是该实验的 contrast")
        for name_s in block.get("sensitivity_contrasts") or []:
            rep.check(name_s in contrast_names, where,
                      f"sensitivity_contrasts 里的 {name_s!r} 不是该实验的 contrast")

    # 族大小必须与 docs/phase0/04 §2.4 一致（防止文档与配置漂移）
    for phase, expected in EXPECTED_FAMILY_SIZES.items():
        if phase in exp:
            actual = rep.family_sizes.get(phase, 0)
            rep.check(actual == expected, f"{w}#{phase}.family",
                      f"族大小为 {actual}，与 04 §2.4 预注册的 {expected} 不一致")

    # 每个实验块预先声明的固定维度必须与 05 §5 的定稿一致
    for phase, expected in EXPECTED_CONTROLLED.items():
        block = exp.get(phase)
        if not isinstance(block, dict):
            continue
        controlled = block.get("controlled") or {}
        for dim, value in expected.items():
            rep.check(controlled.get(dim) == value, f"{w}#{phase}.controlled",
                      f"{dim} 必须为 {value}（与 05 §5 的维度标签定稿一致），当前 {controlled.get(dim)!r}")

    policy = cfg.get("analysis_policy") or {}
    rep.check(policy.get("violation_runs") == "retain_exclude_from_primary",
              w, "analysis_policy.violation_runs 必须是 retain_exclude_from_primary")
    rate = policy.get("invalid_run_violation_rate")
    rep.check(isinstance(rate, (int, float)) and 0 < rate < 1,
              w, "analysis_policy.invalid_run_violation_rate 必须在 (0,1)")
    rep.check(policy.get("ci_adjustment") == "unadjusted_for_reporting",
              w, "analysis_policy.ci_adjustment 必须是 unadjusted_for_reporting")
    rep.check(policy.get("significance_adjustment") == "holm",
              w, "analysis_policy.significance_adjustment 必须是 holm")
    rep.check(isinstance(policy.get("unsupported_verdict_available"), bool),
              w, "analysis_policy.unsupported_verdict_available 必须是布尔值")
    if policy.get("unsupported_verdict_available") is False:
        rep.warn(w, "unsupported_verdict_available=false：按 04 §2.5，本阶段不得判「未支持」")

    # 阶段 6 的因素映射必须能落到 environment.yaml 的字段上，且水平在字段的合法范围内
    p6 = exp.get("phase6_boundary_scaling") or {}
    mapping = p6.get("factor_mapping") or {}
    rep.check(len(mapping) == 4, w, "phase6 必须声明 4 个因素（H, U, N, B）")
    env_doc = docs.get("environment.yaml") or {}
    for factor, spec in mapping.items():
        fw = f"{w}#phase6.factor_mapping.{factor}"
        if not isinstance(spec, dict):
            rep.error(fw, "必须是映射")
            continue
        path = spec.get("env_path")
        values = spec.get("values")
        rep.check(isinstance(values, list) and len(values) >= 2, fw, "每个因素至少 2 个水平")
        if isinstance(path, str):
            node: Any = env_doc
            ok = True
            for part in path.split("/"):
                if isinstance(node, dict) and part in node:
                    node = node[part]
                else:
                    ok = False
                    break
            rep.check(ok, fw, f"env_path {path!r} 在 environment.yaml 中无法解析")
            if ok and isinstance(values, list):
                # 水平必须落在目标字段的合法范围内（防止改配置后静默越界）
                if path == "structure/capability_count":
                    n_caps = len(env_doc.get("capabilities") or [])
                    for v in values:
                        rep.check(isinstance(v, int) and 2 <= v <= n_caps, fw,
                                  f"N 水平 {v!r} 超出 2..{n_caps}")
                elif path == "tasks/cue_accuracy":
                    for v in values:
                        rep.check(isinstance(v, (int, float)) and 0.5 < v <= 1.0, fw,
                                  f"cue_accuracy 水平 {v!r} 超出 (0.5, 1.0]")
                elif path == "budget/scale":
                    for v in values:
                        rep.check(isinstance(v, (int, float)) and v > 0, fw,
                                  f"budget.scale 水平 {v!r} 必须 > 0")
                elif path == "tasks/horizon/base":
                    for v in values:
                        rep.check(isinstance(v, int) and v >= 2, fw,
                                  f"horizon.base 水平 {v!r} 必须 ≥ 2")

    p4 = exp.get("phase4_factorial_codesign") or {}
    configs = p4.get("configs") or []
    rep.check(len(configs) == 8, w, f"phase4 必须有 8 个配置，当前 {len(configs)}")
    seen = set()
    for c in configs:
        if not isinstance(c, dict):
            rep.error(f"{w}#phase4.configs", "配置项必须是映射")
            continue
        cid = c.get("id")
        rep.check(cid in {"000", "001", "010", "011", "100", "101", "110", "111"}, w, f"非法配置 id: {cid!r}")
        if isinstance(cid, str) and len(cid) == 3:
            expect = f"{c.get('S')}{c.get('Sch')}{c.get('E')}"
            rep.check(cid == expect, f"{w}#phase4.{cid}", f"id {cid} 与 S/Sch/E 字段 ({expect}) 不一致")
        seen.add(cid)
        rep.check(all(c.get(k) in {0, 1} for k in ("S", "Sch", "E")), f"{w}#phase4.{cid}", "S/Sch/E 必须是 0 或 1")
    rep.check(len(seen) == 8, w, "phase4 的 8 个配置 id 必须齐全且不重复")
    rep.check(p4.get("isolation_contract") == "enforced", w, "phase4 必须声明 isolation_contract: enforced")
    rep.check(EFFECT_ENCODING_STATEMENT in str(p4.get("design", "")), w, "phase4.design 必须写明 ±1/2 效应编码")

    p6 = exp.get("phase6_boundary_scaling") or {}
    rep.check(len(p6.get("factor_mapping") or {}) == 4, w, "phase6 必须声明 4 个因素（H, U, N, B）")

    # ---- 主要终点 / 主要对照必须指向 phase2 里真实存在的对比 ----
    p2 = exp.get("phase2_separation") or {}
    p2_contrasts = {c.get("name") for c in (p2.get("contrasts") or []) if isinstance(c, dict)}
    for key in ("primary_contrast", "qualifying_contrast", "descriptive_contrast"):
        value = prereg.get(key)
        rep.check(value in p2_contrasts, w, f"pre_registration.{key}={value!r} 不是 phase2 的 contrast")
    rep.check(prereg.get("primary_endpoint") == "E_J", w, "primary_endpoint 必须是 E_J（feedback §三.1）")
    endpoints = set(prereg.get("key_secondary_endpoints") or [])
    rep.check("SR" in endpoints, w, "key_secondary_endpoints 必须包含 SR")

    # ---- 开发预算的三个口径必须自洽 ----
    dev = cfg.get("development_budget") or {}
    resolve_reference(dev.get("execution"), docs, rep, f"{w}#development_budget.execution")
    resolve_reference(dev.get("tuning"), docs, rep, f"{w}#development_budget.tuning")
    training = dev.get("training") or {}
    episodes = training.get("adaptive_episodes_per_config")
    full_episodes = training.get("full_episodes_per_config")
    rep.check(isinstance(episodes, int) and episodes >= 1, w,
              "development_budget.training.adaptive_episodes_per_config 必须是正整数")
    rep.check(isinstance(full_episodes, int) and full_episodes > (episodes or 0), w,
              "development_budget.training.full_episodes_per_config 必须大于主臂 episode 数")
    arm_eps = {a.get("id"): (a.get("training") or {}).get("episodes")
               for a in (docs.get("baselines.yaml") or {}).get("arms") or [] if isinstance(a, dict)}
    rep.check(arm_eps.get("adaptive_contextual") == episodes, w,
              f"adaptive_contextual 的 training.episodes={arm_eps.get('adaptive_contextual')} "
              f"与 development_budget 的 {episodes} 不一致")
    rep.check(arm_eps.get("adaptive_full_budget") == full_episodes, w,
              f"adaptive_full_budget 的 training.episodes={arm_eps.get('adaptive_full_budget')} "
              f"与 development_budget 的 {full_episodes} 不一致")

    # 主臂 / 敏感性臂必须指向 phase2 中真实存在的臂
    phase2 = exp.get("phase2_separation") or {}
    arm_ids = set(arm_eps)
    rep.check(phase2.get("adaptive_primary_arm") in arm_ids, w,
              "phase2.adaptive_primary_arm 不是 baselines 的臂")
    rep.check(phase2.get("adaptive_sensitivity_arm") in arm_ids, w,
              "phase2.adaptive_sensitivity_arm 不是 baselines 的臂")

    # ---- 阶段 3 自己的预注册（与阶段 2 的全局预注册分开）----
    p3 = exp.get("phase3_nonstationary") or {}
    p3_prereg = p3.get("preregistration") or {}
    if p3_prereg:
        p3_contrasts = {c.get("name") for c in (p3.get("contrasts") or []) if isinstance(c, dict)}
        rep.check(p3_prereg.get("primary_contrast") in p3_contrasts, w,
                  "phase3.preregistration.primary_contrast 不是 phase3 的 contrast")
        rep.check(p3_prereg.get("n_seeds") == len(p3_prereg.get("seeds") or []), w,
                  "phase3.preregistration.n_seeds 必须等于 seeds 长度")
        if p3_prereg.get("frozen"):
            rep.check(p3_prereg.get("status") == "frozen", w, "phase3 frozen=true 时 status 必须是 frozen")
            rep.check(bool(p3_prereg.get("frozen_at")), w, "phase3 frozen=true 时必须记录 frozen_at")
            rep.check(bool(p3_prereg.get("freeze_note")), w, "phase3 frozen=true 时必须写 freeze_note")
            rep.warn(w, "阶段 3 预注册已冻结：确认性运行将使用 test 的留出漂移模式")

    # ---- 阶段 3b 的预注册 ----
    p3b = exp.get("phase3b_drift_boundary") or {}
    p3b_prereg = p3b.get("preregistration") or {}
    if p3b_prereg:
        p3b_contrasts = {c.get("name") for c in (p3b.get("contrasts") or []) if isinstance(c, dict)}
        for name_p in p3b_prereg.get("primary_contrasts") or []:
            rep.check(name_p in p3b_contrasts, w,
                      f"phase3b.preregistration 里的 {name_p!r} 不是 phase3b 的 contrast")
        if p3b_prereg.get("n_seeds"):
            rep.check(p3b_prereg["n_seeds"] == len(p3b_prereg.get("seeds") or []), w,
                      "phase3b.n_seeds 必须等于 seeds 长度")
        if p3b_prereg.get("frozen"):
            rep.check(p3b_prereg.get("status") == "frozen", w, "phase3b frozen=true 时 status 必须是 frozen")
            rep.check(bool(p3b_prereg.get("frozen_at")), w, "phase3b frozen=true 时必须记录 frozen_at")
            rep.check(bool(p3b_prereg.get("freeze_note")), w, "phase3b frozen=true 时必须写 freeze_note")
            rep.warn(w, "阶段 3b 预注册已冻结：确认性运行将使用 test3")

    # ---- 阶段 3c 的预注册 ----
    p3c = exp.get("phase3c_observability") or {}
    p3c_prereg = p3c.get("preregistration") or {}
    if p3c_prereg:
        p3c_contrasts = {c.get("name") for c in (p3c.get("contrasts") or []) if isinstance(c, dict)}
        for name_p in p3c_prereg.get("primary_contrasts") or []:
            rep.check(name_p in p3c_contrasts, w,
                      f"phase3c.preregistration 里的 {name_p!r} 不是 phase3c 的 contrast")
        obs = (p3c.get("design") or {}).get("observability") or {}
        for cond, spec_obs in obs.items():
            for field_m in (spec_obs or {}).get("mask", []):
                rep.check(field_m in ALLOWED_OBSERVATION_MASKS, w,
                          f"phase3c 观测遮蔽字段 {field_m!r} 不在允许集合内")
        if p3c_prereg.get("frozen"):
            rep.check(p3c_prereg.get("status") == "frozen", w, "phase3c frozen=true 时 status 必须是 frozen")
            rep.check(bool(p3c_prereg.get("frozen_at")), w, "phase3c frozen=true 时必须记录 frozen_at")
            rep.check(bool(p3c_prereg.get("freeze_note")), w, "phase3c frozen=true 时必须写 freeze_note")
            rep.warn(w, "阶段 3c 预注册已冻结：确认性运行将使用 test4")

    outputs = cfg.get("outputs") or {}
    required = outputs.get("required") or []
    rep.check(len(required) >= 6, w, "outputs.required 必须覆盖规范 §10 的产出清单")
    for item in ("runs.csv", "summary.csv", "statistics.json", "accounting.csv"):
        rep.check(item in required, w, f"outputs.required 缺少 {item}")


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 0 配置校验")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = ap.parse_args(argv)

    rep = Report()
    docs: dict[str, dict[str, Any]] = {}
    for name in ("environment.yaml", "baselines.yaml", "experiments.yaml"):
        data = load_yaml(name, rep)
        if data is not None:
            docs[name] = data

    if "environment.yaml" in docs:
        validate_environment(docs["environment.yaml"], rep)
    if "baselines.yaml" in docs:
        validate_baselines(docs["baselines.yaml"], docs, rep)
    if "experiments.yaml" in docs:
        validate_experiments(docs["experiments.yaml"], docs, rep)

    ok = not rep.errors
    if args.json:
        print(json.dumps({"ok": ok, "errors": rep.errors, "warnings": rep.warnings,
                          "family_sizes": rep.family_sizes},
                         ensure_ascii=False, indent=2))
    else:
        for msg in rep.warnings:
            print(f"[WARN] {msg}")
        for msg in rep.errors:
            print(f"[ERROR] {msg}")
        if rep.family_sizes:
            sizes = ", ".join(f"{k}={v}" for k, v in rep.family_sizes.items())
            print(f"[INFO] 确认性检验族大小（Holm 的族内检验数）: {sizes}")
        status = "PASS" if ok else "FAIL"
        print(f"\n{status}: {len(rep.errors)} error(s), {len(rep.warnings)} warning(s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
