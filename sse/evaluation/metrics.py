"""指标：``J`` 的定义与聚合（docs/phase0/04-metrics-statistics.md §1）。"""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable, Mapping

from sse.config import UtilitySpec
from sse.environment.task import EpisodeRecord


def utility(record: EpisodeRecord, u: UtilitySpec) -> float:
    """单任务效用 ``J = R − λ_c·C − λ_l·L − λ_f·F``（F 只表示违规）。"""
    return (float(record.success)
            - u.lambda_c * record.compute
            - u.lambda_l * record.latency
            - u.lambda_f * record.violations)


def utility_from_log(row: Mapping, u: UtilitySpec) -> float:
    """从日志行（dict / CSV 行）重算 `J`——验收第 7 条用它核对。"""
    return (float(row["success"])
            - u.lambda_c * int(row["compute"])
            - u.lambda_l * int(row["latency"])
            - u.lambda_f * int(row["violations"]))


def to_row(record: EpisodeRecord, u: UtilitySpec) -> dict:
    row = asdict(record)
    row["J"] = utility(record, u)
    return row


def summarize(records: Iterable[EpisodeRecord], u: UtilitySpec) -> dict:
    rows = list(records)
    n = len(rows)
    if n == 0:
        raise ValueError("没有记录可汇总")
    success = sum(r.success for r in rows) / n
    cost = sum(r.compute for r in rows) / n
    latency = sum(r.latency for r in rows) / n
    violations = sum(r.violations for r in rows) / n
    return {
        "n": n,
        "SR": success,
        "E_J": sum(utility(r, u) for r in rows) / n,
        "E_C": cost,
        "E_L": latency,
        "violation_rate": violations,
        "budget_utilization": sum(r.budget_utilization for r in rows) / n,
        "cost_per_success": (cost / success) if success > 0 else None,
        "partial": sum(r.partial for r in rows) / n,
        "steps": sum(r.steps for r in rows) / n,
    }


def by_seed(records: Iterable[EpisodeRecord], u: UtilitySpec) -> dict[int, dict]:
    grouped: dict[int, list[EpisodeRecord]] = {}
    for r in records:
        grouped.setdefault(r.seed, []).append(r)
    return {seed: summarize(rows, u) for seed, rows in grouped.items()}


def seed_means(records: Iterable[EpisodeRecord], u: UtilitySpec, field: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for seed, stats in by_seed(records, u).items():
        out[seed] = float(stats[field])  # type: ignore[arg-type]
    return out


def paired_diffs(a: Mapping[int, float], b: Mapping[int, float]) -> list[float]:
    """同一 seed 上的配对差；缺任何一个 seed 就跳过（并应在上层断言覆盖完整）。"""
    return [a[s] - b[s] for s in sorted(set(a) & set(b))]
