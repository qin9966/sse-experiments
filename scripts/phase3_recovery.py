#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 的补充分析：恢复时间的删失处理（只读已归档 runs，不重新运行 test）。

反馈 §三.3 指出：恢复时间有约 1/4 右删失，不能只报均值。本脚本按预注册的恢复定义
逐次切换重算，并报告：

- 每个臂在固定窗口内恢复的概率：`P(回收 ≤ h)`，h ∈ {10, 20, 30, 40}；
- Kaplan–Meier 中位恢复时间（把到达周期末仍未恢复视为删失）；
- 删失率与未恢复率。

    C:\\Python313\\python.exe scripts/phase3_recovery.py --run results/phase3/20261022T150123Z
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_series(run_dir: Path) -> dict[str, np.ndarray]:
    per_arm: dict[str, dict[int, list[float]]] = {}
    with (run_dir / "runs.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            per_arm.setdefault(row["arm"], {}).setdefault(int(row["task_id"]), []).append(float(row["J"]))
    return {arm: np.array([np.mean(by_task[t]) for t in sorted(by_task)])
            for arm, by_task in per_arm.items()}


def recovery_events(series: np.ndarray, switch_every: int, ref: int, eps: float,
                    recovery_window: int, step: int) -> list[tuple[int, bool]]:
    """返回 [(time, observed)]；observed=False 表示在周期末仍未恢复（删失）。"""
    events: list[tuple[int, bool]] = []
    for start in range(switch_every, len(series), switch_every):
        pre_slice = series[max(0, start - ref):start]
        if pre_slice.size == 0:
            continue
        pre = float(pre_slice.mean())
        end = min(start + switch_every, len(series))
        found = None
        d = recovery_window
        while d <= (end - start):
            recent = series[start + d - recovery_window:start + d]
            if recent.mean() >= pre - eps:
                found = d
                break
            d += step
        if found is None:
            events.append((end - start, False))
        else:
            events.append((found, True))
    return events


def km_median(events: list[tuple[int, bool]]) -> float | None:
    """Kaplan–Meier 中位生存时间（这里「生存」= 尚未恢复）。"""
    if not events:
        return None
    times = sorted({t for t, _ in events})
    survival = 1.0
    for t in times:
        at_risk = sum(1 for time, _ in events if time >= t)
        deaths = sum(1 for time, observed in events if time == t and observed)
        if at_risk > 0:
            survival *= 1.0 - deaths / at_risk
        if survival <= 0.5:
            return float(t)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="恢复时间的删失分析")
    ap.add_argument("--run", required=True)
    ap.add_argument("--switch-every", type=int, default=40)
    ap.add_argument("--ref", type=int, default=20)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--recovery-window", type=int, default=10)
    ap.add_argument("--step", type=int, default=5)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    series = load_series(run_dir)
    horizons = [10, 20, 30, 40]
    out = {"run_dir": str(run_dir), "definition": {"ref": args.ref, "eps": args.eps,
                                                   "recovery_window": args.recovery_window,
                                                   "step": args.step},
           "arms": {}}
    for arm, arr in series.items():
        events = recovery_events(arr, args.switch_every, args.ref, args.eps,
                                 args.recovery_window, args.step)
        observed = [t for t, o in events if o]
        censored = [t for t, o in events if not o]
        out["arms"][arm] = {
            "n_switches": len(events),
            "censored": len(censored),
            "censoring_rate": len(censored) / len(events) if events else float("nan"),
            "mean_observed": float(np.mean(observed)) if observed else float("nan"),
            "median_observed": float(np.median(observed)) if observed else float("nan"),
            "km_median": km_median(events),
            "recovery_probability_by_horizon": {
                str(h): float(np.mean([t <= h for t, _ in events])) for h in horizons
            },
        }

    path = run_dir / "recovery_analysis.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm, data in out["arms"].items():
        probs = data["recovery_probability_by_horizon"]
        print(f"{arm:<22} cens={data['censoring_rate']:.2f} KM_median={data['km_median']} "
              f"P(≤10)={probs['10']:.2f} P(≤20)={probs['20']:.2f} "
              f"P(≤30)={probs['30']:.2f} P(≤40)={probs['40']:.2f}")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
