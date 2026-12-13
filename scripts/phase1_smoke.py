#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 1 冒烟：跑 docs/phase0/01-environment-interface.md §6 的十条验收。

用法（需要 numpy 与 PyYAML，见 docs/environment.md）：

    $env:PYTHONIOENCODING='utf-8'
    C:\\Python313\\python.exe scripts/phase1_smoke.py
    C:\\Python313\\python.exe scripts/phase1_smoke.py --full     # 任务数更多、吞吐更慢
    C:\\Python313\\python.exe scripts/phase1_smoke.py --evaluate # 额外打印各臂在 dev 上的汇总

退出码：0 表示前九条（硬性验收）全部通过；第 10 条（头寸）作为准入门槛单独打印，
不决定退出码——它不通过时应调环境参数，而不是删检查。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.config import load_env_config  # noqa: E402
from sse.evaluation.reporting import new_run_dir, write_config_snapshot, write_summary  # noqa: E402
from sse.experiments.smoke import evaluate_arms, run_all  # noqa: E402
from sse.structure.capability_space import Structure  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 1 冒烟与验收")
    ap.add_argument("--full", action="store_true", help="更大的任务数（吞吐检查更慢）")
    ap.add_argument("--evaluate", action="store_true", help="额外跑各臂在 dev 上的汇总")
    ap.add_argument("--archive", action="store_true",
                    help="把本次结果写入 results/phase1/（默认不写，避免例行检查堆积目录）")
    ap.add_argument("--config", default=None, help="环境配置路径（默认 configs/environment.yaml）")
    args = ap.parse_args(argv)

    report = run_all(args.config, quick=not args.full)
    checks = report["checks"]

    hard = [k for k in checks if not k.startswith("10_")]
    failed = [k for k in hard if not checks[k].get("ok", False)]

    print(f"配置哈希: {report['config_hash']}")
    print(f"{'检查':<26}{'结果':<8}备注")
    for name, result in checks.items():
        ok = result.get("ok")
        note = ""
        if name.startswith("9_"):
            note = f"{result['seconds']:.2f}s / {result['n_runs']} 次运行"
        elif name.startswith("10_"):
            note = (f"π* SR={result['oracle_SR']:.3f}, 最佳简单策略 SR={result['best_simple_SR']:.3f}, "
                    f"H_SR={result['H_SR']:+.3f} [{result['lo']:+.3f}, {result['hi']:+.3f}]")
        elif name.startswith("8_"):
            note = f"χ²={result['chi2']:.2f}, 对齐率={result['aligned_rate']}"
        elif name.startswith("3_"):
            note = f"n={result['n_tasks']}"
        print(f"{name:<26}{('PASS' if ok else 'FAIL'):<8}{note}")

    if args.evaluate:
        cfg = load_env_config(args.config) if args.config else load_env_config()
        structure = Structure.from_config(cfg)
        summary = evaluate_arms(cfg, structure)
        print("\n各臂在 dev（200 任务 × 3 种子）上的汇总：")
        for arm, stats in summary.items():
            print(f"  {arm:<22} SR={stats['SR']:.3f}  J={stats['E_J']:+.4f}  "
                  f"C={stats['E_C']:.2f}  违规率={stats['violation_rate']:.2f}")

    if args.archive:
        run_dir = new_run_dir(ROOT / "results", "phase1")
        cfg = load_env_config(args.config) if args.config else load_env_config()
        write_config_snapshot(cfg, run_dir, extra={"smoke": {"full": args.full}})
        write_summary(report, run_dir)
        print(f"\n结果已归档: {run_dir.relative_to(ROOT)}")
    else:
        print("\n（未归档；需要写入 results/phase1/ 时加 --archive）")

    if failed:
        print(f"\n硬性验收未通过: {failed}")
        return 1
    gate = checks["10_headroom"]["lo"] > 0
    print("\n十条验收中前九条通过。" + (
        "第 10 条（头寸下界 > 0）通过，可进入阶段 2。"
        if gate else
        "第 10 条未通过：按 SSE_THEORY §8，不得进入阶段 2；应调整环境参数后重跑（并记录）。"
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
