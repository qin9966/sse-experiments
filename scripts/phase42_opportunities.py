#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""路线 B 前置统计：dev 上「验证机会」的稀疏程度。

验证机会的定义（路线 B）：当前子任务的 kind == verify（此时调用 verify 才可能成功）。
本脚本只读任务生成器，不运行策略、不碰 test 划分。
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sse.config import NonstationaritySpec, load_env_config, with_nonstationarity  # noqa: E402
from sse.environment.task_generator import TaskGenerator  # noqa: E402

BLOCK = 40


def main() -> int:
    base = load_env_config()
    cfg = with_nonstationarity(base, NonstationaritySpec("periodic_switch", BLOCK, "difficulty_shift", 1))
    gen = TaskGenerator(cfg)
    tasks = gen.sample_many("dev")

    total_sub = 0
    verify_sub = 0
    tasks_with_verify = 0
    by_difficulty = defaultdict(lambda: {"tasks": 0, "verify_subtasks": 0})
    positions: Counter[int] = Counter()
    chain_len_by_verify = Counter()

    for t in tasks:
        d = t.difficulty
        by_difficulty[d]["tasks"] += 1
        kinds = [s.kind for s in t.chain]
        total_sub += len(kinds)
        n_ver = kinds.count("verify")
        if n_ver:
            tasks_with_verify += 1
            chain_len_by_verify[len(kinds)] += 1
            by_difficulty[d]["verify_subtasks"] += n_ver
            verify_sub += n_ver
            for i, k in enumerate(kinds):
                if k == "verify":
                    positions[i] += 1

    coverage = tasks_with_verify / len(tasks)
    out = {
        "split": "dev",
        "n_tasks": len(tasks),
        "n_subtasks": total_sub,
        "verify_subtasks": verify_sub,
        "tasks_with_verify": tasks_with_verify,
        "task_coverage": round(coverage, 4),
        "share_of_subtasks": round(verify_sub / total_sub, 4),
        "by_difficulty": {str(k): v for k, v in sorted(by_difficulty.items())},
        "verify_position_in_chain": dict(sorted(positions.items())),
        "chain_len_when_verify": dict(sorted(chain_len_by_verify.items())),
        "note": "verify 只在当前子任务 kind==verify 时才可能成功；这些数字是路线 B 的可用事件上限。",
    }
    path = ROOT / "results" / "phase42-pilot" / "opportunities.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
