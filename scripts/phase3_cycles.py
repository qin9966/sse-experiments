#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 3 的补充分析：逐周期效用曲线（只读已归档 runs，不重新运行 test）。

用途：报告「适应发生在什么时间尺度」——每臂在每个切换周期的平均 J，
以及每个周期内的 pre/post 水平。回答 feedback §五「恢复与持续性」的问题。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="逐周期效用曲线")
    ap.add_argument("--run", required=True)
    ap.add_argument("--switch-every", type=int, default=40)
    ap.add_argument("--ref", type=int, default=20)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    rows: dict[str, dict[int, list[float]]] = {}
    with (run_dir / "runs.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            arm = row["arm"]
            task = int(row["task_id"])
            rows.setdefault(arm, {}).setdefault(task, []).append(float(row["J"]))

    out: dict = {"run_dir": str(run_dir), "switch_every": args.switch_every, "arms": {}}
    for arm, by_task in rows.items():
        tasks = sorted(by_task)
        series = np.array([np.mean(by_task[t]) for t in tasks])
        cycles = []
        for start in range(0, len(series), args.switch_every):
            end = min(start + args.switch_every, len(series))
            block = series[start:end]
            cycles.append({"cycle": start // args.switch_every,
                           "mean_J": float(block.mean()),
                           "first_window": float(block[:args.ref].mean()),
                           "last_window": float(block[-args.ref:].mean())})
        out["arms"][arm] = {"cycle_mean_J": cycles,
                            "overall_mean_J": float(series.mean())}

    path = run_dir / "cycle_profile.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm, data in out["arms"].items():
        vals = " ".join(f"{c['mean_J']:+.3f}" for c in data["cycle_mean_J"])
        print(f"{arm:<22} {vals}")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
