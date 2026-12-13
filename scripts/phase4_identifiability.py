#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 4 重设计的统计可识别性检查：8 单元格 × 7 效应的设计矩阵是否满秩。"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    cells = list(itertools.product((0, 1), repeat=3))   # (S, C, E)
    rows = []
    for s, c, e in cells:
        x = [(s - 0.5) * 2, (c - 0.5) * 2, (e - 0.5) * 2]  # ±1/2 编码后 ×2 → ±1
        x = [v / 2 for v in x]
        rows.append([1.0, x[0], x[1], x[2], x[0]*x[1], x[0]*x[2], x[1]*x[2], x[0]*x[1]*x[2]])
    matrix = np.array(rows)
    rank = int(np.linalg.matrix_rank(matrix))
    out = {"cells": [f"{s}{c}{e}" for s, c, e in cells],
           "rank": rank, "n_effects": matrix.shape[1], "full_rank": rank == matrix.shape[1],
           "note": "满秩 ⇒ 7 个效应与截距都可从 8 个单元格估计"}
    path = ROOT / "docs" / "phase4" / "identifiability.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["full_rank"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
