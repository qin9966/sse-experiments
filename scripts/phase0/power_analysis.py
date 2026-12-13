#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 0 样本量计算（纯标准库，不依赖 scipy）。

依据：docs/phase0/02 §4、docs/phase0/04 §2.5 与 §5。

两条公式，必须取较大者：

    n_显著性 = ceil( (z_{1-α/2} + z_{1-β})² · s_d² / δ_min² )     # 检出 δ_min 的效应
    n_TOST   = ceil( (z_{1-α}   + z_{1-β})² · s_d² / δ_eq²  )     # 零效应时判「等价」
    n_seeds  = ceil( 1.2 · max(n_显著性, n_TOST) )

只算第一条会得到一个**结构上无法给出「未支持」判定**的样本量——这是阶段 0 审阅
（2026-10）发现的问题，已在 02 §4 与 04 §2.5 修正。本脚本只做算术，不产生任何结论；
`s_d` 必须来自真实 pilot 数据。

运行：
    C:\\Python313\\python.exe scripts/phase0/power_analysis.py
    C:\\Python313\\python.exe scripts/phase0/power_analysis.py --sd 0.03 --delta 0.02 --delta-eq 0.01
"""

from __future__ import annotations

import argparse
import math
from statistics import NormalDist

Z = NormalDist()

SD_GRID = (0.01, 0.02, 0.03, 0.05)
DELTA_MIN = 0.02
DELTA_EQ = 0.01
ALPHA = 0.05
POWER = 0.80
MARGIN = 0.20


def n_test(sd: float, delta: float, alpha: float = ALPHA, power: float = POWER) -> int:
    """检出 |Δ| ≥ delta 所需的配对样本量（双侧显著性检验）。"""
    z = Z.inv_cdf(1 - alpha / 2) + Z.inv_cdf(power)
    return math.ceil((z ** 2) * (sd ** 2) / (delta ** 2))


def n_tost(sd: float, delta_eq: float, alpha: float = ALPHA, power: float = POWER) -> int:
    """TOST 等价检验所需样本量（两个单侧 α 检验）。"""
    z = Z.inv_cdf(1 - alpha) + Z.inv_cdf(power)
    return math.ceil((z ** 2) * (sd ** 2) / (delta_eq ** 2))


def with_margin(n: int, margin: float = MARGIN) -> int:
    return math.ceil(n * (1 + margin))


def n_seeds_rule(sd: float, delta_min: float = DELTA_MIN, delta_eq: float = DELTA_EQ,
                 alpha: float = ALPHA, power: float = POWER) -> int:
    """02 §4 的规则：max(显著性, TOST) × 1.2，向上取整。"""
    return with_margin(max(n_test(sd, delta_min, alpha, power),
                           n_tost(sd, delta_eq, alpha, power)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="配对设计样本量（种子数），阶段 0 规则")
    ap.add_argument("--sd", type=float, default=None, help="种子层配对差 SD 估计（来自 pilot）")
    ap.add_argument("--delta", type=float, default=DELTA_MIN, help="最小有意义效应 δ_min")
    ap.add_argument("--delta-eq", type=float, default=DELTA_EQ, help="等价边际 δ_eq")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--power", type=float, default=POWER)
    args = ap.parse_args(argv)

    if args.sd is not None:
        n_sig = n_test(args.sd, args.delta, args.alpha, args.power)
        n_eq = n_tost(args.sd, args.delta_eq, args.alpha, args.power)
        n = n_seeds_rule(args.sd, args.delta, args.delta_eq, args.alpha, args.power)
        print(f"sd={args.sd}  δ_min={args.delta}  δ_eq={args.delta_eq}  "
              f"alpha={args.alpha}  power={args.power}")
        print(f"  n_显著性 = {n_sig}")
        print(f"  n_TOST   = {n_eq}")
        print(f"  n_seeds  = ceil(1.2 × max) = {n}   ← 02 §4 的规则")
        if n_eq > n_sig:
            print("  说明：TOST（等价判定）驱动样本量；只按显著性取样将无法判「未支持」。")
        return 0

    print(f"阶段 0 样本量规则（δ_min={args.delta}, δ_eq={args.delta_eq}, "
          f"alpha={args.alpha}, power={args.power}）")
    header = (f"  {'s_d':>6} | {'n_显著性':>9} | {'n_TOST':>7} | {'n_seeds(+20%)':>13}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for sd in SD_GRID:
        n_sig = n_test(sd, args.delta, args.alpha, args.power)
        n_eq = n_tost(sd, args.delta_eq, args.alpha, args.power)
        n = n_seeds_rule(sd, args.delta, args.delta_eq, args.alpha, args.power)
        print(f"  {sd:>6.3f} | {n_sig:>9d} | {n_eq:>7d} | {n:>13d}")

    print("\n当前 configs/experiments.yaml 的占位值 n_seeds = 68 "
          f"（对应 s_d ≈ 0.03；pilot 后必须重算）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
