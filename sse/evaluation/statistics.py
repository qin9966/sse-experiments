"""统计工具：不依赖 scipy（docs/phase0/04-metrics-statistics.md §4）。

阶段 1 只用到两件事：配对 bootstrap 区间（头寸与臂间差）与 Holm 校正。
两者都只依赖 numpy / 标准库。
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

Z = NormalDist()

# χ² 临界值（df, alpha=0.01）；阶段 1 的验收第 8 条用它做「非平稳确实非平稳」的检查
CHI2_CRIT_001 = {1: 6.635, 2: 9.210, 3: 11.345, 4: 13.277, 5: 15.086, 6: 16.812}


def mean_ci(values: list[float], alpha: float = 0.05, n_boot: int = 10000, seed: int = 0) -> dict:
    """均值 + 百分位 bootstrap 区间。"""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("空样本")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def paired_bootstrap(
    diffs: list[float],
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 0,
    one_sided: bool = False,
) -> dict:
    """配对差的 bootstrap 区间（对「种子」重抽样，符合 docs/phase0/04 §2.2）。"""
    arr = np.asarray(diffs, dtype=float)
    if arr.size == 0:
        raise ValueError("空样本")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    if one_sided:
        lo = float(np.quantile(means, alpha))
        return {"mean": float(arr.mean()), "lo": lo, "hi": math.inf, "n": int(arr.size)}
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def normal_ci(values: list[float], alpha: float = 0.05) -> dict:
    arr = np.asarray(values, dtype=float)
    se = arr.std(ddof=1) / math.sqrt(arr.size) if arr.size > 1 else float("nan")
    z = Z.inv_cdf(1 - alpha / 2)
    return {"mean": float(arr.mean()), "lo": float(arr.mean() - z * se),
            "hi": float(arr.mean() + z * se), "n": int(arr.size)}


def holm(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm 逐步校正；返回「校正后仍显著」的布尔列表（与输入同序）。"""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    for rank, i in enumerate(order):
        threshold = alpha / (m - rank)
        if p_values[i] <= threshold:
            reject[i] = True
        else:
            break
    return reject


def chi2_stat_2x2(table: list[list[int]]) -> tuple[float, int]:
    """2×2 列联表的 Pearson χ²（含 Yates 连续性校正），返回 (统计量, df=1)。"""
    (a, b), (c, d) = table
    n = a + b + c + d
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        return 0.0, 1
    num = n * (abs(a * d - b * c) - n / 2) ** 2
    return num / denom, 1


def chi2_homogeneity(counts_a: np.ndarray, counts_b: np.ndarray) -> tuple[float, int]:
    """两组在 k 个类别上的同质性检验（Pearson χ²，df=k−1）。

    用于「非平稳确实非平稳」的验收：比较两个漂移相位下「线索 argmax 偏移量」的分布。
    小样本期望频数 < 5 的格子会让近似偏松，调用方应保证每组样本量足够（阶段 1 用 100+）。
    """
    a = np.asarray(counts_a, dtype=float)
    b = np.asarray(counts_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("两组计数长度必须相同")
    total = a + b
    expected = np.outer(total, [a.sum() / total.sum(), b.sum() / total.sum()])
    mask = expected > 0
    stat = float(np.sum(((np.stack([a, b], axis=1)[mask] - expected[mask]) ** 2) / expected[mask]))
    return stat, max(1, a.size - 1)


def chi2_exceeds(stat: float, df: int, alpha: float = 0.01) -> bool:
    crit = CHI2_CRIT_001.get(df)
    if crit is None:
        raise ValueError(f"没有 df={df} 的临界值表项；请补充 sse/evaluation/statistics.CHI2_CRIT_001")
    return stat > crit
