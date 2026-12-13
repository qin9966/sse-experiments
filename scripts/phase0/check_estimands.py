#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""已知答案检验：验证 SSE_THEORY §7 的对比量定义与回归编码约定一致。

背景：2^k 析因实验中，同样一组数据用 {0,1}、{-1,+1}、{-1/2,+1/2} 三种编码拟合，
回归系数会相差 1/2、1/4、1/8 等因子。这是这类文献最常见的报告错误来源。
SSE_THEORY §7.1 因此规定使用 **±1/2 效应编码**，使系数恰等于「均值差」单位的对比量。

本脚本用构造数据（八格均值已知）验证四件事：
  1. ±1/2 编码 + 饱和模型下，OLS 系数与 SSE_THEORY §7.2 的对比量公式逐项相等（误差 < 1e-9）；
  1b. 同样在饱和模型下，即使每格次数不平衡，系数仍等于对比量（平衡不是等式的前提）；
  2. {-1,+1} 编码下，系数 = 对比量 / 2^{|term|}（term 的长度）；
  3. 不平衡 + **缩减模型**（省略交互项）时，主效应会吸收交互项而偏离边际对比——
     这是「必须用全模型估计、并尽量平衡运行」的真正理由。

运行：C:\\Python313\\python.exe scripts/phase0/check_estimands.py
退出码：0 全部通过；1 有断言失败。
"""

from __future__ import annotations

import itertools
import sys

import numpy as np

TOL = 1e-9

# 八格均值：故意取不相等、有交互的值
MU = {
    (0, 0, 0): 0.40,
    (0, 0, 1): 0.42,
    (0, 1, 0): 0.50,
    (0, 1, 1): 0.47,
    (1, 0, 0): 0.44,
    (1, 0, 1): 0.49,
    (1, 1, 0): 0.58,
    (1, 1, 1): 0.70,
}

CELLS = list(itertools.product((0, 1), repeat=3))  # (S, Sch, E)


def mu(*cell: int) -> float:
    return MU[cell]


def contrasts() -> dict[str, float]:
    """SSE_THEORY §7.2 的对比量，全部以「均值差」为单位。"""
    out = {}
    out["delta_S"] = np.mean([mu(1, j, k) for j in (0, 1) for k in (0, 1)]) - np.mean(
        [mu(0, j, k) for j in (0, 1) for k in (0, 1)]
    )
    out["delta_Sch"] = np.mean([mu(i, 1, k) for i in (0, 1) for k in (0, 1)]) - np.mean(
        [mu(i, 0, k) for i in (0, 1) for k in (0, 1)]
    )
    out["delta_E"] = np.mean([mu(i, j, 1) for i in (0, 1) for j in (0, 1)]) - np.mean(
        [mu(i, j, 0) for i in (0, 1) for j in (0, 1)]
    )

    def did(a: str, b: str, k: int) -> float:
        """两个因素 a,b 在第三个因素固定为 k 时的差分中的差分。"""
        idx = {"S": 0, "Sch": 1, "E": 2}
        other = 3 - idx[a] - idx[b]

        def base(a_val: int, b_val: int) -> float:
            cell = [0, 0, 0]
            cell[idx[a]] = a_val
            cell[idx[b]] = b_val
            cell[other] = k
            return mu(*cell)

        return (base(1, 1) - base(1, 0)) - (base(0, 1) - base(0, 0))

    out["delta_S_Sch"] = 0.5 * (did("S", "Sch", 0) + did("S", "Sch", 1))
    out["delta_S_E"] = 0.5 * (did("S", "E", 0) + did("S", "E", 1))
    out["delta_Sch_E"] = 0.5 * (did("Sch", "E", 0) + did("Sch", "E", 1))
    out["delta_S_Sch_E"] = did("S", "Sch", 1) - did("S", "Sch", 0)
    return out


def design(encoding: str) -> tuple[np.ndarray, list[str]]:
    if encoding == "half":
        lo, hi = -0.5, 0.5
    elif encoding == "pm1":
        lo, hi = -1.0, 1.0
    else:
        raise ValueError(encoding)
    names = ["intercept", "S", "Sch", "E", "S:Sch", "S:E", "Sch:E", "S:Sch:E"]
    rows = []
    for cell in CELLS:
        s, sch, e = (hi if v == 1 else lo for v in cell)
        rows.append([1.0, s, sch, e, s * sch, s * e, sch * e, s * sch * e])
    return np.array(rows), names


def fit(y: np.ndarray, encoding: str, counts: list[int] | None = None) -> dict[str, float]:
    """按 (cell, 重复次数) 展开设计矩阵后做 OLS，返回系数。"""
    X_cells, names = design(encoding)
    counts = counts or [1] * len(CELLS)
    X = np.repeat(X_cells, counts, axis=0)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return dict(zip(names, beta))


def build_balanced(n_per_cell: int) -> np.ndarray:
    y = []
    for cell in CELLS:
        y.extend([MU[cell]] * n_per_cell)
    return np.array(y)


def main() -> int:
    failures: list[str] = []

    # ---- 检验 1：±1/2 编码下系数 == 对比量 ----
    n = 7  # 每格 7 次运行；平衡
    y = build_balanced(n)
    beta = fit(y, "half", [n] * len(CELLS))
    target = contrasts()
    mapping = {
        "S": "delta_S",
        "Sch": "delta_Sch",
        "E": "delta_E",
        "S:Sch": "delta_S_Sch",
        "S:E": "delta_S_E",
        "Sch:E": "delta_Sch_E",
        "S:Sch:E": "delta_S_Sch_E",
    }
    print("检验 1：±1/2 效应编码（每条 7 次重复，平衡设计）")
    print(f"  {'term':<10}{'OLS 系数':>12}{'对比量公式':>14}{'差':>12}")
    for term, key in mapping.items():
        diff = abs(beta[term] - target[key])
        print(f"  {term:<10}{beta[term]:>12.9f}{target[key]:>14.9f}{diff:>12.2e}")
        if diff > TOL:
            failures.append(f"±1/2 编码下 {term} 系数与对比量不一致: {diff:.2e}")
    if abs(beta["intercept"] - np.mean(list(MU.values()))) > TOL:
        failures.append("截距不等于八格均值的平均")

    # ---- 检验 1b：饱和模型下，不平衡不改变系数 ----
    counts_un = [3, 4, 5, 6, 7, 8, 9, 10]
    y_un = np.concatenate([[MU[c]] * k for c, k in zip(CELLS, counts_un)])
    beta_un = fit(y_un, "half", counts_un)
    print("\n检验 1b：±1/2 编码 + 饱和模型 + 不平衡次数（平衡不是等式的前提）")
    print(f"  {'term':<10}{'不平衡系数':>14}{'对比量':>12}{'差':>12}")
    for term, key in mapping.items():
        diff = abs(beta_un[term] - target[key])
        print(f"  {term:<10}{beta_un[term]:>14.9f}{target[key]:>12.9f}{diff:>12.2e}")
        if diff > TOL:
            failures.append(f"饱和模型下不平衡情形 {term} 系数仍应等于对比量，差 {diff:.2e}")

    # ---- 检验 2：{-1,+1} 编码下系数 = 对比量 / 2^{|term|} ----
    beta_pm = fit(y, "pm1", [n] * len(CELLS))
    print("\n检验 2：{-1,+1} 编码（预期系数 = 对比量 / 2^{|term|}）")
    print(f"  {'term':<10}{'系数/对比量':>14}{'预期 2^-|term|':>16}")
    for term, key in mapping.items():
        ratio = beta_pm[term] / target[key] if abs(target[key]) > 1e-12 else float("nan")
        scale = 2.0 ** (-term.count(":") - 1)
        print(f"  {term:<10}{ratio:>14.6f}{scale:>16.6f}")
        if abs(ratio - scale) > 1e-6:
            failures.append(f"{-1,+1} 编码下 {term} 的比例因子异常: {ratio:.6f} vs {scale}")

    # ---- 检验 3：不平衡设计 + 缩减模型 → 主效应估计被交互效应污染 ----
    # 事实：在**饱和**模型中（含全部交互项），OLS 拟合值等于各格样本均值，
    # 因此对比量是格均值的线性组合，与每格重复数无关——不平衡不引入偏差。
    # 但报告时常只拟合「主效应模型」，此时若设计不平衡（各格次数不同），
    # 主效应系数会吸收交互项，偏离无偏的等权边际对比。平衡的正交设计则不受影响。
    print("\n检验 3：不平衡 + 缩减模型 → 主效应被交互污染（平衡设计不受影响）")
    rng = np.random.default_rng(0)
    noise_sd = 0.02
    counts_un = [3, 4, 5, 6, 7, 8, 9, 10]
    counts_bal = [6] * len(CELLS)

    def sample(counts: list[int]) -> tuple[np.ndarray, list[np.ndarray]]:
        ys, groups = [], []
        for cell, k in zip(CELLS, counts):
            values = MU[cell] + rng.normal(0.0, noise_sd, size=k)
            ys.append(values)
            groups.append(values)
        return np.concatenate(ys), groups

    def marginal_sch_contrast(groups: list[np.ndarray]) -> float:
        means = np.array([g.mean() for g in groups])
        # CELLS 顺序为 (S,Sch,E) 的乘积序：Sch=1 在索引 2,3,6,7
        return means[[2, 3, 6, 7]].mean() - means[[0, 1, 4, 5]].mean()

    def reduced_model_sch(counts: list[int]) -> tuple[float, float]:
        y_s, groups = sample(counts)
        # 只含主效应的缩减模型
        s = np.array([0.5 if c[0] else -0.5 for c in CELLS])
        sch = np.array([0.5 if c[1] else -0.5 for c in CELLS])
        e = np.array([0.5 if c[2] else -0.5 for c in CELLS])
        X = np.repeat(np.column_stack([np.ones(8), s, sch, e]), counts, axis=0)
        beta, *_ = np.linalg.lstsq(X, y_s, rcond=None)
        return beta[2], marginal_sch_contrast(groups)

    beta_bal, contrast_bal = reduced_model_sch(counts_bal)
    beta_un, contrast_un = reduced_model_sch(counts_un)
    bal_gap = abs(beta_bal - contrast_bal)
    un_gap = abs(beta_un - contrast_un)
    print(f"  平衡 + 缩减模型：系数 {beta_bal:.6f} vs 边际对比 {contrast_bal:.6f}，差 {bal_gap:.2e}（预期 < 1e-6）")
    print(f"  不平衡 + 缩减模型：系数 {beta_un:.6f} vs 边际对比 {contrast_un:.6f}，差 {un_gap:.2e}（预期 > 1e-3）")
    if bal_gap > 1e-6:
        failures.append(f"平衡设计下缩减模型的主效应应等于边际对比，差 {bal_gap:.2e}")
    if un_gap <= 1e-3:
        failures.append(f"不平衡设计下缩减模型的主效应应偏离边际对比，差仅 {un_gap:.2e}（检验 3 未生效）")

    print()
    if failures:
        for f in failures:
            print(f"[FAIL] {f}")
        return 1
    print("全部通过：SSE_THEORY §7 的编码约定与对比量定义一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
