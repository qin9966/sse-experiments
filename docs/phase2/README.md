# 阶段 2 的冻结前准备（待人工审核）

> 状态：**准备完成，等待批准冻结**。`pre_registration.frozen` 仍为 `false`，
> `test` 划分未使用。

| 文档 | 内容 |
|---|---|
| [`01-consistency-audit.md`](01-consistency-audit.md) | H1 定义、主要终点、调参规则、效用函数、统计方法在文档/配置/代码三处的一致性审计 |
| [`02-fairness-audit.md`](02-fairness-audit.md) | 信息、能力、执行资源、调参预算、**训练成本**的对齐；训练成本从 25× 改为等量的过程与证据 |
| [`03-freeze-plan.md`](03-freeze-plan.md) | 冻结方案：臂与配置、`n_seeds=30` 的推导、判定规则、报告字段，以及**三个待人工决定的开放项** |

配套的可执行产物：

- `scripts/phase2_audit.py` → `results/phase2-audit/audit.json`（审计，`ok: true`）
- `scripts/phase2_pilot.py` → `results/phase2-pilot/pilot.json`（val 调参 + dev 配对估计 + 样本量）
- `sse/experiments/tuning.py`（24 格调参协议，记录全部尝试）

## 一句话结论

H1 的主对照（自适应 vs 固定管线，`E[J]`）在 pilot 上是 `+0.0725 [+0.0592, +0.0861]`，
已超过预注册的 `δ_min(J)=0.05`；限定对照（vs 资源感知基线）是 `+0.0318 [+0.0185, +0.0454]`——
**点估计低于 `δ_min`，但显著为正**。因此冻结前必须由人决定：限定对照用「优越性」还是
「同一 `δ_min`」判据（`03-freeze-plan.md` §6 决策 1）。这两个选项会分别导致「支持」与「无定论」。

**这些数字仍不是 H1 的结论**：它们来自 `dev`，而 `test` 尚未使用。
