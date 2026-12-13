# 阶段 3b：漂移类型 × 在线更新（直接检验交互）

> 状态：**设计 + pilot 完成，等待批准冻结**。确认性划分 `test3` 尚未使用。
> 动机：阶段 3 的零结果与 dev 的正结果来自不同阶段/数据划分，不能据此断言「漂移类型决定适应收益」；
> 本阶段把「漂移类型 × 是否更新」做成同一实验内的配对因子设计（《阶段 3 报告》反馈意见 §三.4/§五）。

| 文档 | 内容 |
|---|---|
| [`01-design.md`](01-design.md) | 3×2 配对设计、三种漂移、`test3` 留出、指标与判定、pilot 结果、n_seeds=102 的推导 |
| [`02-freeze-plan.md`](02-freeze-plan.md) | 冻结方案、运行量与报告字段、待确认项 |

配套产物：

- `scripts/phase3b_pilot.py` → `results/phase3b-pilot/pilot.json`（新配置版本 dev，5 种子）
- `scripts/phase3b_run.py` → 确认性运行器（`test3` 只跑一次；未冻结时拒绝运行）
- `scripts/phase3b_run.py --split dev` 干跑：`results/phase3b-devcheck/`
- `tests/test_phase3b_drift_boundary.py`（6 项：配对性、难度漂移、预算漂移、新划分、预注册结构）
- 新能力：`budget_shift` 漂移（环境预算 ×0.6），由 `Task.budget_scale` 实现，不改系统执行预算

## pilot 的一句话

三种漂移下在线更新都是正的（+0.013 / +0.025 / +0.037），但**交互**只有
`cue − budget = −0.024 [−0.046, −0.002]`、`cue − difficulty = −0.012 [−0.041, +0.017]`，
且宽——因此 `n_seeds=102` 是为了让交互的区间足够窄，而不是「保证显著」。

**一个必须写进报告的事实**：3b 的 `difficulty` 条件与阶段 3 的确认性条件漂移参数相同，
但任务集不同；pilot 上 `online − frozen` 是 +0.025，而阶段 3 的 test 上是 −0.0045。
这提示阶段 3 的零结果可能是任务集特异的，不能当作「难度平移型漂移」的稳定属性。
