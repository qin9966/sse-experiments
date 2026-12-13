# 阶段 3 的设计与冻结方案（H2：非平稳环境下的适应收益）

> 状态：**设计 + pilot 完成，等待批准冻结**。`test` 未使用；
> 确认性漂移模式（`difficulty_shift`/40）在开发阶段从未出现。

| 文档 | 内容 |
|---|---|
| [`01-design.md`](01-design.md) | 要检验什么、冻结孪生对照、留出漂移模式、指标定义（含「为什么主终点不是切换后损失」）、pilot 结果、样本量、不重新调参的理由与限制 |
| [`02-freeze-plan.md`](02-freeze-plan.md) | 冻结方案：臂与配置、`n_seeds=26` 的推导、判定规则、报告字段、仍待人工确认的三点 |

配套产物：

- `scripts/phase3_pilot.py` → `results/phase3-pilot/pilot.json`（dev，cue 漂移，5 种子）
- `scripts/phase3_run.py` → 确认性运行器（`test` 只跑一次；未冻结时拒绝运行）
- `scripts/phase3_run.py --split dev` 的干跑：`results/phase3-devcheck/`
- `tests/test_phase3_nonstationary.py`（8 项：孪生一致性、更新只发生在在线组、序列指标、留出模式、预注册结构）

## pilot 的一句话结论

在 dev 的 `cue_permutation` 漂移下，在线组相对冻结组的序列平均 `J` 是
**+0.028 [+0.013, +0.043]**——方向符合 H2；但同时所有自适应臂都**差于固定管线**
（固定管线不看线索，对这类漂移天然免疫）。因此阶段 3 只能检验
「更新 vs 不更新」，不能主张「非平稳下自适应调度优于固定调度」。
