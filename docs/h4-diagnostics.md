# H4 机制诊断：80% 的失败卡在哪，以及一个必须修掉的观测泄漏

> 数据：`results/h4-diagnostics/dev.json`（dev 含 analysis 的任务 122 个 × 5 种子）、
> `results/h4-pilot/pilot-kindmatch.json`（泄漏实验）。不消耗 test10。

## 1. 失败分解（B 臂：含 analysis、自适应）

| 分类 | 次数 | 占比 | 平均 analysis 调用 | 调用时 kind 匹配 | 平均计算 |
|---|---|---|---|---|---|
| success | 104 | 17.0% | 0.21 | 0.18 | 1.33 |
| **never_invoked** | **281** | **46.1%** | 0 | 0 | 4.15 |
| **invoked_failed** | **171** | **28.0%** | 0.38 | **0.09** | 3.19 |
| invoked_success_task_failed | 54 | 8.9% | 0.15 | 0.10 | 0.96 |

（n=610 次任务运行。）

读数：

1. **预算不是瓶颈**：各分类平均计算 0.96–4.15，远低于预算 12；
2. **主因是「不知道什么时候该调用」**：
   - 46% 的任务根本没调用 analysis（策略没有意识到需要它）；
   - 28% 调用了但几乎都在**错误的 kind 上**（匹配率 0.09 / 调用 0.38 ≈ 24%），
     因此按环境规则必然失败；
3. **真正「调用了且成功、但后续失败」的只有 9%**。

结论：H4 的 20% 利用率，瓶颈在**调度的 timing/kind 识别**，不在能力强度或预算。

## 2. 泄漏实验：`current_kind` 不能直接给策略

为了验证「如果策略知道当前 kind 会怎样」，临时给自适应策略加了一个 `kind_match`
特征（`1.0 if obs.current_kind == cap.kind else 0.0`），在 dev 上重跑 B 臂：

| 指标 | 无该特征（test10） | 有该特征（dev pilot） |
|---|---|---|
| SR_stratum | 0.199 | **0.826** |
| 总体 SR | 0.310 | **0.890** |
| d* | 2 | **5** |

这说明：**`current_kind` 本身就是答案**。把它暴露给策略，任务就退化成
「照着 kind 选能力」，环境不再是需要靠 cue 推断的调度问题。

该特征**已回退**，未进入任何确认性运行（test10 运行时策略还没有该特征，结论不受影响）。

## 3. 必须做的修复

- `Observation` 不应暴露 `current_kind`；只暴露**合法性标志**：
  `verify_available: bool`（当前子任务 kind == "verify"）。
  这既满足路线 B「只在合法机会上验证」的需求，又不泄漏「该用哪个能力」；
- 受影响的代码：`sse/environment/task.py`、`task_env.py`、审计字段、
  `scripts/phase42_run.py`（路线 B）、`scripts/h4_diagnostics.py`（matched 指标需改为不可得）；
- 修复后重跑 H4 的 dev pilot，确认利用率仍在 ~0.2 附近（即 test10 的结论保持成立）。

## 4. 对 H4 结论的影响

- **test10 的结论不变**：它测的是「能力可用、但策略只能靠 cue 推断」条件下的利用率（19.9%）；
- 但必须补一句限制：**若把当前 kind 直接告诉策略，利用率会升到 ~83%**，
  也就是说 20% 的瓶颈是信息/推断，而不是能力本身；
- 这正是 SSE 里「调度依赖可观测信息」的具体体现，也是 H2（调度 × 信息条件）的入口。

## 5. 下一步

1. 把 `current_kind` 换成 `verify_available`（接口修复 + 测试）；
2. 重跑 H4 dev pilot，确认 ~0.2 的利用率；
3. 之后若要提高利用率，正确的方向是**改善调度的推断**（cue 可靠性、历史反馈），
   而不是把答案直接放进观测。


## 6. 修复结果（已完成）

- Observation.current_kind 已替换为 erify_available: bool（当前子任务是否为 verify）；
- 受影响代码全部更新：	ask.py、	ask_env.py、phase2_audit.py 字段表、
  phase42_run.py（路线 B 的机会判定）、h4_diagnostics.py（matched 指标废弃）、
  单元测试；**82 项测试全过**；
- 文档 docs/phase0/01 的观测字段表同步更新；
- 修复后重跑 H4 dev pilot：SR_stratum = 0.1705（修复前 pilot 0.157、test10 0.199），
  即**策略本来就读不到 current_kind，修复不改变结论**，只是把接口收紧、防止未来误用；
- 该 pilot 也复现了「A 臂 0%、C 臂（结构有 analysis 但固定管线）0%」的结构性下界。
