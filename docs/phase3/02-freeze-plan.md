# 阶段 3 / 02：冻结方案（H2，已冻结并执行）

> **状态：已于 2026-10-22 冻结并一次性运行 `test`。** 三项开放项由用户批准
> （主终点 = 序列平均 J、不重新调参、留出模式 `difficulty_shift`/40）。
> 运行结果：`results/phase3/20261022T150123Z/`，
> 报告：[`reports/phase3-confirmatory.md`](../../reports/phase3-confirmatory.md)。
> 以下内容保留为冻结当时的方案记录，不再修改（改动须新建实验）。

## 1. 假设与判定

**H2**（本阶段的可检验形式）：在同一个初始策略上，**根据反馈在线更新**的系统
（`adaptive_online`，E=1）在非平稳序列上的平均效用高于**不更新**的孪生系统
（`adaptive_frozen`，E=0）。

| 项 | 冻结值 |
|---|---|
| 主要终点 | `mean_J`（整条序列上每任务的平均 `J`） |
| 主要对照 | `online − frozen`（同一初始 θ，唯一差别是更新） |
| 方向 | `Δ > 0`（在线更高） |
| 主族 | 1 个检验（`online − frozen` × `mean_J`），Holm 退化为 `α=0.05` |
| 共同主要 | `recovery_time`（含删失率）——只报告，不参与主判定 |
| 判定 | 显著（bootstrap CI 排除 0 + 置换检验 p < 0.05）且点估计 `≥ δ_min=0.02` → 支持；90% CI ⊂ (−0.01, 0.01) 或 CI 上界 ≤ −0.02 → 未支持；其余 → 无定论；实现层问题 → 无效 |

**披露（必须保留）**：主要终点在 pilot 之后由「切换后损失」改为「序列平均 `J`」。
原因不是符号，而是该指标与臂自身水平相关（学得好的臂掉得更多），会把「学得更好」判成「更差」。
pilot 同时显示 `Δmean_J=+0.028`。此决定写在冻结记录里，读者可据此判断。

## 2. 样本量与运行量

`sd(Δmean_J)=0.0183`（5 种子）→ `n_显著性=7`、`n_TOST=21` → **`n_seeds=26`**。
每个种子一条 500 任务序列（`test`），切换每 40 个任务 → 12 个周期（11 次切换）。
运行量：5 臂 × 26 种子 × 500 任务 = 65,000 次任务运行，预计 1–3 分钟（单核）。

## 3. 臂与配置（不重新调参）

| 臂 | 配置 |
|---|---|
| `adaptive_online` | 阶段 2 主臂超参数（`lr=0.10, l2=0.0, max_depth=2, feature_mode=basic`）；val 训练 200 episode；**每个任务后更新** |
| `adaptive_frozen` | 同一 θ 的副本；**不更新** |
| `fix_pipeline` | 阶段 2 冻结配置（`[retrieve, plan, reason]`, depth 3） |
| `heuristic_cue` | `cue_threshold=0.25, add_verify_at_difficulty=5` |
| `budget_aware_greedy` | `risk_aversion=0.25, min_expected_gain=0.05` |

**不重新调参**的理由与代价见 `01-design.md` §7：保证两臂从同一初始策略出发；
代价是结论只针对该更新规则（`lr=0.10`），不代表「任何适应机制」的上限。

## 4. 数据与划分

| 项 | 值 |
|---|---|
| 开发（已使用） | `dev` 400 任务、`cue_permutation`/50、5 种子（pilot + 设计选择） |
| 确认（只跑一次） | `test` 500 任务、`difficulty_shift`(+1)/40、26 种子，`test` 在开发阶段从未使用 |
| 任务生成 | 与阶段 1 相同的 CRN：任务与成败抽样由配置哈希 + `(split, index)` 固定 |
| 违规处理 | 保留但不进主分析；某 `(arm, seed)` 违规率 > 5% → 该格无效 |

## 5. 判定规则（机械）

对 `Δ = mean_J(online) − mean_J(frozen)`：

1. 若任一臂出现无效格 → H2 判「无效」；
2. 否则 bootstrap 95% CI 下界 > 0 **且** 置换检验 p < 0.05 **且** 点估计 `Δ̂ ≥ 0.02` → **支持**；
3. 否则若 90% CI ⊂ (−0.01, 0.01)（等价）或 95% CI 上界 ≤ −0.02 → **未支持**；
4. 否则 → **无定论**。

共同主要（`recovery_time`）只在报告中并列：若在线组恢复显著更慢且删失率更高，
即使 `mean_J` 支持，也必须在结论句里写明这一冲突。

## 6. 报告必填字段

1. 主判定的点估计、CI、置换 p、δ_min 比较；
2. `recovery_time`、删失率、`post_switch_loss`、`post_switch_utility`、`forgetting`、
   `utility_per_compute`、`SR`、`E[C]`、违规率；
3. 各臂逐周期的 `pre/post` 水平曲线（说明适应发生在什么时间尺度）；
4. 训练/更新成本：更新不消耗执行预算的说明、墙钟开销；
5. 披露：主要终点在 pilot 后调整、确认性漂移模式为留出、不重新调参；
6. 失败与异常运行清单。

## 7. 批准后执行的清单

1. 把 `phase3.preregistration.frozen` 置 `true`、`status: frozen`，记录冻结时间与配置 sha256；
2. 运行 `scripts/phase3_run.py --split test`（只跑一次），归档 `results/phase3/<run_id>/`；
3. 写 `reports/phase3-confirmatory.md`（按 §6 字段）；
4. 无论结果如何都提交原始结果与报告。

## 8. 仍需人工确认的点

- 是否接受「主要终点在 pilot 后由损失改为平均 J」这一披露（`01-design.md` §4）；
- 是否接受「不重新调参」这一设计选择；
- 是否接受确认性漂移模式 `difficulty_shift`(+1)/40 作为留出模式。
