# 阶段 3b / 02：冻结方案（漂移类型 × 在线更新，已冻结并执行）

> **状态：已于 2026-10-22 冻结并一次性运行 `test3`。** 用户批准：3×2 配对设计、`n_seeds=102`、
> 全新划分 `test3`。运行结果：`results/phase3b/20261024T034049Z/`，
> 报告：[`reports/phase3b-confirmatory.md`](../../reports/phase3b-confirmatory.md)。
> 以下内容保留为冻结当时的方案记录，不再修改（改动须新建实验）。
> 数值来源：`scripts/phase3b_pilot.py` → `results/phase3b-pilot/pilot.json`。

## 1. 假设与主要终点

**H2b**：`online − frozen` 的收益依赖漂移类型；具体地，
`cue_mapping` 下的收益大于 `difficulty` 与 `budget`（交互为负）。

| 项 | 冻结值 |
|---|---|
| 主要终点 | `mean_J` |
| 主族 | `interaction_cue_vs_difficulty`、`interaction_cue_vs_budget`（Holm 2） |
| 方向 | 负值 = cue 下在线收益更大 |
| `δ_min` / `δ_eq` | 0.02 / 0.01 |
| 判定 | 见 `01-design.md` §8（支持 / 未支持 / 无定论 / 无效，合并规则取最弱者） |

## 2. 样本量与运行量

`sd(交互)=0.037`（pilot 取两个交互的较大者）→ `n_显著性=27`、`n_TOST=85` → **`n_seeds=102`**。

运行量：3 种漂移 × 3 臂 × 102 种子 × 500 任务 = 459,000 次任务运行，预计 5–10 分钟（单核）。

## 3. 臂与配置

- `adaptive_online` / `adaptive_frozen`：同一 θ（阶段 2 主臂超参数，val 200 episode），
  唯一差别是任务间是否更新；
- `fix_pipeline`：阶段 2 冻结配置，作为描述性参照（不进入交互检验）；
- **不重新调参**（与阶段 3 一致，理由见 `01-design.md` §7）。

## 4. 数据与划分

| 项 | 值 |
|---|---|
| 确认划分 | 新增 `test3`：500 任务，`seed_base=440000`（`with_split` 构造新配置版本） |
| 开发划分 | 新配置版本下的 `dev`/`val`（与阶段 1–3 的任务集不同；这是刻意的留出） |
| 漂移模式 | 三种条件周期都是 40，只有漂移类型不同；`budget_shift` 的环境预算倍率 0.6 |
| 配对 | 同一 `task_id` 在三种条件下是同一任务（只有漂移变换不同） |

## 5. 报告必填字段

1. 两个交互的点估计、CI、置换 p、Holm、`δ_min` 比较与合并判定；
2. 每个漂移条件下的 `online − frozen`（点估计 + CI），以及 `fix` 的描述性水平；
3. `recovery_time`（KM 中位 + 固定窗口恢复概率 + 删失率）、`post_switch_loss`、
   `forgetting`、`utility_per_compute`、`SR`、`E_C`、违规率；
4. **与阶段 3 的对照**：阶段 3 的 `difficulty`/40 条件下 `online − frozen` 是 −0.0045，
   而本阶段 pilot 是 +0.025（不同任务集）。报告必须说明这可能是任务集效应，
   不能把阶段 3 的零结果当作「难度平移型漂移的稳定属性」；
5. 披露：`n_seeds` 由 pilot 定；三种漂移与 `test3` 均为新条件；
6. 失败与异常运行清单。

## 6. 批准后执行

1. `phase3b.preregistration.frozen = true`、`status: frozen`，记录冻结时间与配置 sha256；
2. `scripts/phase3b_run.py --split test3`（只跑一次），归档 `results/phase3b/<run_id>/`；
3. 写 `reports/phase3b-confirmatory.md`；
4. 无论结果如何都提交原始结果与报告。

## 7. 待确认

- 是否接受 `n_seeds=102`（运行量 459k 次任务运行，单核约 5–10 分钟）；
- 是否接受「三种漂移 + 新划分 test3」这一留出设计；
- 是否接受「不重新调参」。
