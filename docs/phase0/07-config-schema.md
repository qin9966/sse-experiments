# 阶段 0 / 07：配置字段模式

> **权威性。** 本文档描述字段语义；**可执行权威**是
> `scripts/phase0/validate_configs.py`。两者冲突时以校验器为准，并须修正本文档。
> 三份配置文件：`configs/environment.yaml`、`configs/baselines.yaml`、`configs/experiments.yaml`。
> 共同字段：`schema_version` 必须为 `"0.1"`。`0.1` 阶段对**未知字段**宽松（不报错、不生效），
> 但新增字段必须先写进本文档与校验器——否则它就只是注释，不是约定（阶段 0 审阅发现过这个问题）。

## 1. `environment.yaml`

### 1.1 `meta`

| 字段 | 类型 | 必填 | 约束 | 说明 |
|---|---|---|---|---|
| `name` | str | 是 | 非空 | 环境标识 |
| `description` | str | 否 | — | |
| `created` | str | 否 | — | |
| `calibration_status` | enum | 是 | `uncalibrated` \| `calibrated` | 非 `calibrated` 时禁止正式实验 |
| `calibration_note` | str | 否 | — | 校准依据 |

### 1.2 `capabilities[]`

| 字段 | 类型 | 约束 |
|---|---|---|
| `name` | str | 唯一；用于策略与管线的引用 |
| `kind` | str | 唯一；`deps` 引用的是 kind 而非 name |
| `cost` | int | ≥ 1（计算单位） |
| `latency_ticks` | int | ≥ 1 |
| `alpha` | number | logistic 截距 |
| `gamma` | number | > 0 |
| `deps` | list[str] | 每项必须是已存在的 `kind` |
| `max_calls` | int | ≥ 1 |

派生约束：`p_success(d) = 1/(1+e^{-(alpha-gamma·d)})`，`d ∈ {1..5}` 上严格递减；
`p_success(1) ∈ [0.05, 0.99]`，`p_success(5) ∈ [0.01, 0.90]`。

### 1.3 `tasks`

| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `difficulty_levels` | list[int] | 必须为 `[1,2,3,4,5]` | 本仓库约定，改它就等于换环境 |
| `difficulty_weights` | list[number] | 长度相同、全正、和为 1 | 难度分布 |
| `chain_length.base` | int | ≥ 1 | `K = base + floor((d-1)/per_levels)` |
| `chain_length.per_levels` | int | ≥ 1 | |
| `chain_length.max` | int | ≥ base，且 `K(d=5) ≤ 3` | 超过 3 会让穷举预言机变慢 |
| `cue_accuracy` | number | `(0.5, 1.0]` | 线索与真实需求一致的概率；H1 头寸的主杠杆 |
| `difficulty_noise` | int | ≥ 0 | 难度估计的整数扰动幅度 |
| `horizon.base` | int | ≥ 2 | 最大步数 |
| `horizon.per_difficulty` | int | ≥ 0 | |
| `feedback` | enum | `none` \| `binary` \| `full` | `full` 会泄露隐藏类型，仅调试/预言机 |

### 1.4 `budget`

| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `scale` | number | > 0 | 所有计量字段的倍率（阶段 6 的 `B` 因素用它扫描）；1.0 = 不缩放 |
| `compute_units` | int | ≥ 0 且 ≥ 最贵能力成本 | 主硬约束，与 `J` 的 `C` 同口径 |
| `module_calls` | int | ≥ 0 | invoke 次数上限 |
| `tool_calls` | int | ≥ 0 | `kind == "tool"` 次数上限 |
| `memory_slots` | int | ≥ 0 | 记忆写入上限 |
| `interactions` | int | ≥ 0 | 阶段 1 恒为 0（占位） |
| `ticks_cap` | int \| null | null 或 ≥ 1 | null = 只计量不设上限 |

`ticks`（虚拟延迟）**不在**预算向量里：默认只累计、只报告；需要硬上限时用 `ticks_cap`。
预算向量因此是五元组 `(compute_units, module_calls, tool_calls, memory_slots, interactions)`
（与 `SSE_THEORY` §1 一致）。

### 1.5 `structure`

| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `capability_count` | int | `2 ≤ N ≤ len(capabilities)` | 固定结构 `C_0` 取能力表的前 N 项（阶段 6 的 `N` 因素用它扫描） |

### 1.6 `splits`

`dev` / `val` / `test` 三块，各含：

| 字段 | 类型 | 约束 |
|---|---|---|
| `size` | int | > 0 |
| `seed_base` | int | 三者必须互不相同（否则任务集会重叠） |

### 1.7 `nonstationarity`

| 字段 | 类型 | 约束 |
|---|---|---|
| `mode` | enum | `stationary` \| `periodic_switch` \| `random_switch` \| `drift` |
| `switch_every_tasks` | int | 非 `stationary` 时 ≥ 1 |
| `drift` | enum | 非 `stationary` 时 `cue_permutation` \| `difficulty_shift` \| `p_threshold_shift` |
| `difficulty_shift` | int | 难度整体位移量，可负 |

### 1.8 `utility`

| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `lambda_c` | number | ≥ 0 | 必须出现在 `experiments.yaml#pre_registration.lambda_c_sweep` 中 |
| `lambda_l` | number | ≥ 0 | 延迟权重（只影响 `J`，不设硬上限） |
| `lambda_f` | number | ≥ 0 | 违规惩罚；阶段 1 需按 05 §11 重新审视 |

## 2. `baselines.yaml`

### 2.1 共享引用

| 字段 | 类型 | 约束 |
|---|---|---|
| `budget_source` | str | `file.yaml#/path` 形式，必须能解析 |
| `observation_source` | str | 同上 |
| `feedback_source` | str | 同上 |

引用机制的目的是让「预算对齐」在配置层就成立：臂**不能**覆盖预算字段，只能引用。

### 2.2 `tuning`

| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `n_eval_max` | int | ≥ 1 | 每臂最多评估的配置数 |
| `tasks_per_eval` | int | ≥ 1 | 每个配置的评估任务数 |
| `compute_units_per_task` | str | 必须为 `"same_as_budget"` | 防止调参时偷偷加预算 |
| `selection_rule` | str | 必须写明选择规则 | 目前为 `max_mean_J_on_val; tie_break=simpler` |
| `split` | str | 必须为 `val` | 防信息泄漏 |

### 2.3 `arms[]`

| 字段 | 类型 | 约束 |
|---|---|---|
| `id` | str | 唯一 |
| `label` | str | 人类可读名 |
| `hypothesis_role` | str | 必须写明该臂在假设检验中的角色（防止「陪跑基线」） |
| `scheduler` | enum | `fixed` \| `heuristic` \| `adaptive` \| `random` \| `oracle` |
| `variant` | str | 可选；同一 `scheduler` 的不同实现，如 `budget_aware`（资源感知贪心，见 `02` §2） |
| `mode` | str | `adaptive` 必须给出：`offline_fit_freeze`（阶段 2）或 `online_update`（阶段 3） |
| `params` | map | 该臂的初始参数 |
| `tuning_grid` | map[str, list] | 非空；各臂组合数必须相同 |
| `n_configs` | int | 必须等于 `tuning_grid` 的组合数，且 ≤ `tuning.n_eval_max` |

`fixed` 臂的 `params.pipeline` 与 `tuning_grid.pipeline` 中的每个元素必须是
`environment.yaml` 里存在的能力 `name`。

### 2.4 `privileged[]`

只有 `oracle`。约束：`id` 不得出现在 `arms` 中；必须存在（用于头寸与遗憾）。

## 3. `experiments.yaml`

### 3.1 `pre_registration`

| 字段 | 类型 | 约束 |
|---|---|---|
| `frozen` | bool | `true` 之后不得再改；改动 = 新建 phase 块 |
| `alpha` | number | `(0,1)` |
| `power` | number | `(0,1)` |
| `inference_unit` | str | 必须为 `seed` |
| `multiplicity_correction` | str | 必须为 `holm` |
| `equivalence_method` | str | 必须为 `tost_90ci` |
| `delta_min_sr` / `delta_eq_sr` | number | `0 < delta_eq < delta_min` |
| `delta_min_j` / `delta_eq_j` | number | 同上 |
| `n_seeds` | int | 必须等于 `seeds` 长度 |
| `seeds` | list[int] | 非空、互不相同、非负；**显式列表**，不允许区间简写 |
| `lambda_c_sweep` | list[number] | ≥ 3 个水平；必须包含 `environment.yaml#utility.lambda_c` |
| `splits` | map | `{tune: val, confirm: test}` |

### 3.2 `experiments.<id>`

公共字段：

| 字段 | 类型 | 约束 |
|---|---|---|
| `hypothesis` / `hypotheses` | str / list | 取值 `H1`–`H6` |
| `tasks_per_seed` | int | > 0 |
| `split` | str | 确认性实验必须为 `test` |
| `controlled` | map | 该阶段固定的维度取值（如 `{S: 0, Sch: 1, E: 1}`） |
| `primary_outcomes` | list[str] | 主结果变量 |
| `co_primary_outcomes` | list[str] | 共同主要结果变量（可选）；与 `primary_outcomes` 一起构成族允许的 `outcomes` |
| `secondary_outcomes` | list[str] | 次级结果变量，**不得**出现在 `family` 中 |
| `estimands` | list[str] | 该实验估计的对比量名（phase4 用；`family` 可引用） |
| `contrasts[]` | list | 每项必须含 `name`；`arms` 中的臂必须可解析 |
| `family` | list[map] | **族定义**：每项 `{name, outcomes}`；`name` 必须是该实验的 contrast 或 estimand，`outcomes` 必须是 `primary ∪ co_primary` 的子集；族内检验数 = `Σ len(outcomes)`；空列表 = 无确认性检验 |
| `arms` | list[str] | arm id 或 phase4 的配置 id（`000`…`111`） |
| `gates` | map / list | 前提检查项 |

阶段特有字段：

| 实验块 | 特有字段 | 约束 |
|---|---|---|
| `phase2_separation` | `controlled: {S,Sch,E,nonstationarity}` | `S=0, E=0, nonstationarity=stationary` |
| `phase3_nonstationary` | `factor_levels`, `adaptive_variant`, `controlled` | `adaptive_variant: online_update`；`controlled = {S:0, Sch:1, E:1}`（在线更新使参数跨任务持久，见 05 §5） |
| `phase4_factorial_codesign` | `configs[8]`, `isolation_contract`, `reported_separately`, `estimands` | 8 个 id 齐全；`id == f"{S}{Sch}{E}"`；`isolation_contract: enforced`；`design` 写明 ±1/2 编码 |
| `phase5_capability_boundary` | `thresholds`, `boundary_metric`, `requires`, `contrasts[4]`, `family` | `arms` 引用 phase4 的 id；4 个对比（3 个阈值 + `ΔQ`）各配 1 个 outcome |
| `phase6_boundary_scaling` | `factor_mapping` | 恰好 4 个因素（`H_task_horizon`/`U_uncertainty`/`N_complexity`/`B_budget`）；每项含 `env_path`（必须在 `environment.yaml` 中可解析）与 `values`（≥ 2 水平）；`family: []` |

### 3.3 `outputs`

| 字段 | 类型 | 约束 |
|---|---|---|
| `required` | list[str] | 必须覆盖 `runs.csv`、`summary.csv`、`statistics.json`、`accounting.csv`、`config.json`、`log.txt` |
| `report_template` | str | 指向 `docs/phase0/04 §8` |
| `archive` | str | 归档路径模板 |

## 4. 跨文件不变式（校验器逐条检查）

1. `environment.yaml` 的 `utility.lambda_c` ∈ `experiments.yaml` 的 `lambda_c_sweep`。
2. `baselines.yaml` 各臂的 `n_configs` 相等，且 ≤ `tuning.n_eval_max`。
3. `baselines.yaml` 引用的能力名都存在于 `environment.yaml#capabilities`。
4. `experiments.yaml` 引用的 arm id / phase4 配置 id 都存在。
5. phase4 的 8 个配置齐全、id 与位组合一致。
6. `n_seeds == len(seeds)`，且 seeds 互异。
7. 每个 `delta_eq < delta_min`（SR 与 J 两个口径）。
8. `family` 的每个 `name` 都能在该实验的 `contrasts[].name` 或 `estimands` 中找到；
   每个 `outcome` 都在 `primary_outcomes ∪ co_primary_outcomes` 中。
9. `phase6.factor_mapping` 的每个 `env_path` 都能在 `environment.yaml` 中解析
   （`tasks/horizon/base`、`tasks/cue_accuracy`、`structure/capability_count`、`budget/scale`）。
10. `structure.capability_count` 在 `2..len(capabilities)` 内；`budget.scale > 0`。

校验器会打印每个实验块的**族大小**（= `Σ len(outcomes)`），供与 `04` §2.4 的表对照：
当前为 `phase2=8, phase3=2, phase4=2, phase5=4, phase6=0`。

## 5. 修改配置的流程

1. 任何字段变化都意味着**新的运行**：必须先把新配置写入文件，再在 `meta`/注释里写明变更理由。
2. `pre_registration.frozen=true` 之后，修改必须以**新增 phase 块**的方式表达，
   不允许改既有块；旧块保留，作为已发生实验的记录。
3. 校准（`environment.yaml` 的 `alpha/gamma/cue_accuracy/budget`）必须在 `dev` 种子上进行，
   并在 `calibration_note` 中写清：改了什么、从什么改成什么、依据是什么。
4. 每次校准后重跑 `validate_configs.py` 与 `tests/`，并提交。
