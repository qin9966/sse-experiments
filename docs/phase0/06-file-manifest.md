# 阶段 0 / 06：文件清单、阶段映射与完成标准

> 对应规范 §9（初始软件架构）、§10（实验产出）、§11（路线图）、§12（当前首要任务：
> 「列出需要创建或修改的文件」）。

## 1. 仓库现状与规范 §9 目录的对应

规范 §9 给出的目录名是 `sse-experiments/`，本仓库根目录即承担该角色。
与规范 §9 的差异有三处，全部属于规范 §9 末段允许的「结构可调整、模块边界不变」：

1. 设计文档集中在 `docs/phase0/`，不放在根目录；
2. `sse/environment/` 下增加 `capability.py` 与 `task.py`（数据类拆分，见 `01` §2）；
3. `sse/experiments/*` 在表中用通配表示，实际对应规范 §9 明列的
   `separation.py` / `adaptive_scheduling.py` / `factorial_codesign.py` /
   `capability_boundary.py` / `boundary_scaling.py` 五个文件（阶段 2–6，均在待建状态）。

| 规范 §9 路径 | 本仓库路径 | 阶段 | 状态 |
|---|---|---|---|
| `README.md` | `README.md` | 0 | 已建（阶段 0 更新） |
| `SSE_THEORY.md` | `SSE_THEORY.md` | 0 | 已建 |
| `pyproject.toml` | `pyproject.toml` | 1 | **已建（阶段 1）** |
| `configs/environment.yaml` | `configs/environment.yaml` | 0 | 已建（阶段 1 校准为 `calibrated`） |
| `configs/baselines.yaml` | `configs/baselines.yaml` | 0 | 已建 |
| `configs/experiments.yaml` | `configs/experiments.yaml` | 0 | 已建 |
| `sse/environment/{task_env,task_generator,nonstationary,privileged}.py` | 同左 | 1 | **已建（阶段 1）** |
| `sse/environment/{capability,task}.py` | 同左 | 1 | **已建（阶段 1，拆分见 `01` §2）** |
| `sse/structure/capability_space.py` | 同左 | 1 | **已建（阶段 1）** |
| `sse/scheduling/{fixed,heuristic,budget_aware,adaptive,random_policy}.py` | 同左 | 1–2 | **已建（阶段 1；budget_aware 为规范 §6.4 要求的资源感知基线）** |
| `sse/evolution/{memory,feedback,updater}.py` | 同左 | 1–4 | **已建最小实现（阶段 1 不启用 E）** |
| `sse/agents/{baseline_agent,sse_agent,runner}.py` | 同左 | 1 | **已建（阶段 1）** |
| `sse/experiments/{separation,adaptive_scheduling,factorial_codesign,capability_boundary,boundary_scaling}.py` | 同左 | 2–6 | 待建（阶段 1 只建了 `smoke.py`） |
| `sse/experiments/smoke.py` | 同左 | 1 | **已建（十条验收的编排）** |
| `sse/evaluation/{metrics,statistics,reporting}.py` | 同左 | 1–2 | **已建（阶段 1）** |
| `sse/visualization/plots.py` | 同左 | 2 | 待建 |
| `tests/` | `tests/` | 0– | 阶段 0 契约测试 4 项 + 阶段 1 测试 35 项 |
| `scripts/` | `scripts/phase0/`、`scripts/phase1_*.py`、`scripts/phase2_{audit,pilot}.py` | 0–2 | **已建** |
| `results/` | `results/phase1/`、`results/phase2-pilot/`、`results/phase2-audit/` | 1–2 | **已建（test 尚未使用）** |
| `reports/` | `reports/phase1-smoke.md` | 1+ | **已建（阶段 1 报告）** |
| `docs/phase2/` | 冻结前审计与方案 | 2 | **已建（等待人工审核）** |

阶段 0 新增/修改的文件：

```
SSE_THEORY.md                                 新增  形式化工作稿
configs/environment.yaml                      新增  环境配置（未校准）
configs/baselines.yaml                        新增  臂与调参网格
configs/experiments.yaml                      新增  预注册与五阶段实验定义
docs/phase0/README.md                         新增  阶段 0 索引
docs/phase0/01-environment-interface.md       新增  最小合成环境接口
docs/phase0/02-separation-experiment.md       新增  能力—调度分离方案
docs/phase0/03-budget-alignment.md            新增  资源预算对齐
docs/phase0/04-metrics-statistics.md          新增  指标、统计与证伪
docs/phase0/05-open-questions.md              新增  未决问题台账
docs/phase0/06-file-manifest.md               新增  本文件
docs/phase0/07-config-schema.md               新增  配置字段约束
scripts/phase0/validate_configs.py            新增  配置校验器
scripts/phase0/check_estimands.py             新增  对比量「已知答案」检验
scripts/phase0/power_analysis.py              新增  样本量计算
tests/test_phase0_contracts.py                新增  契约测试入口
README.md                                     修改  更新状态与文档索引
docs/environment.md                           修改  同步实测依赖版本
.gitignore                                    修改  忽略 .scratch/
```

## 2. 阶段映射（规范 §11）

| 阶段 | 内容 | 进入条件 | 本阶段产出 |
|---|---|---|---|
| **0** | 规范与设计 | — | 本文档集 + 配置模式 + 校验器 |
| 1 | 最小合成环境 | 阶段 0 完成 + 05 的 1–3 号问题定稿 + 批准 | 环境、能力空间、四种调度器（含资源感知变体）、预算计量、基础评估；`01` §6 十条验收全过 |
| 2 | 能力—调度分离（H1） | 阶段 1 验收通过；`dev` 上头寸 `H_SR > 0` | `results/phase2/<run_id>/` + 报告 |
| 3 | 非平稳下的自适应调度（H2） | 阶段 2 结论已报告 | 同上 |
| 4 | SSE 析因协同设计（H3） | 阶段 3 完成；05 §4 的功效问题已定 | 8 配置 × 68 种子结果 |
| 5 | 能力边界扩展（H4） | 阶段 4 完成 | 留出集边界曲线 |
| 6 | 边界条件与扩展关系（H5/H6） | 阶段 5 完成；05 §12 已定稿 | 四因素扫描结果 |
| 7 | 真实 AI 系统 | 合成实验结论已定稿；05 §10 的推广条件已写明 | 真实系统对照 |

### 2.1 阶段 1 的最小实现计划（规范 §12「提出一份简明的实现计划」）

按依赖顺序，每步都可独立验收；**任何一步的验收不过，不进入下一步**：

1. **数据类与配置加载**（`sse/environment/{capability,task}.py`、`pyproject.toml`）：
   读取 `configs/environment.yaml`，校验失败即报错；不含任何默认值分支。
2. **任务生成器**（`task_generator.py`）：确定性 `(split, index) → Task`；先写测试，
   断言同配置两次生成的任务哈希相同、不同 split 的 `seed_base` 不重叠。
3. **环境**（`task_env.py`）：`reset/step/accounting`，三种结束方式（`01` §4.1）、
   预算计量恒等式、违规与枯竭的区分（`01` §4.3）。
4. **特权接口与审计**（`PrivilegedEvaluator` + `ReadOnlyEnvFacade`）：防泄漏三道机制
   （`01` §4.5），审计计数为 0 的测试先行。
5. **预言机**（DP 实现，`01` §4.4）：对每个任务给出最优轨迹；断言「预言机成功率 ≥ 任一固定管线」。
6. **能力空间与调度器**（`structure/capability_space.py`、`scheduling/*`）：
   固定 / 启发式（含 `budget_aware` 变体）/ 随机 / 自适应（离线拟合）；
   `π_budget` 作为 `heuristic.py` 的一个变体实现（`variant: budget_aware`），接口签名按 `01` §3。
7. **评估**（`evaluation/metrics.py`）：从轨迹算 `R/C/L/F/J`；断言「由日志重算 == 运行返回」。
8. **冒烟与头寸**（`scripts/` + `01` §6）：跑 10 条验收，估计 `H_SR` 的 95% 下界；
   写成可重复执行的脚本，输出归档到 `results/phase1/<run_id>/`。

预计工作量：1–2 个工作日（不含校准迭代）。**不在阶段 1 内做**：非平稳、演化、8 配置、
统计检验模块——它们分别在阶段 3、4、4、2 才需要。

**阶段 0 的边界（必须明确写出，避免「文档变相开工」）。**
本次没有写任何实验代码，没有产生任何实验数据；`configs/environment.yaml` 的数值是
**未校准的起始猜测**，不能用于得出结论。任何「SSE 有效/无效」的表述目前都没有依据。

## 3. 阶段 0 交付物核对表（README 的 7 项）

| README 要求 | 落点 | 状态 |
|---|---|---|
| 1. `SSE_THEORY.md`：S/π/E、J、𝒬 的形式化 | `SSE_THEORY.md` | 完成（工作稿，§13 有 3 条阻塞） |
| 2. `configs/` 三份配置的模式定义 | `configs/*.yaml` + `07-config-schema.md` + 校验器 | 完成 |
| 3. 最小合成环境接口设计 | `01-environment-interface.md` | 完成（含 10 条验收断言） |
| 4. 能力—调度分离的具体比较方案 | `02-separation-experiment.md` | 完成 |
| 5. 资源预算对齐方案 | `03-budget-alignment.md` | 完成（含 10 项检查清单） |
| 6. 指标、统计方法与证伪标准 | `04-metrics-statistics.md` | 完成（含 `δ_min`/`δ_eq` 与判定规则） |
| 7. 文件清单 + 未解决理论问题 | `06`（本文）+ `05-open-questions.md` | 完成 |

规范 §12「当前的首要任务」八项的落点（README 的 7 项是它的精简版）：

| 规范 §12 要求 | 落点 |
|---|---|
| 阅读规范并检查现有代码仓库 | 本文件 §1（仓库检查结果）+ `SSE_THEORY` §11（章节映射） |
| 提出一份简明的实现计划 | 本文件 §2.1 |
| 定义最小可行的合成实验环境 | `01-environment-interface.md` |
| 明确能力—调度分离的比较方案 | `02-separation-experiment.md` |
| 说明如何确保资源预算相同 | `03-budget-alignment.md` |
| 定义指标、统计方法与证伪标准 | `04-metrics-statistics.md` |
| 列出需要创建或修改的文件 | 本文件 §1 |
| 指出尚未解决的理论假设 | `05-open-questions.md` |
| 批准前不做大规模实现或高成本实验 | `README.md` 立场段 + 本文件 §2 的阶段 0 边界 |

## 4. 阶段 0 的完成标准（Definition of Done）

- [x] 全部交付物写入仓库；文档间引用路径可解析（`tests` 的链接检查覆盖）
- [x] `validate_configs.py` 通过（允许 `uncalibrated` 警告），并打印各阶段检验族大小
- [x] `check_estimands.py` 通过（±1/2 编码、饱和/缩减模型、不平衡四类检验）
- [x] `power_analysis.py` 输出的表与 `02` §4 一致
- [x] `unittest discover -s tests` 通过
- [x] 未决问题台账标明 3 条阻塞项，以及 3 条已定稿项（05 §5 演化标签、§11 违规口径、§12 H/N 操作化）
- [ ] **批准**：用户确认阶段 0 结束、可以进入阶段 1
- [ ] 05 的 1–3 号（信息通道等价、调参预算、λ 扫描）形成书面定稿

「- [x] 路径可解析」只断言链接目标存在，**不**断言各文档的数值/口径一致——后者靠
`validate_configs.py` 的跨文件不变式（`07` §4）与人工审阅。最后两项需要单独决策。

复核命令（`PYTHONIOENCODING` 必须设，否则中文输出在 GBK 控制台花屏）：

```powershell
$env:PYTHONIOENCODING='utf-8'
C:\Python313\python.exe scripts/phase0/validate_configs.py
C:\Python313\python.exe scripts/phase0/check_estimands.py
C:\Python313\python.exe scripts/phase0/power_analysis.py
C:\Python313\python.exe -m unittest discover -s tests -v
```

## 5. 进入阶段 1 之前需要用户决定的事（已由用户于 2026-10 批准，保留作记录）

1. **是否批准阶段 0 结束** —— 已批准。
2. **05 的三条阻塞项** —— 已按操作性默认执行，阶段 2 前见 `docs/phase2/`。
3. **计算预算**：实际阶段 1 运行量极小（冒烟 0.15 s/4000 次；pilot 数分钟）。
4. **依赖策略**：阶段 1 只用了 numpy/PyYAML，未安装任何新依赖。

阶段 2 的准备记录见 `docs/phase2/`；冻结前必须由人决定的三件事见
`docs/phase2/03-freeze-plan.md` §6。

## 6. 阶段 1 实施记录（2026-10）

**做了什么。** 按 §2.1 的实现计划实现了最小合成环境、预言机、五种策略（4 基线 + 1 自适应）、
预算计量、指标与统计工具，并把 `01` §6 的十条验收写成测试与脚本。

```
pyproject.toml
sse/__init__.py
sse/config.py                        配置加载、哈希、预算缩放
sse/environment/capability.py        能力与 p_c(d)
sse/environment/task.py              Task / Observation / Action / StepResult / EpisodeRecord
sse/environment/task_generator.py    CRN 任务生成（含依赖先行与漂移）
sse/environment/nonstationary.py     相位与漂移
sse/environment/task_env.py          三种结束方式、违规语义、计量恒等式
sse/environment/privileged.py        预言机 DP + 确定性策略的解析期望
sse/structure/capability_space.py    Structure（C_t）
sse/scheduling/{fixed,heuristic,budget_aware,adaptive,random_policy}.py
sse/evolution/{memory,feedback,updater}.py   最小实现（阶段 1 不启用 E）
sse/agents/{runner,baseline_agent,sse_agent}.py
sse/evaluation/{metrics,statistics,reporting}.py
sse/experiments/smoke.py             十条验收的编排
scripts/phase1_smoke.py              验收脚本（写 results/phase1/）
scripts/phase1_pilot.py              dev 上的 pilot（校准与头寸）
tests/test_phase1_environment.py     28 项单元测试
tests/test_phase1_acceptance.py      3 项验收测试
```

**十条验收（`scripts/phase1_smoke.py`，dev，quick 模式）。**

| # | 结果 | 实测 |
|---|---|---|
| 1 确定性重放 | PASS | 同任务同动作序列两次运行逐字段相同 |
| 2 配置可追溯 | PASS | 配置哈希 `2a8b5831…`，任务集哈希一致 |
| 3 预言机支配 | PASS | 50 任务上 `π*` 的解析成功率 ≥ 三个简单策略 |
| 4 计量完整 | PASS | `Σcharged == compute_used`，且不超预算 |
| 5 无泄漏 | PASS | 换隐藏需求链（观测不变）后动作前缀完全相同 |
| 6 结构边界 | PASS | 调用 `C_t` 外能力抛 `KeyError` |
| 7 指标可重算 | PASS | 日志重算的 `J` 与运行时相差 < 1e-12 |
| 8 非平稳真实 | PASS | 线索 argmax 偏移分布在 roll0/roll2 两组间显著不同，χ²=51.63（df=5），对齐率 0.507 vs 0.240 |
| 9 吞吐 | PASS | 4000 次任务运行 0.14 s（单核） |
| 10 头寸（准入） | PASS | `H_SR=+0.436`，bootstrap 95% CI [0.392, 0.481]（400 任务） |

**pilot（dev，400 任务 × 5 种子，`results/phase1/pilot-dev.json`）。**

| 臂 | SR | E[J] | E[C] | 违规率 |
|---|---|---|---|---|
| `fix_pipeline` | 0.198 | +0.121 | 3.65 | 0 |
| `heuristic_cue` | 0.432 | +0.273 | 7.60 | 0 |
| `budget_aware_greedy` | 0.425 | +0.285 | 6.68 | 0 |
| `random_uniform` | 0.081 | +0.021 | 2.82 | 0 |
| `adaptive_contextual`（5000 episode，lr=0.1） | 0.457 | +0.299 | 7.49 | 0 |
| `oracle` | 0.965 | +0.883 | 3.88 | 0 |

这些数字只用于校准与验收，**不是** H1 的结论：全部在 `dev` 上，`test` 尚未使用，
且自适应性臂尚未按 `02` §2 的 24 格调参预算选定配置。

**实现期的四处设计决定（都写进了代码注释与文档）。**

1. **需求链必须依赖先行**：`01` §5 原写法会让 `tool←plan`、`verify←reason` 永远不可满足，
   阶段 1 改为「依赖已在更早子任务出现才允许抽入」（`01` §5 第 5 条已更新）。
2. **`max_calls` 设为 12 = 预算**：让预言机 DP 忽略调用计数而不损失精确性（`01` §3.1/§4.4）。
3. **自适应改用线性 softmax**：表格 softmax 在 68 状态×5 动作上每个状态只更新几十次，
   5000 episode 时 SR 0.33；线性特征 5000 episode 时 SR 0.50（同预算下的实测对比）。
   特征集见 `sse/scheduling/adaptive.py` 的 `FEATURE_NAMES`。
4. **自适应加可行性掩码**：不允许选择买不起的能力（只用观测里的剩余预算），
   否则违规率 10%+；掩码后为 0，且不构成信息优势。

**未做（阶段 2 及以后）。** `test` 评估、统计检验族、24 格调参、绘图、非平稳实验编排。

**进入阶段 2 的条件。** ①用户批准；②`test` 只跑一次；③`02` §2 的调参预算执行；
④`results/phase2/<run_id>/` 与报告按 `04` §8 模板产出。

## 7. 阶段 2 记录（2026-10：准备 → 冻结 → 一次性 test）

依据用户提供的《阶段 1 实验报告》反馈意见（§四、§六），先完成三项冻结前审查，再由用户
批准冻结，然后一次性运行 `test`。

### 7.1 冻结前审查

| 审查 | 产物 | 结论 |
|---|---|---|
| 文档↔代码一致性 | `docs/phase2/01-consistency-audit.md`、`scripts/phase2_audit.py` | 一致；主要终点改为 `E[J]`（原为 J+SR 双主） |
| 公平性（信息/能力/资源/训练成本） | `docs/phase2/02-fairness-audit.md` | 前三者对齐；训练成本由 25× 改为**等量**（主臂 200 ep × 24 = 4,800） |
| 样本量与冻结方案 | `docs/phase2/03-freeze-plan.md`、`scripts/phase2_pilot.py` | `n_seeds=30`（由 pilot 配对 SD 重算） |

阶段 2 pilot（val 调参、dev 估计，400 任务 × 10 种子）：

| 对比 | ΔJ（95% CI） | ΔSR |
|---|---|---|
| 主臂（200 ep）− 固定管线 | +0.0725 [+0.0592, +0.0861] | +0.0617 |
| 主臂 − 资源感知基线 | +0.0318 [+0.0185, +0.0454] | +0.0567 |
| 敏感性臂（5000 ep）− 固定管线 | +0.0415 [+0.0289, +0.0533] | +0.0328 |

### 7.2 冻结与确认性运行

- 用户批准三项决定：限定对照用**优越性**判据；`δ_min(J)=0.05` 维持；
  5000 episode 臂为描述性敏感性分析。预注册 `frozen: true`（2026-10-22，
  `configs/experiments.yaml` sha256 `f838f57a…`）。
- 运行：`scripts/phase2_run.py --split test`，6 臂 × 30 种子 × 500 任务 = 90,000 次任务运行；
  归档 `results/phase2/20261022T124744Z/`；任务层补充分析 `scripts/phase2_tasklevel.py`。
- **判定**：`ada − fix` 支持（ΔJ=+0.0987 [+0.0932, +0.1042]，Holm 显著，点估计 ≥ `δ_min`）；
  `ada − budget` 支持（ΔJ=+0.0383 [+0.0329, +0.0438]，优越性判据）；**H1 支持**。
- 报告：`reports/phase2-confirmatory.md`。

### 7.3 新增文件

`docs/phase2/{README,01,02,03}.md`、`sse/experiments/tuning.py`、
`scripts/phase2_{audit,pilot,run,tasklevel}.py`、`tests/test_phase2_audit.py`、
`results/phase2-pilot/`、`results/phase2-audit/`、`results/phase2/20261022T124744Z/`、
`results/phase2-devcheck/`、`reports/phase2-confirmatory.md`。

## 8. 阶段 3 的冻结前准备（2026-10，等待批准冻结）

依据《阶段 2 实验报告》反馈意见 §五：核心对照必须是**与在线组同一初始策略的冻结组**，
并保留未用于开发的漂移模式。

| 产物 | 内容 |
|---|---|
| `docs/phase3/01-design.md` | H2 的可检验形式、冻结孪生对照、留出漂移模式、指标定义、pilot 结果、样本量、不重新调参的理由 |
| `docs/phase3/02-freeze-plan.md` | 冻结方案（臂、`n_seeds=26`、判定规则、报告字段、待确认项） |
| `scripts/phase3_pilot.py` | dev pilot（cue 漂移，5 种子） |
| `scripts/phase3_run.py` | 确认性运行器（`test` 只跑一次；未冻结时拒绝运行） |
| `sse/experiments/sequence.py`、`sse/evaluation/nonstationary.py` | 序列运行与切换后指标 |
| `tests/test_phase3_nonstationary.py` | 8 项契约测试（孪生一致性、在线才更新、序列指标、留出模式、预注册结构） |

pilot 关键数字（dev，`cue_permutation`/50，400 任务 × 5 种子）：

- `online − frozen` 的 `mean_J`：+0.028 [+0.013, +0.043]；`sd=0.0183` → `n_seeds=26`；
- 但所有自适应臂都差于固定管线（固定管线不看线索，对 cue 漂移免疫）→
  阶段 3 只能检验「更新 vs 不更新」，不能主张「非平稳下自适应调度优于固定调度」；
- 主要终点在 pilot 后由「切换后损失」改为「序列平均 J」（损失与臂自身水平相关，
  该决定与理由已写入 `01-design.md` §4 与 `02-freeze-plan.md` §1 的披露）。

**状态**：阶段 3 已冻结并一次性运行 `test`（`results/phase3/20261022T150123Z/`）。
判定：`online − frozen` 的 `mean_J` = −0.0045 [−0.0086, −0.0003]，
90% CI 在 ±0.01 等价区间内 → **H2 未支持**；结合 dev 上 `cue_permutation` 的 +0.028，
当时的结论收窄为「适应收益依赖漂移类型」。报告：`reports/phase3-confirmatory.md`。

## 9. 阶段 3b 记录（2026-10：漂移类型 × 在线更新）

依据《阶段 3 实验报告》反馈意见 §三.4/§五，把「漂移类型 × 是否更新」做成同一实验内的配对交互检验。

| 项 | 内容 |
|---|---|
| 设计 | 3 漂移（cue 旋转 / 难度 +1 / 环境预算 ×0.6）× {冻结, 在线}，同一 `task_id`、同一初始 θ |
| 新划分 | `test3`（500 任务，`seed_base=440000`），三种漂移与 `test3` 均未在阶段 1–3 使用 |
| 样本量 | `n_seeds=102`（pilot 交互 sd=0.037 → 显著性 27、TOST 85、×1.2） |
| 运行量 | 3 × 3 × 102 × 500 = 459,000 次任务运行 |
| 新增代码 | `Task.budget_scale` + `budget_shift` 漂移、`TaskGenerator(pattern=...)`、`with_split`；`scripts/phase3b_{pilot,run}.py`；`tests/test_phase3b_drift_boundary.py` |
| 判定 | `cue − budget` 交互与 0 等价（未支持）；`cue − difficulty` +0.0099（显著但 < δ_min，无定论）→ **H2b 未支持** |
| 关键结果 | 三种漂移下 `online − frozen` 均为正（+0.043…+0.053）；**阶段 3 的零结果（−0.0045）未能复现** |
| 报告 | `reports/phase3b-confirmatory.md` |

阶段 3 的报告已加「后记」：其「适应收益依赖漂移类型」的结论降级为未证实假说；
原始数字与当时的判定保留不改。
