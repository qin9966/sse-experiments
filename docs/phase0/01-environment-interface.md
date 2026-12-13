# 阶段 0 / 01：最小合成环境的接口设计

> 对应规范 §6.1（合成环境）、§9（模块边界）、§11（阶段 1）。
> 本文只定义**接口与语义契约**，不含实现。实现属于阶段 1，须先获得批准（规范 §12 末段）。
> 术语与符号以 [`../../SSE_THEORY.md`](../../SSE_THEORY.md) 为准。

## 1. 目标与非目标

**目标。** 提供一个「真实动态已知」的环境，使因果因素可以被逐一隔离：
能力可用性、调度策略、演化机制、非平稳性、预算、信息通道都能由配置单独开关，
且任意一次运行都能被逐比特重放。

**非目标（阶段 1）。**

- 不模拟真实大模型、真实工具或真实检索（规范 §7/§11：真实系统属于阶段 7）。
- 不做高保真延迟模型。延迟只用虚拟 tick，**不使用墙钟**作为决策或效用输入。
- 不追求任务「像人」。任务只需满足：隐藏结构已知、难度可控、调度有头寸（见 03 与 SSE_THEORY §8）。

**为什么先做合成环境。** 合成环境里 `σ_q` 是已知的，因此可以计算预言机、可以验证「失败原因」、
可以把「能力不足」与「调度不当」分开。真实环境里这三件事都无法直接观测。

## 2. 模块边界

按规范 §9 的目录约定，阶段 1 只实现下列模块（其余留空目录或省略）：

```
sse/
├── environment/
│   ├── capability.py      # Capability 数据类与 p_c(d)
│   ├── task.py            # Task / Observation / Action / StepResult 数据类
│   ├── task_generator.py  # 任务采样（确定性、按 (seed, task_id)）
│   ├── task_env.py        # TaskEnv：reset/step/accounting/ground_truth
│   └── nonstationary.py   # 分布变化调度器
├── structure/capability_space.py   # Structure：可用集合与配置面
├── scheduling/
│   ├── fixed.py           # π_fix
│   ├── heuristic.py       # π_heur 与 budget_aware 变体（π_budget，`variant: budget_aware`）
│   └── adaptive.py        # π_ada（阶段 2 离线拟合，阶段 3 在线更新）
├── evolution/{memory,feedback,updater}.py
├── agents/{baseline_agent,sse_agent}.py
└── evaluation/{metrics,statistics,reporting}.py
```

**依赖方向（强制，用测试断言）。** `environment` 不得 import `scheduling` / `evolution` / `agents`。
`evaluation` 可以 import 全部模块，但任何被调度器调用的代码路径不得 import `evaluation`。
这条约束防止「评估逻辑渗进策略」。

**相对规范 §9 的偏差。** 上树在 `environment/` 下增加了 `capability.py` 与 `task.py`
（把能力与任务的数据类从 `task_env.py` 拆出，便于测试与循环导入规避）。规范 §9 末段允许
「具体文件结构可以随着项目推进而调整，但必须保留环境、能力结构、调度、演化、评估和实验编排
之间的模块边界」——这两处拆分不改变模块边界。`docs/phase0/06` §1 的映射表按此记录。

## 3. 数据结构契约

### 3.1 Capability

```python
@dataclass(frozen=True)
class Capability:
    name: str                 # 如 "retrieve"
    kind: str                 # retrieve|plan|reason|verify|memory|tool
    cost: int                 # κ_c ∈ {1,2,3}，计算单位
    latency_ticks: int        # ℓ_c = δ * κ_c，δ 默认 1
    alpha: float              # logistic 曲线截距
    gamma: float              # logistic 曲线斜率（>0）
    deps: frozenset[str]      # 依赖的能力 kind 集合
    max_calls: int            # 单任务最大调用次数

    def p_success(self, difficulty: int) -> float:
        """logistic(alpha - gamma * difficulty)，difficulty ∈ {1..5}"""
```

约束（由配置校验器检查，见 `configs/` 与 `scripts/phase0/validate_configs.py`）：

- `p_success(d)` 在 `d ∈ [1,5]` 上严格递减，且 `0.05 ≤ p_success(1) ≤ 0.99`、`0.01 ≤ p_success(5) ≤ 0.9`；
- `cost ≥ 1`，`latency_ticks ≥ 1`，`max_calls ≥ 1`；
- `deps` 中的 kind 必须存在于全局能力表。

**关于 `max_calls`。** 阶段 1 的配置把它设为 12（= `budget.compute_units`），即它**不构成额外约束**：
总计量 12 已经限制了调用数，因此在阶段 1 里 `max_calls` 是冗余的。这样做的目的是让预言机的
动态规划可以忽略调用计数而不损失精确性（见 §4.4）。若未来把 `max_calls` 调到小于预算，
预言机就退化为上界，必须在报告中注明（校验器会在这种情况下给出警告）。

### 3.2 Task（评估器持有）

```python
@dataclass(frozen=True)
class Task:
    task_id: int
    difficulty: int                       # d_q ∈ {1..5}
    chain: tuple[Subtask, ...]            # σ_q：有序、不可见
    features: Observation                # x_q：可见
    horizon: int                          # H_q：最大步数
    split: str                            # "dev" | "val" | "test"

@dataclass(frozen=True)
class Subtask:
    kind: str            # 期望的能力类型
    difficulty: int      # 子任务难度（≤ d_q，阶段 1 简化为同 d_q）
```

### 3.3 Observation（调度器可见的全部信息）

```python
@dataclass(frozen=True)
class Observation:
    difficulty_estimate: int       # d_q 的含噪估计（噪声为配置参数）
    cues: tuple[int, ...]          # 长度 6，每个 kind 一条二值线索，准确度 a
    remaining_budget: Budget       # 剩余计量
    step_index: int                # 已执行步数
    last_outcome: str | None       # "success" | "failure" | None（见 feedback 模式）
    verify_available: bool         # 当前子任务是否为 verify（只给合法性，不给「该用哪个能力」）
```

**这条边界的意义。** `Observation` 是调度器唯一能看到的东西。`σ_q`、`chain`、`task_id`
对应的真实需求、以及当前任务的最终结果，都不在其中（`task_id` 仅在 `Task` 上，不进 `Observation`）。

### 3.4 Action 与 StepResult

```python
@dataclass(frozen=True)
class Action:
    kind: str                      # "invoke" | "stop"
    capability: str | None         # invoke 时必填
    params: dict | None            # 阶段 1 保留字段，不使用

@dataclass(frozen=True)
class StepResult:
    observation: Observation
    done: bool
    success: int                   # 终局成功指示 R ∈ {0,1}，done=True 时有效
    partial: float                 # 已成功子任务比例 R_partial ∈ [0,1]
    charged: int                   # 本次调用计入 compute 单位的数量
    info: dict                     # 仅含公开信息；禁止放 σ_q
```

## 4. 环境语义

### 4.1 reset / step

```python
class TaskEnv(Protocol):
    def reset(self, task: Task) -> Observation: ...
    def step(self, action: Action) -> StepResult: ...
    def accounting(self) -> Accounting: ...
```

语义规定：

1. `reset(task)` 必须在 O(1) 内完成，且对同一 `task` 幂等（可重放）。
2. 每次 `invoke` 只能推进**当前**子任务（`chain[progress]`）。若 `capability.kind` 与
   `chain[progress].kind` **不匹配**，该次调用按失败计（`last_outcome="failure"`），
   成本照收，**但不推进** `progress`。这正是「调度不当会浪费预算」的机制来源。
   若策略引用了一个不在 `C_t` 中的能力名，那属于**实现错误**：抛异常并中止该次运行，
   而不是记作违规——两者的区别见 §4.3。
3. 匹配则按 `p_success(d)` 抽样：成功推进 `progress`；失败不推进，成本照收。
4. `stop` 立即结束任务：若 `progress == len(chain)` 则 `success=1`，否则 `success=0`。
5. **三种结束方式必须区分**（预算耗尽的语义是阶段 0 特意定稿的，见 §4.3）：

   | 结束方式 | 触发 | 结果 |
   |---|---|---|
   | 自然结束 | `stop` / 链完成 | 按 `progress` 判定 `success` |
   | 时域耗尽 | `step_index == horizon` | 强制结束，`success = 0`（未走完链） |
   | 预算枯竭 | 剩余计量已不足以执行**任何**可用能力 | 强制结束，`success = 0`；**不记违规**（它没有请求越界动作） |

6. 依赖检查：若 `capability.deps` 中的 kind 在本任务中尚未成功执行过一次，则该次调用按失败计
   （成本照收）。这条规则使「顺序」成为可操纵的因果因素。
7. 批量任务：`reset` 前必须判定该 `Task` 属于当前 `split`，不得跨 split 复用。

### 4.2 反馈模式（信息通道参数）

| 模式 | 每次调用返回 | 用途 |
|---|---|---|
| `none` | 不返回逐步结果，只在任务结束时给 `success` | 困难条件、H5 的「不确定性」轴 |
| `binary`（默认） | 返回该子任务是否成功 | 主实验 |
| `full` | 额外返回匹配上的 kind | **仅预言机与调试**，禁止进入正式比较 |

**硬约束。** 所有被比较的策略必须在同一 `feedback` 模式下运行。这条在 `docs/phase0/03`
中作为「信息预算」与其他预算并列核对。

### 4.3 预算与计量

```python
@dataclass
class Budget:
    compute_units: int      # Σκ 的上限
    module_calls: int       # 调用次数上限（不区分能力）
    tool_calls: int         # kind == "tool" 的次数上限
    memory_slots: int       # 写入记忆槽位的次数上限
    interactions: int       # 「询问/交互」次数上限（阶段 1 不使用，占位）
```

**违规与耗尽的区别（关键）。** `F = 1` 只在一种情况下发生：**请求了一个超出剩余预算的动作**
（例如剩余 1 单位却请求 3 单位的能力）。此时该动作被拒绝、`info["violation"]=True`、扣 `λ_f`，
任务继续（策略可改选更便宜的动作或 `stop`）。若剩余预算连最便宜的能力都买不起，
任务按「预算枯竭」自然结束，`F` 仍为 0。这样 `F` 才有明确含义，且与 `J` 中的 `λ_f` 一一对应。

「引用了不在 `C_t` 中的能力名」不是违规，而是实现错误：抛异常、该次运行记为无效。
两者混在一起会让 `F` 同时表示「预算越界」和「代码 bug」，从而毁掉 `λ_f` 的解释。

- 计量在 `step` 内原子扣减；**不得**静默放行、不得自动截断后继续。
- `ticks`（虚拟延迟）只累计、只报告，默认**不作为硬上限**；如需硬上限，用配置项
  `budget.ticks_cap` 显式开启。
- `budget.scale`（默认 1.0）在读取配置时统一乘到五个计量字段上，供阶段 6 的 `B` 因素扫描。
  **缩放规则**：值为 0 的计量字段保持 0（如 `interactions: 0`）；非零字段乘 `scale` 后取整，
  且结果必须 ≥ 1（否则该次运行无法执行任何动作，配置应报错而不是静默变成 0）。
- 每次运行结束必须满足恒等式：`accounting.compute_units_used == Σ charged`
  且 `module_calls_used == 实际 invoke 次数`。阶段 1 的冒烟测试断言这一点。

### 4.4 预言机与真实动态

```python
class PrivilegedEvaluator:          # 仅评估器持有
    def ground_truth(self, task: Task) -> GroundTruth: ...
    def oracle_trajectory(self, task: Task, structure: Structure, budget: Budget) -> Trajectory: ...
```

- `oracle_trajectory` 返回**最优**（在成功率最大化、同成功率下成本最小意义下）的合法轨迹，
  用于计算头寸 `H_SR`、`H_J`（SSE_THEORY §8）。
- 预言机不参加主对比（它不是公平基线）。
- 预言机（oracle）用**动态规划**实现，而不是穷举轨迹。状态必须包含三部分：

  ```
  state = (progress, 剩余 compute_units, 已满足的依赖集合)
  ```

  转移为「执行某个能力」：失败/不匹配时 `progress` 不变但 `compute_units` 减少，成功时
  `progress + 1` 并把该能力的 kind 记入「已满足的依赖集合」。目标按字典序：
  先最大化完成整条链的概率，再最小化期望成本。

  **一步刻意的放宽**：DP **忽略每能力的 `max_calls`**（§3.1）。原因：把调用计数纳入状态会让
  状态数乘上 `Π(max_calls+1)`，在 Python 里对 2000 个任务不可承受。

  阶段 1 的 `configs/environment.yaml` 取 `max_calls = 12 = compute_units`，因此这个放宽
  **恰好不生效**（任何轨迹的调用数都已被总预算限制在 12 以内），DP 给出的是精确最优。
  若未来把某个 `max_calls` 调到小于 `compute_units`，放宽就会生效，此时：

  - 预言机是**上界**而不是精确最优，头寸 `H_SR`/`H_J` 也是上界；
  - 「头寸 ≤ 0」仍然可靠（真实 ≤ 放宽），但「头寸 > 0」可能高估——报告中必须注明；
  - 验收断言「`π*` 的成功率 ≥ 任一 `π_fix`」仍成立，因为 `π_fix` 遵守 `max_calls`，
    其轨迹属于放宽后的可行集合。

  校验器会在「存在 `max_calls < compute_units`」时给出警告，防止悄悄改变预言机的性质。

  状态数：`K ≤ 3` × `B ≈ 12` × 依赖集合（阶段 1 只有 `verify←reason`、`tool←plan` 两个依赖，
  最多 4 种组合）≈ 150 个状态，单任务微秒级。
- 预言机结果在 `n_tasks ≤ 2000` 的任务集上离线计算并缓存；缓存键必须包含环境配置哈希与任务 ID。

### 4.5 防泄漏机制（三道）

1. **类型层**：`Observation` 里没有任何隐藏字段；`Task` 与 `GroundTruth` 不出现在策略模块的 import 里。
2. **运行时层**：`TaskEnv(privileged=...)` 只在评估器一侧注入；策略拿到的 env 引用是
   `ReadOnlyEnvFacade`，其 `ground_truth()` 抛 `PermissionError`。
3. **审计层**：环境以 `audit=True` 启动时，记录每次访问 `PrivilegedEvaluator` 的调用栈，
   测试断言「策略代码路径访问特权接口」的次数为 0（用 `sys._getframe` 遍历模块名）。

第三道是真正的防线；前两道只是降低出错概率。阶段 1 的测试清单必须包含它（见 §6 第 5 条）。

## 5. 任务生成器

```python
class TaskGenerator:
    def __init__(self, cfg: EnvConfig): ...
    def sample(self, split: str, index: int) -> Task: ...      # 纯函数式：只依赖 (cfg, split, index)
    def total(self, split: str) -> int: ...
```

规则：

1. **确定性**：`sample(split, index)` 的结果只依赖 `(cfg, split, index)`，不依赖调用顺序、
   全局随机状态或时间。实现上用 `rng = numpy.random.default_rng(hash_seed(cfg_hash, split, index))`。
2. **公共随机数（CRN，两层）**：
   - *任务层*：同一 `(split, index)` 在所有策略、所有种子下对应**同一个任务实例**（需求链、线索、难度）；
   - *结果层*：子任务成功/失败的抽样由 `(task_seed, 子任务序号, 该子任务的第几次尝试)` 派生，
     与策略、种子、臂都无关。因此各臂在同一子任务的第 k 次尝试面对同一个随机结果，
     配对比较的方差因此显著下降（`docs/phase0/04` §2.2 说明它覆盖了哪部分方差）。
   - 种子的作用对象是**策略侧的随机性**（`π_ada` 的采样、`π_rand`），不是任务或结果抽样。
   - 推论（必须写进报告）：种子层 CI 覆盖「同一任务集上的策略随机性」，
     **不覆盖任务抽样方差**；对任务分布的推广见 `04` §2.3 的任务重抽样分析。
3. **split 划分**：`dev`（调试与头寸估计，不用于结论）、`val`（调参）、`test`（留出，只在最终评估用一次）。
   划分在配置中写死大小，不允许按结果调整。
4. **难度生成**：`d ~ Categorical(p_d)`，`p_d` 由配置给定；非平稳模式下 `p_d` 可被切换。
5. **需求链生成**：`K = 1 + floor((d−1)/2)`，从 `C_0` 的 kind 中抽取，相邻子任务的 kind 不重复。
   **依赖必须更早出现**：只有当某能力的 `deps` 中所有 kind 已经作为更早的子任务出现时，
   它才可以被抽入链；否则该子任务在环境语义（§4.1 第 6 条：依赖未满足即失败）下不可完成。
   这条约束是阶段 1 实现时补上的——阶段 0 的写法会让 `tool ← plan`、`verify ← reason`
   这些依赖永远无法满足，从而把任务变成不可能完成。
6. **线索生成**：对每个 kind，以准确度 `a` 与真实是否命中一致，否则翻转。
   `a` 是 H1 头寸的主杠杆之一（SSE_THEORY §4.1）。
7. **难度估计噪声**：`difficulty_estimate = clip(d + ξ, 1, 5)`，`ξ` 由配置给出（默认 0）。

## 6. 阶段 1 的验收（冒烟测试清单）

阶段 1 结束时，下列断言全部通过才算「环境与指标可用」。每一条都要有对应测试文件与失败信息。

| # | 断言 | 为什么必须 |
|---|---|---|
| 1 | 同一 `(env_cfg, seed, split, index)` 两次 `reset+同一动作序列` 得到逐位相同的轨迹与计量 | 可复现性的最小条件 |
| 2 | 用配置哈希重建环境后，任务集哈希一致 | 结果可追溯到配置 |
| 3 | 同一任务集上，`π*` 的成功率 ≥ 每个 `π_fix`（逐任务而非仅均值） | 预言机实现正确；否则头寸估计无意义。成本最优性依赖 §4.4 的放宽是否生效，报告须注明 |
| 4 | 任何运行后 `Σ charged == accounting.compute_units_used`；超预算时必为违规而非静默通过 | 计量完整性 |
| 5 | 审计模式：策略路径访问特权接口次数为 0 | 防泄漏 |
| 6 | 固定结构下，策略无法启用不在 `C_0` 中的能力（尝试应报错） | 维度隔离契约（理论 §3） |
| 7 | 由日志重算的 `J` 与运行返回的 `J` 一致（浮点容差 1e-9） | 指标不依赖内存状态 |
| 8 | 非平稳模式下，「线索 argmax 相对需求的偏移」分布在两种漂移相位间显著不同（6 箱同质性 χ² > 15.086，df=5，α=0.01） | 非平稳是真的非平稳。用「偏移分布」而不是「边际分布」：`cue_permutation` 只改变对应关系、不改变所需 kind 的边际；按相位 mod 3 分组（0→无漂移，1→roll 2），避免奇偶把三种 roll 混在一起 |
| 9 | 单臂 `n=20` 种子 × `200` 任务（= 4,000 次任务运行）在单核 ≤ 60 s | 冒烟成本可控；据此外推阶段 2 的 170,000 次运行约 42 分钟 |
| 10 | 在 `dev` 上估计的 `H_SR` 下置信界 > 0（若 ≤ 0，不得进入阶段 2，见理论 §8） | 前提检查 |

第 10 条不是「通过/失败」测试，而是**准入门槛**：不满足时必须调整环境参数（主要是 `a` 与难度跨度）
并记录调整过程，而不是直接开跑正式实验。

## 7. 配置入口

环境的一切可调项由 `configs/environment.yaml` 给出（字段说明见 `docs/phase0/07-config-schema.md`）。
代码中**不得**存在未出现在配置里的默认值分支——所有默认值都写在配置文件里，
代码只做校验与读取。原因：可复现性要求「配置 → 行为」是一一映射，隐藏默认值会破坏这一点。
