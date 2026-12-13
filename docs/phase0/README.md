# 阶段 0 交付物索引

阶段 0 的目标是把 `../../SSE理论验证实验指导-中文.docx`（规范）
转化为可执行的接口、配置模式与判定规则，**不写实验代码、不产生实验数据**。

阅读顺序建议：

| 文档 | 内容 | 先读它的理由 |
|---|---|---|
| [`../../SSE_THEORY.md`](../../SSE_THEORY.md) | 形式化定义、对比量、假设映射、认识论护栏 | 其余文档的符号与判据都来自这里 |
| [`01-environment-interface.md`](01-environment-interface.md) | 最小合成环境接口、防泄漏机制、10 条验收断言 | 决定「能测什么」 |
| [`02-separation-experiment.md`](02-separation-experiment.md) | H1 的多臂比较、样本量、竞争解释的排除 | 阶段 2 的执行手册 |
| [`03-budget-alignment.md`](03-budget-alignment.md) | 预算向量、信息/调参/数据预算的对齐与检查清单 | 防止「多花资源买结论」 |
| [`04-metrics-statistics.md`](04-metrics-statistics.md) | 指标定义、统计模型、`δ_min`/`δ_eq`、四类判定 | 决定「怎么算数」 |
| [`05-open-questions.md`](05-open-questions.md) | 未决问题台账（3 条阻塞） | 决定「现在还不能做什么」 |
| [`06-file-manifest.md`](06-file-manifest.md) | 文件清单、阶段映射、完成标准 | 全景与开工条件 |
| [`07-config-schema.md`](07-config-schema.md) | 三份配置的字段约束 | 改配置前必读 |

配置与工具：

- [`../../configs/environment.yaml`](../../configs/environment.yaml)（**未校准**，禁止据此下结论）
- [`../../configs/baselines.yaml`](../../configs/baselines.yaml)
- [`../../configs/experiments.yaml`](../../configs/experiments.yaml)
- `scripts/phase0/validate_configs.py` —— 配置校验（需要 `C:\Python313` 的 PyYAML）
- `scripts/phase0/check_estimands.py` —— 对比量定义的「已知答案」检验（需要 numpy）
- `scripts/phase0/power_analysis.py` —— 样本量计算（纯标准库）
- `tests/test_phase0_contracts.py` —— 上述三项 + 文档链接可解析性的契约测试

一条命令跑完阶段 0 检查：

```powershell
C:\Python313\python.exe -m unittest discover -s tests -v
```

**当前状态。** 阶段 0 文档已就绪；`SSE_THEORY.md` §13 与 `05-open-questions.md` 列出
3 条阻塞项（信息通道等价、调参预算形式化、λ 扫描与多重比较），需在进入阶段 1 前定稿。

---

## 阶段 1 已开始（2026-10）

阶段 1 的实现、验收与报告不在本目录，见：

- 报告：[`../../reports/phase1-smoke.md`](../../reports/phase1-smoke.md)
- 实施记录与十条验收实测值：[`06-file-manifest.md`](06-file-manifest.md) §6
- 代码：`sse/`、`scripts/phase1_smoke.py`、`scripts/phase1_pilot.py`
- 结果：`results/phase1/`（`pilot-dev.json` 与冒烟归档）

阶段 0 的文档保持原样，作为阶段 1 的规格来源；实现中发现的规格缺陷
（需求链依赖先行、预言机 `max_calls` 放宽）已回写到 `01` §5 / §4.4 并记录在
`06` §6 的「实现期的设计决定」。
