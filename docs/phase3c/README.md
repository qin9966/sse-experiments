# 阶段 3c：可观测性 × 在线更新（机制检验）

> 状态：**已冻结并一次性运行 `test4`**（2026-10-22）。报告：
> [`reports/phase3c-confirmatory.md`](../../reports/phase3c-confirmatory.md)。
> 动机：阶段 3b 反馈 §六建议「先检验机制，再进入阶段 4」。

## 设计一句话

在 `cue_permutation`/40 漂移下，比较「完整观测」与「遮蔽 cues」两种条件下
`(online − frozen)` 的增益，主检验是二者的交互（预注册方向：遮蔽后收益更大）。

## 关键结果

| 条件 | online − frozen |
|---|---|
| 完整观测 | +0.0214 [+0.0172, +0.0257] |
| 遮蔽 cues | +0.0090 [+0.0064, +0.0116] |

交互 = **−0.0124 [−0.0169, −0.0079]**，p ≈ 1e-4：方向与机制假说相反、幅值 < δ_min → **无定论**。
解释：在线增益主要来自对信息性特征（cue）的权重学习；信息不足时，反馈能教的东西也更少。

## 产物

- `scripts/phase3c_run.py`（pilot 与确认性共用；**每个种子重置 θ**）
- `results/phase3c-pilot/pilot.json`、`results/phase3c/20261024T055958Z/`
- 冻结前的一次无效操纵（遮蔽 `difficulty_estimate`）记录在预注册 `freeze_note` 中
