#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""打包送审材料：dist/SSE-paper-v1.0/ + zip。"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "SSE-paper-v1.0"
if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "figures").mkdir(parents=True)

copies = {
    "docs/SSE-paper-draft-v4.docx": "SSE-paper-v1.0.docx",
    "docs/paper.md": "paper.md",
    "docs/paper-freeze.md": "paper-freeze.md",
    "docs/results-index.md": "results-index.md",
    "docs/references.md": "references.md",
    "docs/figures/h2-delta.svg": "figures/h2-delta.svg",
    "docs/figures/h2-delta.png": "figures/h2-delta.png",
    "docs/figures/h5-delta.svg": "figures/h5-delta.svg",
    "docs/figures/h5-delta.png": "figures/h5-delta.png",
}
for src, dst in copies.items():
    shutil.copyfile(ROOT / src, OUT / dst)

NOTE = """# 给审稿人的一页说明 · SSE 论文 v1.0

## 这篇论文在做什么

把「结构（Structure）—调度（Scheduling）—演化（Evolution）」框架拆成四个可分别检验的问题：
能力与利用是否可分离、调度是否有价值、反馈能否改变未来决策、三者是否产生超加性协同；
在一个确定性的合成环境中，用预注册、留出划分、效应门槛与等价性判定逐项检验。
**不声称 SSE 已被整体验证。**

## 三条主要贡献

1. **一个可复现的合成实验台与协议**：确定性重放、预算计量、指标复算、隐藏信息审计、
   预注册与一次性划分、四类判定（支持 / 未支持 / 无定论 / 无效）。
2. **三条经验结论**：
   - 调度具有独立价值（ΔJ +0.0987 vs 固定管线；+0.0383 vs 资源感知基线）；
   - 该价值**依赖观测有效性**：难度平移下不变（交互 −0.0014），cue 语义漂移下反转（−0.1242），
     静态质量下降时由 +0.1645 单调降到 −0.0880（趋势 +0.1262），且被预算放大（交互 +0.0504）；
   - 能力可及 ≠ 被利用：能力扩展使相关任务从 0% 变为可完成，但利用率约 20%，
     瓶颈在调用时机/kind 识别（诊断见 §7、§6.5）。
3. **一组负结果与方法学教训**：三阶协同未达门槛（test7/test9）；五种反馈机制均未显示净收益
   （E 线按预注册关闭）；以及「执行≠利用、名称≠构念、运行≠可识别、显著≠有价值、
   失败需分类、一次性划分前需过基准门」六条原则及其在本项目中的可审计证据。

## 证据清单（详见论文 §5–§9 与 `results-index.md`）

| 命题 | 判定 | 关键数字 |
|---|---|---|
| H1 调度价值 | 支持 | +0.0987 / +0.0383 |
| H2 非平稳下增益更大 | 未支持 | −0.0014（α 相移）/ −0.1242（cue 漂移） |
| 观测有效性 | 支持 | 趋势 +0.1262；+0.1645 → −0.0880 |
| 预算调节 | 支持 | 交互 +0.0504；观测效应 0.117 → 0.167 |
| H4 能力扩展 | 条件性支持 | +0.1986；利用率约 20% |
| H3 协同 | 未支持 | test7/test9 均未达门槛 |
| E 演化 | 未支持（关闭） | test13 C−B −0.0065 |
| H5-C 能力数量 | 无定论 | 基准门未满足（设计诊断，§6.5/§10.8） |

## 边界（请优先据此评估外推）

- 合成环境（离散能力、虚拟成本），不可外推到真实 LLM/Agent 系统；
- 单一策略类（线性 softmax）、单一初始 θ、有限的漂移幅度与观测档位；
- H5-C 未获有效检验；H6 与真实系统未做；
- 所有结论限定于预注册预算与相应任务划分。

## 复现（仓库根目录）

```powershell
$env:PYTHONIOENCODING='utf-8'
python -m unittest discover -s tests -v          # 86 项测试
python scripts/verify_paper_numbers.py            # 88 项数字对账，预期 failures 0
python scripts/phase0/validate_configs.py         # 配置校验
```

## 材料清单

| 文件 | 说明 |
|---|---|
| `SSE-paper-v1.0.docx` | 正文（24 表、图 1/2、附录 A/B/C） |
| `paper.md` | 同一正文的 Markdown 版（便于 diff 与对账） |
| `paper-freeze.md` | 冻结记录：范围、证据清单、冻结后不做的事、人工审阅确认 |
| `results-index.md` | 15 项实验的唯一结果索引（效应量、CI、n、门槛、判定、证据等级） |
| `references.md` | 20 条参考文献（3 条卷期已在线核对） |
| `figures/` | 图 1（动态漂移）、图 2（静态质量），SVG + PNG |
| `checksums.txt` | 上述文件的 SHA-256 |
"""
(OUT / "README-给审稿人.md").write_text(NOTE, encoding="utf-8")

lines = []
for f in sorted(OUT.rglob("*")):
    if f.is_file():
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        lines.append(f"{h}  {f.relative_to(OUT).as_posix()}")
(OUT / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

zip_path = ROOT / "dist" / "SSE-paper-v1.0"
shutil.make_archive(str(zip_path), "zip", root_dir=ROOT / "dist", base_dir="SSE-paper-v1.0")
print("packaged:", zip_path.with_suffix(".zip"))
for f in sorted(OUT.rglob("*")):
    if f.is_file():
        print(f"  {f.relative_to(OUT).as_posix():40s} {f.stat().st_size:>8d}")
