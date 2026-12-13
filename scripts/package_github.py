#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成可直接 push 到 GitHub 的干净目录 release/github/ 并打包。"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "github"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

# ---------- 1. 代码 / 配置 / 测试 / 报告 ----------
for d in ("sse", "scripts", "configs", "tests", "reports"):
    shutil.copytree(ROOT / d, OUT / d,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

# ---------- 2. 文档（排除 docx 与临时文件） ----------
docs_dst = OUT / "docs"
docs_dst.mkdir()
for item in (ROOT / "docs").rglob("*"):
    rel = str(item.relative_to(ROOT)).replace("\\", "/")
    if "docs/arxiv" in rel:
        continue
    name = item.name
    if name in {"paper.md", "paper-outline.md", "references.md", "paper-freeze.md"}:
        continue
    if name.startswith("paper-sections-"):
        continue
    if rel.startswith("docs/figures/"):
        continue
    if not item.is_file() or item.suffix == ".docx" or item.name.startswith("~$"):
        continue
    rel = item.relative_to(ROOT / "docs")
    dst = docs_dst / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(item, dst)

# ---------- 3. 结果：只保留 JSON（统计与对账所需） ----------
res_dst = OUT / "results"
for item in (ROOT / "results").rglob("*"):
    if not item.is_file() or item.suffix != ".json":
        continue
    rel = item.relative_to(ROOT / "results")
    dst = res_dst / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(item, dst)

# ---------- 4. 发布文件 ----------
shutil.copyfile(ROOT / "LICENSE", OUT / "LICENSE")
shutil.copyfile(ROOT / "CITATION.cff", OUT / "CITATION.cff")
shutil.copyfile(ROOT / "requirements.txt", OUT / "requirements.txt")
shutil.copyfile(ROOT / "README_EN.md", OUT / "README.md")
readme = OUT / "README.md"
_txt = readme.read_text(encoding="utf-8")
_parts = _txt.split("\n## ")
_head, _secs = _parts[0], ["## " + x for x in _parts[1:]]
_secs = [x for x in _secs if not x.startswith(("## Paper and data", "## Paper"))]
readme.write_text(
    _head.rstrip() + "\n\n" + "\n\n".join(s.rstrip() for s in _secs)
    + "\n\n## Paper\n\nThe manuscript is available as arXiv:XXXX.XXXXX. This repository contains "
    "code, configurations and archived results only; LaTeX sources and Word versions are "
    "distributed with the arXiv submission and are intentionally not duplicated here.\n",
    encoding="utf-8",
)

if (ROOT / "SSE_THEORY.md").exists():
    shutil.copyfile(ROOT / "SSE_THEORY.md", OUT / "SSE_THEORY.md")

# 清理死链：链接目标不在导出树中时，仅保留标签
import re as _re
for md in OUT.rglob("*.md"):
    orig = md.read_text(encoding="utf-8")
    txt = _re.sub(r"\[([^\]]+)\]\(([^)]+\.docx)\)", r"\1", orig)

    def _clean(md_file, text):
        def repl(m):
            label, target = m.group(1), m.group(2)
            if target.startswith(("http://", "https://", "#", "mailto:")):
                return m.group(0)
            path = (md_file.parent / target.split("#")[0]).resolve()
            return m.group(0) if path.exists() else label
        return _re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl, text)

    new = _clean(md, txt)
    if new != orig:
        md.write_text(new, encoding="utf-8")

(OUT / ".gitignore").write_text(
    "__pycache__/\n*.pyc\n.venv/\n.scratch/\ndist/\nrelease/\n~$*\n*.docx\nresults/**/runs*.csv\n",
    encoding="utf-8",
)

(OUT / "DATA.md").write_text(
    """# Data availability

This repository ships the **archived JSON results** needed to verify every number in the paper.
Large per-task logs (`runs*.csv`, ~61 MB) are **not** tracked by git; they are attached to the
GitHub Release `v1.0.0` (and mirrored on Zenodo if a DOI is minted).

## What is here

| Path | Content |
|---|---|
| `results/**/*.json` | per-experiment statistics, contrasts, power calculations, audit output |
| `results/paper-check.json` | output of the 88-item numerical audit |
| `reports/*.md` | confirmatory reports, including negative results |
| `docs/results-index.md` | the unique index of all 15 experiments (split, seeds, thresholds, verdicts) |

## What is not here

- `results/**/runs*.csv`: raw per-task logs. Download from the Release asset `runs-csv-v1.0.zip`.
- `docs/*.docx`, root `*.docx`: internal review documents, not part of the public release.

## Verification

```bash
python scripts/verify_paper_numbers.py   # expected: checked 88 values; failures 0
```

The audit recomputes every number in the paper from the archived JSON and exits non-zero on any
mismatch. It does not require the raw CSV logs.
""",
    encoding="utf-8",
)

ci = OUT / ".github" / "workflows"
ci.mkdir(parents=True)
(ci / "ci.yml").write_text(
    """name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: python -m unittest discover -s tests -v
      - run: python scripts/verify_paper_numbers.py
      - run: python scripts/phase0/validate_configs.py
""",
    encoding="utf-8",
)

# ---------- 6. 自检：在导出目录内跑测试与对账 ----------
print("--- self-check in exported tree ---")
for cmd in ([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            [sys.executable, "scripts/verify_paper_numbers.py"],
            [sys.executable, "scripts/phase0/validate_configs.py"]):
    r = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
    tail = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ""
    print(f"{'OK ' if r.returncode == 0 else 'FAIL'} {' '.join(cmd[1:])[:60]:60s} {tail[:70]}")

# ---------- 7. 打包 ----------
zip_path = ROOT / "release" / "sse-github-ready-v1.0.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.rglob("*")):
        if f.is_file() and "__pycache__" not in str(f):
            z.write(f, Path("sse-experiments") / f.relative_to(OUT))
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"exported tree: {size/1e6:.1f} MB, files {sum(1 for f in OUT.rglob('*') if f.is_file())}")
print("zip:", zip_path, f"{zip_path.stat().st_size/1e6:.1f} MB")
