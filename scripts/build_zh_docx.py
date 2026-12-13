#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 docs/arxiv/paper-zh.md 转成 Word（docs/arxiv/SSE-paper-zh.docx）。"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "arxiv" / "paper-zh.md"
OUT = ROOT / "docs" / "arxiv" / "SSE-paper-zh.docx"
FIG1 = ROOT / "docs" / "figures" / "h2-delta.png"
FIG2 = ROOT / "docs" / "figures" / "h5-delta.png"
CJK = "Microsoft YaHei"


def set_cjk(run):
    run.font.name = CJK
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), CJK)


def add_inline(par, text: str) -> None:
    text = text.replace("\\", "")
    for tok in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = par.add_run(tok[2:-2]); run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = par.add_run(tok[1:-1]); run.font.name = "Consolas"; run.font.size = Pt(9.5)
        else:
            run = par.add_run(tok)
        set_cjk(run)


def fit_table(table, width_cm: float = 16.6) -> None:
    table.autofit = True
    tblPr = table._tbl.tblPr
    tblW = OxmlElement("w:tblW"); tblW.set(qn("w:type"), "pct"); tblW.set(qn("w:w"), "5000")
    tblPr.append(tblW)
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "autofit")
    tblPr.append(layout)
    w = Cm(width_cm / max(1, len(table.columns)))
    for col in table.columns:
        col.width = w
    for row in table.rows:
        for cell in row.cells:
            cell.width = w


def main() -> int:
    lines = MD.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = CJK
    style.font.size = Pt(10.5)
    style.paragraph_format.space_after = Pt(4)
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.2)
    section.top_margin = section.bottom_margin = Cm(2.2)

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                ncol = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=ncol)
                table.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci in range(ncol):
                        cell = table.cell(ri, ci)
                        cell.text = ""
                        par = cell.paragraphs[0]
                        add_inline(par, row[ci] if ci < len(row) else "")
                        for run in par.runs:
                            run.font.size = Pt(8.5)
                            if ri == 0:
                                run.bold = True
                fit_table(table)
                doc.add_paragraph()
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=0)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("> "):
            par = doc.add_paragraph(style="Intense Quote")
            add_inline(par, line[2:])
        elif line.startswith("- "):
            par = doc.add_paragraph(style="List Bullet")
            add_inline(par, line[2:])
        elif re.match(r"^\d+\. ", line):
            par = doc.add_paragraph(style="List Number")
            add_inline(par, re.sub(r"^\d+\. ", "", line))
        elif line.strip() == "---":
            pass
        else:
            par = doc.add_paragraph()
            add_inline(par, line)
            if line.startswith("**图 1**"):
                doc.add_picture(str(FIG1), width=Cm(15.0))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif line.startswith("**图 2**"):
                doc.add_picture(str(FIG2), width=Cm(15.0))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        i += 1

    doc.save(OUT)
    print("saved", OUT, "paragraphs", len(doc.paragraphs), "tables", len(doc.tables))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
