#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 docs/paper.md 转成 Word 初稿（docs/SSE-paper-draft.docx）。

支持：#/##/### 标题、表格、项目符号、编号列表、引用、代码块、行内 **粗体** 与 `代码`。
图 1 用 Pillow 重绘为 PNG 后嵌入。
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "paper.md"
OUT = ROOT / "docs" / "SSE-paper-draft-v4.docx"
FIG = ROOT / "docs" / "figures" / "h2-delta.png"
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


def fit_table(table, content_width_cm: float = 16.6) -> None:
    """把表宽限制在正文宽度内，并按列数均分。"""
    from docx.oxml import OxmlElement

    table.autofit = True
    tbl = table._tbl
    tblPr = tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:type"), "pct")
    tblW.set(qn("w:w"), "5000")
    tblPr.append(tblW)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "autofit")
    tblPr.append(layout)
    ncol = len(table.columns)
    width = Cm(content_width_cm / ncol)
    for col in table.columns:
        col.width = width
    for row in table.rows:
        for cell in row.cells:
            cell.width = width


def add_inline(par, text: str) -> None:
    text = text.replace("\\", "")
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = par.add_run(tok[2:-2]); run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = par.add_run(tok[1:-1]); run.font.name = "Consolas"; run.font.size = Pt(9.5)
        else:
            run = par.add_run(tok)
        set_cjk(run)


def make_figure() -> None:
    groups = [("stationary", 0.2009, 0.2992, "+0.0983"),
              ("cue drift", 0.2009, 0.1750, "-0.0260")]
    W, H = 900, 520
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    left, right, bottom, top = 110, 40, 430, 70
    ymin, ymax = 0.15, 0.32
    scale = (bottom - top) / (ymax - ymin)
    y = lambda v: bottom - (v - ymin) * scale
    for v in (0.15, 0.20, 0.25, 0.30):
        d.line([(left, y(v)), (W - right, y(v))], fill=(170, 170, 170))
        d.text((left - 60, y(v) - 10), f"{v:.2f}", font=font, fill=(60, 60, 60))
    d.text((20, top - 40), "mean J", font=font, fill=(60, 60, 60))
    bw = 80
    for (name, fix, ada, delta), cx in zip(groups, (300, 640)):
        d.rectangle([cx - bw - 6, y(fix), cx - 6, bottom], fill=(154, 167, 180))
        d.rectangle([cx + 6, y(ada), cx + bw + 6, bottom], fill=(47, 111, 159))
        d.text((cx - bw - 6, y(fix) - 28), f"{fix:.3f}", font=font, fill=(40, 40, 40))
        d.text((cx + 6, y(ada) - 28), f"{ada:.3f}", font=font, fill=(40, 40, 40))
        d.text((cx - 45, bottom + 12), name, font=font, fill=(40, 40, 40))
        col = (26, 127, 55) if delta.startswith("+") else (180, 35, 24)
        d.text((cx - 45, bottom + 40), f"delta = {delta}", font=font, fill=col)
    d.text((left, 20), "Fixed pipeline vs adaptive scheduling (test12, 44 seeds)",
           font=font, fill=(30, 30, 30))
    img.save(FIG)


def make_figure2() -> None:
    groups = [("acc=0.90", 0.1645), ("acc=0.70", 0.0146), ("acc=0.55", -0.0880)]
    W, H = 900, 480
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    left, right, top, bottom = 110, 40, 70, 380
    vmin, vmax = -0.12, 0.20
    scale = (bottom - top) / (vmax - vmin)
    y = lambda v: bottom - (v - vmin) * scale
    zero = y(0.0)
    for v in (-0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20):
        d.line([(left, y(v)), (W - right, y(v))], fill=(220, 220, 220))
        d.text((left - 60, y(v) - 10), f"{v:+.2f}", font=font, fill=(60, 60, 60))
    d.line([(left, zero), (W - right, zero)], fill=(80, 80, 80))
    bw = 110
    for i, (name, v) in enumerate(groups):
        cx = 280 + i * 190
        color = (26, 127, 55) if v >= 0 else (180, 35, 24)
        y0, y1 = (zero, y(v)) if v >= 0 else (y(v), zero)
        d.rectangle([cx - bw // 2, min(y0, y1), cx + bw // 2, max(y0, y1)], fill=color)
        d.text((cx - 40, min(y0, y1) - 30), f"{v:+.4f}", font=font, fill=(40, 40, 40))
        d.text((cx - 40, bottom + 14), name, font=font, fill=(40, 40, 40))
    d.text((left, 22), "ΔJ by static cue accuracy (test14, 24 seeds)", font=font, fill=(30, 30, 30))
    d.text((left, bottom + 50), "fixed pipeline constant at 0.2177", font=font, fill=(110, 110, 110))
    img.save(FIG2)


def main() -> int:
    make_figure()
    make_figure2()
    lines = MD.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = CJK
    style.font.size = Pt(10.5)
    style.paragraph_format.space_after = Pt(4)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.2)
    section.top_margin = section.bottom_margin = Cm(2.2)

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            for b in buf:
                par = doc.add_paragraph()
                run = par.add_run(b); run.font.name = "Consolas"; run.font.size = Pt(8.5)
                par.paragraph_format.space_after = Pt(0)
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
                        if ri == 0:
                            cell._tc.get_or_add_tcPr()
                fit_table(table)
                doc.add_paragraph()
            continue
        if line.startswith("# "):
            title = line[2:].strip()
            if "：" in title:
                main, sub = title.split("：", 1)
                doc.add_heading(main.strip(), level=0)
                par = doc.add_paragraph()
                run = par.add_run("——" + sub.strip())
                run.italic = True
                set_cjk(run)
            else:
                doc.add_heading(title, level=0)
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
                doc.add_picture(str(FIG), width=Cm(15.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif line.startswith("**图 2**"):
                doc.add_picture(str(FIG2), width=Cm(15.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        i += 1

    doc.save(OUT)
    print("saved", OUT, "paragraphs", len(doc.paragraphs), "tables", len(doc.tables))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
