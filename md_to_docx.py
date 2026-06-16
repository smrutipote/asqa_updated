#!/usr/bin/env python3
"""Convert trial_report.md to trial_report.docx preserving all content & structure."""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


SRC = Path("/Users/akshaysmruti/Downloads/asqa/trial_report.md")
DST = Path("/Users/akshaysmruti/Downloads/asqa/trial_report.docx")


def set_cell_shading(cell, color_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color_hex)
    tc_pr.append(shd)


INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))"
)


def add_runs_with_inline(paragraph, text, base_bold=False, base_italic=False, mono=False):
    """Parse inline markdown (bold/italic/code/link) and add runs to paragraph."""
    if text is None:
        return
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos:m.start()])
            run.bold = base_bold
            run.italic = base_italic
            if mono:
                run.font.name = "Consolas"
                run.font.size = Pt(9)
        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
            run.italic = base_italic
        elif token.startswith("*") and token.endswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
            run.bold = base_bold
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            run.bold = base_bold
        elif token.startswith("["):
            link_m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if link_m:
                run = paragraph.add_run(link_m.group(1))
                run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
                run.font.underline = True
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        run.bold = base_bold
        run.italic = base_italic
        if mono:
            run.font.name = "Consolas"
            run.font.size = Pt(9)


def split_table_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_table_separator(line):
    s = line.strip()
    if not s.startswith("|"):
        return False
    cells = split_table_row(s)
    if not cells:
        return False
    for c in cells:
        if not re.match(r"^:?-{2,}:?$", c.strip()):
            return False
    return True


def add_horizontal_rule(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "808080")
    pBdr.append(bottom)
    pPr.append(pBdr)


def main():
    text = SRC.read_text(encoding="utf-8")
    lines = text.split("\n")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    for section in doc.sections:
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Skip empty lines
        if stripped == "":
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped):
            add_horizontal_rule(doc)
            i += 1
            continue

        # Headings
        if stripped.startswith("#"):
            m = re.match(r"^(#+)\s+(.*)$", stripped)
            if m:
                level = min(len(m.group(1)), 4)
                heading_text = m.group(2).strip()
                p = doc.add_heading(level=level)
                add_runs_with_inline(p, heading_text)
                i += 1
                continue

        # Fenced code blocks
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1  # consume closing ```
            for cl in code_lines:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.2)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                run = p.add_run(cl if cl else " ")
                run.font.name = "Consolas"
                run.font.size = Pt(9)
            # spacer
            doc.add_paragraph()
            continue

        # Tables
        if stripped.startswith("|") and i + 1 < n and is_table_separator(lines[i + 1]):
            header = split_table_row(lines[i])
            i += 2  # skip header + separator
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(split_table_row(lines[i]))
                i += 1
            ncols = len(header)
            table = doc.add_table(rows=1 + len(rows), cols=ncols)
            table.style = "Light Grid Accent 1"
            table.autofit = True
            # header row
            hdr_cells = table.rows[0].cells
            for j, h in enumerate(header):
                if j >= ncols:
                    break
                cell = hdr_cells[j]
                cell.text = ""
                p = cell.paragraphs[0]
                add_runs_with_inline(p, h, base_bold=True)
                set_cell_shading(cell, "D9E2F3")
            # data rows
            for r_idx, row in enumerate(rows, start=1):
                cells = table.rows[r_idx].cells
                for j in range(ncols):
                    cell = cells[j]
                    cell.text = ""
                    p = cell.paragraphs[0]
                    val = row[j] if j < len(row) else ""
                    add_runs_with_inline(p, val)
            doc.add_paragraph()  # spacer
            continue

        # Blockquote
        if stripped.startswith(">"):
            quote_lines = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            quote_text = "\n".join(quote_lines)
            for ql in quote_text.split("\n"):
                if ql.strip() == "":
                    continue
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.3)
                pPr = p._p.get_or_add_pPr()
                pBdr = OxmlElement("w:pBdr")
                left = OxmlElement("w:left")
                left.set(qn("w:val"), "single")
                left.set(qn("w:sz"), "12")
                left.set(qn("w:space"), "4")
                left.set(qn("w:color"), "808080")
                pBdr.append(left)
                pPr.append(pBdr)
                add_runs_with_inline(p, ql.strip(), base_italic=False)
            continue

        # Unordered list
        if re.match(r"^[\-\*]\s+", stripped):
            list_lines = []
            while i < n and re.match(r"^\s*[\-\*]\s+", lines[i]):
                m = re.match(r"^(\s*)[\-\*]\s+(.*)$", lines[i])
                indent_spaces = len(m.group(1))
                content = m.group(2)
                # gather continuation lines (indented under bullet)
                i += 1
                while i < n and lines[i].strip() != "" and not re.match(r"^\s*[\-\*#>|]", lines[i]) and not re.match(r"^\s*\d+\.\s", lines[i]) and not lines[i].strip().startswith("```"):
                    content += " " + lines[i].strip()
                    i += 1
                list_lines.append((indent_spaces, content))
            for indent_spaces, content in list_lines:
                level = indent_spaces // 2
                p = doc.add_paragraph(style="List Bullet")
                if level > 0:
                    p.paragraph_format.left_indent = Inches(0.25 * (level + 1))
                add_runs_with_inline(p, content)
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                m = re.match(r"^\s*\d+\.\s+(.*)$", lines[i])
                content = m.group(1)
                i += 1
                while i < n and lines[i].strip() != "" and not re.match(r"^\s*[\-\*#>|]", lines[i]) and not re.match(r"^\s*\d+\.\s", lines[i]) and not lines[i].strip().startswith("```"):
                    content += " " + lines[i].strip()
                    i += 1
                p = doc.add_paragraph(style="List Number")
                add_runs_with_inline(p, content)
            continue

        # Regular paragraph — accumulate consecutive non-blank, non-special lines
        para_lines = [stripped]
        i += 1
        while i < n:
            ln = lines[i]
            s = ln.strip()
            if s == "":
                break
            if s.startswith("#") or s.startswith("```") or s.startswith(">") or s.startswith("|") or re.match(r"^-{3,}$", s) or re.match(r"^[\-\*]\s+", s) or re.match(r"^\d+\.\s+", s):
                break
            para_lines.append(s)
            i += 1
        paragraph_text = " ".join(para_lines)
        p = doc.add_paragraph()
        add_runs_with_inline(p, paragraph_text)

    doc.save(DST)
    print(f"Wrote {DST}")


if __name__ == "__main__":
    main()
