#!/usr/bin/env python3
"""
Compile PBI Markdown papers into native OMML DOCX (0 warnings) and Word COM PDFs:
  - docs/WHITE_PAPER.md -> docs/WHITE_PAPER.docx + docs/WHITE_PAPER.pdf
  - docs/TECHNICAL_PAPER.md -> docs/TECHNICAL_PAPER.docx + docs/TECHNICAL_PAPER.pdf
  - docs/PBI_Architecture_and_Benchmarks.md -> .docx + .pdf
  - papers/academic_paper/pbi_academic_paper.md -> .docx (+ sync to 07_Prime_Base_Intelligence/publications/academic_paper/)
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor
import latex2mathml.converter
from lxml import etree

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent

NAVY = RGBColor(0x0D, 0x2B, 0x45)
SLATE = RGBColor(0x2F, 0x4F, 0x6F)
DARK_TEXT = RGBColor(0x1E, 0x24, 0x2B)
MUTED = RGBColor(0x55, 0x62, 0x70)

XSL_CANDIDATES = [
    Path(r"C:\Program Files\Microsoft Office\Office15\MML2OMML.XSL"),
    Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL"),
]


def find_xsl_transform() -> etree.XSLT:
    for p in XSL_CANDIDATES:
        if p.exists():
            return etree.XSLT(etree.parse(str(p)))
    for base in (Path(r"C:\Program Files\Microsoft Office"), Path(r"C:\Program Files (x86)\Microsoft Office")):
        if base.exists():
            for root_dir, _, files in os.walk(base):
                for fname in files:
                    if fname.upper() == "MML2OMML.XSL":
                        return etree.XSLT(etree.parse(str(Path(root_dir) / fname)))
    raise FileNotFoundError("MML2OMML.XSL not found.")


MML_TO_OMML = find_xsl_transform()
TOKEN_RE = re.compile(r"(\$\$.*?\$\$|\$[^$\n]+\$|\*\*.*?\*\*|`[^`\n]+`|\[[^\]]+\]\([^)]+\))")


def normalize_latex(latex: str) -> str:
    s = latex.strip()
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\\boldsymbol\{([^}]+)\}", r"\\mathbf{\1}", s)
    s = s.replace(r"\tfrac", r"\frac")
    s = s.replace(r"\Vert", r"\|")
    s = s.replace(r"\mathrm{clip}", r"\text{clip}")
    s = s.replace(r"\Box", r"\square")
    s = s.replace(r"\big(", "(").replace(r"\big)", ")")
    return s


def latex_to_omml(latex: str, warnings: List[str]) -> OxmlElement | None:
    try:
        mml = latex2mathml.converter.convert(normalize_latex(latex))
        omml_tree = MML_TO_OMML(etree.fromstring(mml.encode("utf-8")))
        return parse_xml(etree.tostring(omml_tree.getroot(), encoding="unicode"))
    except Exception as exc:
        warnings.append(f"{latex}: {exc}")
        return None


def add_inline(paragraph, text: str, warnings: List[str], size=10.0, color=DARK_TEXT, bold=False, italic=False) -> None:
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos:m.start()])
            r.font.size = Pt(size)
            r.font.color.rgb = color
            r.bold = bold
            r.italic = italic
        tok = m.group(0)
        if tok.startswith("$") and tok.endswith("$"):
            inner = tok[2:-2] if tok.startswith("$$") else tok[1:-1]
            omml = latex_to_omml(inner, warnings)
            if omml is not None:
                paragraph._p.append(omml)
            else:
                paragraph.add_run(inner).font.size = Pt(size)
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            if "$" in inner or "`" in inner or "[" in inner:
                add_inline(paragraph, inner, warnings, size, color, bold=True, italic=italic)
            else:
                r = paragraph.add_run(inner)
                r.font.size = Pt(size)
                r.font.color.rgb = color
                r.bold = True
                r.italic = italic
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(size - 1.0, 8.5))
            r.font.color.rgb = RGBColor(0x16, 0x3A, 0x5F)
            r.bold = bold
        elif tok.startswith("[") and "](" in tok:
            r = paragraph.add_run(tok[1:tok.index("](")])
            r.font.size = Pt(size)
            r.font.color.rgb = RGBColor(0x14, 0x5A, 0x9E)
            r.underline = True
            r.bold = bold
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.bold = bold
        r.italic = italic


def build_docx(md_path: Path, docx_path: Path, header_title: str) -> List[str]:
    md = md_path.read_text(encoding="utf-8")
    base_dir = md_path.parent
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.8)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.0)

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr.add_run(header_title)
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = MUTED

    warnings: List[str] = []
    lines = md.splitlines()
    i = 0
    in_code = False
    code_buf: List[str] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.2)
                r = p.add_run("\n".join(code_buf))
                r.font.name = "Consolas"
                r.font.size = Pt(8.3)
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            omml = latex_to_omml(stripped[2:-2], warnings)
            if omml is not None:
                oMathPara = OxmlElement("m:oMathPara")
                oMathPara.append(omml)
                p._p.append(oMathPara)
            i += 1
            continue
        if stripped == "$$":
            i += 1
            math_buf = []
            while i < len(lines) and lines[i].strip() != "$$":
                math_buf.append(lines[i].strip())
                i += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            omml = latex_to_omml(" ".join(math_buf), warnings)
            if omml is not None:
                oMathPara = OxmlElement("m:oMathPara")
                oMathPara.append(omml)
                p._p.append(oMathPara)
            i += 1
            continue
        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if img_m:
            img_path = (base_dir / img_m.group(2)).resolve()
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img_path), width=Inches(6.2))
                pc = doc.add_paragraph()
                pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rc = pc.add_run(img_m.group(1))
                rc.italic = True
                rc.font.size = Pt(8.8)
                rc.font.color.rgb = MUTED
            i += 1
            continue
        if stripped == "---":
            i += 1
            continue
        if stripped.startswith(">"):
            quote_text = stripped.lstrip(">").strip()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            add_inline(p, quote_text, warnings, size=9.6, color=SLATE, italic=True)
            i += 1
            continue
        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = []
            for idx, tl in enumerate(tbl_lines):
                s = tl.strip()
                s = s[1:] if s.startswith("|") else s
                s = s[:-1] if s.endswith("|") and not s.endswith(r"\|") else s
                cells, buf, in_math, in_tick, j = [], [], False, False, 0
                while j < len(s):
                    ch = s[j]
                    if ch == "\\" and j + 1 < len(s):
                        buf.extend((ch, s[j + 1]))
                        j += 2
                        continue
                    if ch == "$" and not in_tick:
                        in_math = not in_math
                    elif ch == "`" and not in_math:
                        in_tick = not in_tick
                    if ch == "|" and not in_math and not in_tick:
                        cells.append("".join(buf).strip())
                        buf = []
                    else:
                        buf.append(ch)
                    j += 1
                cells.append("".join(buf).strip())
                if idx == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                    continue
                rows.append(cells)
            if rows:
                ncols = max(len(r) for r in rows)
                t = doc.add_table(rows=len(rows), cols=ncols)
                t.style = "Table Grid"
                for ri, rdata in enumerate(rows):
                    for ci in range(ncols):
                        cell = t.rows[ri].cells[ci]
                        p = cell.paragraphs[0]
                        txt = rdata[ci] if ci < len(rdata) else ""
                        if ri == 0:
                            cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="0D2B45"/>'))
                            add_inline(p, txt, warnings, size=9.0, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)
                        else:
                            add_inline(p, txt, warnings, size=8.6)
            doc.add_paragraph()
            continue
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            add_inline(
                p,
                hm.group(2),
                warnings,
                size=16 if lvl == 1 else (12.5 if lvl == 2 else 10.8),
                color=NAVY if lvl <= 2 else SLATE,
                bold=True,
            )
            i += 1
            continue
        bm = re.match(r"^([-*]|\d+\.)\s+(.*)$", stripped)
        if bm:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.add_run("• " if bm.group(1) in ("-", "*") else f"{bm.group(1)} ").bold = True
            add_inline(p, bm.group(2), warnings, size=9.8)
            i += 1
            continue
        if not stripped:
            i += 1
            continue
        p = doc.add_paragraph()
        add_inline(p, stripped, warnings, size=10.0)
        i += 1

    doc.save(str(docx_path))
    print(f"[DOCX] {docx_path.relative_to(REPO_ROOT)} ({docx_path.stat().st_size:,} B) | Warnings: {len(warnings)}")
    return warnings


def export_pdfs(pairs: List[Tuple[Path, Path]]) -> None:
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        for docx_path, pdf_path in pairs:
            wdoc = None
            try:
                wdoc = word.Documents.Open(str(docx_path.resolve()))
                wdoc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
                print(f"[PDF]  {pdf_path.relative_to(REPO_ROOT)} ({pdf_path.stat().st_size:,} B)")
            finally:
                if wdoc is not None:
                    wdoc.Close(False)
    finally:
        word.Quit()


def main() -> int:
    targets = [
        (
            DOCS_DIR / "WHITE_PAPER.md",
            DOCS_DIR / "WHITE_PAPER.docx",
            DOCS_DIR / "WHITE_PAPER.pdf",
            "Prime-Base Intelligence (pbi) — Practitioner White Paper",
        ),
        (
            DOCS_DIR / "TECHNICAL_PAPER.md",
            DOCS_DIR / "TECHNICAL_PAPER.docx",
            DOCS_DIR / "TECHNICAL_PAPER.pdf",
            "Prime-Base Intelligence (pbi v1.0) — Full-Stack Technical Reference",
        ),
        (
            DOCS_DIR / "PBI_Architecture_and_Benchmarks.md",
            DOCS_DIR / "PBI_Architecture_and_Benchmarks.docx",
            DOCS_DIR / "PBI_Architecture_and_Benchmarks.pdf",
            "Prime-Base Intelligence (pbi) — Architecture & Benchmark Index",
        ),
        (
            REPO_ROOT / "papers" / "academic_paper" / "pbi_academic_paper.md",
            REPO_ROOT / "papers" / "academic_paper" / "pbi_academic_paper.docx",
            None,  # Academic PDF comes from LaTeX pdflatex
            "Prime-Base Intelligence — Academic Paper (Preprint DOCX)",
        ),
    ]

    all_warnings: List[Tuple[str, str]] = []
    pdf_pairs: List[Tuple[Path, Path]] = []

    for md_p, docx_p, pdf_p, hdr in targets:
        warns = build_docx(md_p, docx_p, hdr)
        for w in warns:
            all_warnings.append((md_p.name, w))
        if pdf_p is not None:
            pdf_pairs.append((docx_p, pdf_p))

    if all_warnings:
        for fname, w in all_warnings:
            print(f"  WARNING [{fname}]: {w}")
        return 1

    export_pdfs(pdf_pairs)

    acad_docx = REPO_ROOT / "papers" / "academic_paper" / "pbi_academic_paper.docx"
    staged_docx = Path(r"D:\Mohamed\Desktop\Output\07_Prime_Base_Intelligence\publications\academic_paper\pbi_academic_paper.docx")
    staged_docx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(acad_docx, staged_docx)
    print(f"[SYNC] Copied {acad_docx.name} -> {staged_docx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
