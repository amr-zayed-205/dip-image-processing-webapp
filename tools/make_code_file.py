"""Build the printable "code file" for the university submission: every source file
in one document, white background, monospace, with a heading per file.

    python tools/make_code_file.py

Writes deliverables/DIP_Project_Code.pdf and deliverables/DIP_Project_Code.docx.
"""

import textwrap
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas as pdfcanvas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"

FILES = [
    "README.md",
    "requirements.txt",
    "app.py",
    "image_processing/__init__.py",
    "image_processing/utils.py",
    "image_processing/point_ops.py",
    "image_processing/spatial_filters.py",
    "image_processing/frequency_filters.py",
    "image_processing/segmentation.py",
    "image_processing/noise.py",
    "image_processing/operations.py",
    "templates/index.html",
    "static/style.css",
    "static/app.js",
    "tools/check_algorithms.py",
    "tools/verify_app.py",
]

TITLE = "Digital Image Processing - Course Project"
SUBTITLE = "Image Processing Web Application"
AUTHOR = "Amr Zayed"
DATE_LINE = "Last lab: Saturday 26 December 2026"

PAGE_W, PAGE_H = A4
MARGIN = 16 * mm
FONT = "Courier"
SIZE = 7.6
LEADING = 9.3
MAX_CHARS = int((PAGE_W - 2 * MARGIN) / stringWidth("M", FONT, SIZE)) - 1
DOCX_CHARS = 100  # Consolas 8pt in a 7.07in column fits a few characters less than the PDF


def read(path):
    """Read one source file, with tabs turned into spaces."""
    return (ROOT / path).read_text(encoding="utf-8").replace("\t", "    ").rstrip("\n")


def line_count(text):
    return text.count("\n") + 1


def wrapped_lines(text, max_chars=MAX_CHARS):
    """Hard-wrap long lines so nothing runs off the page."""
    out = []
    for line in text.split("\n"):
        if len(line) <= max_chars:
            out.append(line)
            continue
        out.extend(textwrap.wrap(line, max_chars, subsequent_indent="        ",
                                 break_long_words=True, break_on_hyphens=False,
                                 replace_whitespace=False))
    return out


def build_pdf(path):
    state = {"page": 0}

    def footer(canv):
        state["page"] += 1
        canv.saveState()
        canv.setFont("Helvetica", 7.5)
        canv.setFillColorRGB(0.35, 0.35, 0.35)
        canv.drawString(MARGIN, 8 * mm, "%s - source code" % SUBTITLE)
        canv.drawRightString(PAGE_W - MARGIN, 8 * mm, "page %d" % state["page"])
        canv.restoreState()

    c = pdfcanvas.Canvas(str(path), pagesize=A4)
    c.setTitle("%s - source code" % SUBTITLE)
    c.setAuthor(AUTHOR)

    # ---- cover page ----
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(MARGIN, PAGE_H - 70 * mm, TITLE)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(MARGIN, PAGE_H - 80 * mm, SUBTITLE)
    c.setFont("Helvetica", 12)
    c.drawString(MARGIN, PAGE_H - 92 * mm, "Complete source code")
    c.setFont("Helvetica", 11)
    c.drawString(MARGIN, PAGE_H - 112 * mm, "Student: %s" % AUTHOR)
    c.drawString(MARGIN, PAGE_H - 119 * mm, DATE_LINE)

    y = PAGE_H - 140 * mm
    c.setFont("Helvetica-Bold", 11)
    c.drawString(MARGIN, y, "Files in this document")
    y -= 7 * mm
    c.setFont(FONT, 9)
    total = 0
    for index, name in enumerate(FILES, start=1):
        count = line_count(read(name))
        total += count
        c.drawString(MARGIN, y, "%2d. %-38s %4d lines" % (index, name, count))
        y -= 5.2 * mm
    y -= 4 * mm
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(MARGIN, y, "Total: %d files, %d lines of code." % (len(FILES), total))
    footer(c)
    c.showPage()

    # ---- one section per file ----
    for index, name in enumerate(FILES, start=1):
        footer(c)
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(MARGIN, PAGE_H - MARGIN - 4, "%d.  %s" % (index, name))
        c.setStrokeColor(HexColor("#999999"))
        c.setLineWidth(0.6)
        c.line(MARGIN, PAGE_H - MARGIN - 8, PAGE_W - MARGIN, PAGE_H - MARGIN - 8)

        y = PAGE_H - MARGIN - 20
        c.setFont(FONT, SIZE)
        for line in wrapped_lines(read(name)):
            if y < MARGIN + 12:
                c.showPage()
                footer(c)
                c.setFillColorRGB(0, 0, 0)
                c.setFont(FONT, SIZE)
                y = PAGE_H - MARGIN - 4
            c.drawString(MARGIN, y, line)
            y -= LEADING
        c.showPage()
    c.save()


def build_docx(path):
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    for attr in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, attr, Inches(0.6))

    normal = doc.styles["Normal"]
    normal.font.name = "Consolas"
    normal.font.size = Pt(7.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0

    def add(text, size=7.5, bold=False, italic=False, space_before=0, space_after=0, page_break=False):
        para = doc.add_paragraph()
        run = para.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
        run.font.name = "Consolas"
        para.paragraph_format.space_before = Pt(space_before)
        para.paragraph_format.space_after = Pt(space_after)
        if page_break:
            para.paragraph_format.page_break_before = True
        return para

    add(TITLE, size=20, bold=True, space_after=6)
    add(SUBTITLE, size=14, bold=True, space_after=18)
    add("Complete source code", size=11, space_after=2)
    add("Student: %s" % AUTHOR, size=11, space_after=2)
    add(DATE_LINE, size=11, space_after=18)
    add("Files in this document", size=10, bold=True, space_after=6)

    total = 0
    for index, name in enumerate(FILES, start=1):
        count = line_count(read(name))
        total += count
        add("%2d. %-38s %4d lines" % (index, name, count), size=9)
    add("Total: %d files, %d lines of code." % (len(FILES), total), size=9, italic=True, space_before=6)

    for index, name in enumerate(FILES, start=1):
        add("%d.  %s" % (index, name), size=12, bold=True, space_after=8, page_break=True)
        for line in wrapped_lines(read(name), DOCX_CHARS):
            add(line if line else " ", size=7.5)

    doc.save(str(path))


def main():
    OUT.mkdir(exist_ok=True)
    build_docx(OUT / "DIP_Project_Code.docx")
    print("wrote", OUT / "DIP_Project_Code.docx")
    build_pdf(OUT / "DIP_Project_Code.pdf")
    print("wrote", OUT / "DIP_Project_Code.pdf")


if __name__ == "__main__":
    main()
