"""Export REPORT.md to editable Word and PDF with embedded figures.

Requires python-docx, reportlab, matplotlib and Pillow. Does not run models.
Usage: python code/build_final_report.py [--out NEW_OR_EXISTING_EXPORT_FOLDER]
The Markdown report is authoritative; exports are rebuilt from it.
"""
import argparse
from html import escape
from pathlib import Path
import re
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image as PILImage
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/cleargrasp/"
NAVY = "19364F"
INLINE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`")


def url(target):
    return target if target.startswith(("https://", "http://")) else BASE_URL + quote(target, safe="/#")


def inline_parts(text):
    pos = 0
    for match in INLINE.finditer(text):
        if match.start() > pos:
            yield "plain", text[pos:match.start()], None
        if match[1]:
            yield "link", match[1], url(match[2])
        elif match[3]:
            yield "bold", match[3], None
        else:
            yield "code", match[4], None
        pos = match.end()
    if pos < len(text):
        yield "plain", text[pos:], None


def pdf_inline(text):
    pieces = []
    for kind, value, target in inline_parts(text):
        value = escape(value)
        if kind == "link":
            value = f'<link href="{escape(target, quote=True)}" color="#23618A">{value}</link>'
        elif kind == "bold":
            value = f"<b>{value}</b>"
        pieces.append(value)
    return "".join(pieces)


def word_inline(paragraph, text):
    for kind, value, target in inline_parts(text):
        if kind == "link":
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), paragraph.part.relate_to(target,
                     "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
            run, props = OxmlElement("w:r"), OxmlElement("w:rPr")
            colour = OxmlElement("w:color")
            colour.set(qn("w:val"), "23618A")
            props.append(colour)
            run.append(props)
            node = OxmlElement("w:t")
            node.text = value
            run.append(node)
            link.append(run)
            paragraph._p.append(link)
        else:
            run = paragraph.add_run(value)
            run.bold = kind == "bold"


def blocks(source):
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in row):
                    rows.append(row)
                i += 1
            yield "table", rows
            continue
        image = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image:
            yield "image", (image[1], image[2])
        elif line.startswith("#"):
            yield "heading", (len(line) - len(line.lstrip("#")), line.lstrip("# "))
        else:
            paragraph = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not lines[i + 1].startswith(("#", "|", "![")):
                i += 1
                paragraph.append(lines[i].strip())
            yield "paragraph", " ".join(paragraph)
        i += 1


def pipeline(path):
    fig, ax = plt.subplots(figsize=(11.4, 4.8))
    fig.patch.set_facecolor("white")
    ax.set(xlim=(-.25, 11.3), ylim=(-.3, 4.9))
    ax.axis("off")
    boxes = {
        "rgb": (0, 1.5, 1.8, 1, "RGB image", "#e6eef5"),
        "mask": (2.65, 2.7, 2.5, 1.05, "DINO + SAM 2.1\nBinary mask M", "#e4f2ed"),
        "prior": (2.65, .6, 2.5, 1.05, "DA3 Mono\nDense relative depth R", "#e6eef5"),
        "sensor": (5.8, 4, 2.5, .7, "Raw sensor depth S", "#fff0da"),
        "select": (5.8, 2.7, 2.5, 1.05, "Retain valid readings\noutside mask M", "#e4f2ed"),
        "ground": (5.8, .6, 2.5, 1.05, "Grounding\nGlobal fit OR AnchorD", "#e6eef5"),
        "output": (9.05, .6, 2.1, 1.05, "Metric depth\nOutput rule below", "#e6eef5"),
    }
    for x, y, w, h, label, fill in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", lw=1.2, edgecolor="#527086", facecolor=fill))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=10, color="#19364f")
    for start, end in (((1.8, 2.25), (2.65, 3.2)), ((1.8, 1.75), (2.65, 1.13)),
                       ((5.15, 3.23), (5.8, 3.23)), ((7.05, 4), (7.05, 3.8)),
                       ((7.05, 2.7), (7.05, 1.7)), ((5.15, 1.13), (5.8, 1.13)),
                       ((8.3, 1.13), (9.05, 1.13))):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color="#527086", lw=1.5))
    ax.text(7.35, 2.18, "Sensor constraints", fontsize=8.5, color="#527086")
    ax.text(5.6, -.08, "Global D: sensor outside M when valid; grounded DA3 elsewhere.\nAnchorD G: full optimized depth map.",
            fontsize=9.5, color="#19364f", ha="center", va="center")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def register_font():
    candidates = [(Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
                  (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))]
    for regular, bold in candidates:
        if regular.exists() and bold.exists():
            pdfmetrics.registerFont(TTFont("ReportBody", str(regular)))
            pdfmetrics.registerFont(TTFont("ReportBold", str(bold)))
            pdfmetrics.registerFontFamily("ReportBody", normal="ReportBody", bold="ReportBold", italic="ReportBody", boldItalic="ReportBold")
            return "ReportBody", "ReportBold"
    return "Helvetica", "Helvetica-Bold"


def build(out):
    figure = ROOT / "reports/figures/final/system_overview.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    pipeline(figure)
    source_text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    parsed = list(blocks(source_text))
    date_match = re.search(r"\| CSC 478 \| ([A-Za-z]+ \d{1,2}, \d{4})", source_text)
    if not date_match:
        raise ValueError("The report author line must include its explicit date")
    report_date = date_match[1]
    out.mkdir(parents=True, exist_ok=True)
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(.65)
    section.left_margin = section.right_margin = Inches(.7)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Arial", Pt(10)
    normal.paragraph_format.space_after, normal.paragraph_format.line_spacing = Pt(6), 1.12
    for name, size in (("Title", 28), ("Heading 1", 15), ("Heading 2", 12)):
        document.styles[name].font.name = "Arial"
        document.styles[name].font.size = Pt(size)
        document.styles[name].font.color.rgb = RGBColor.from_string(NAVY)
    document.core_properties.title = "Glass in Depth: Report Draft"
    document.core_properties.author = "Mehtab Cheema and Rahul Guru Kiran"
    document.core_properties.subject = f"CSC 478, {report_date}; remaining items explicitly identified"
    header = section.header.paragraphs[0]
    header.text = "CSC 478  |  GLASS IN DEPTH  |  REPORT DRAFT"
    header.style = document.styles["Caption"]
    footer = section.footer.paragraphs[0]
    footer.text = report_date + "  |  "
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    body_font, bold_font = register_font()
    pdf_styles = {
        "body": ParagraphStyle("body", fontName=body_font, fontSize=10, leading=12.5, spaceAfter=6),
        "title": ParagraphStyle("title", fontName=bold_font, fontSize=28, leading=32, textColor=colors.HexColor("#" + NAVY), spaceAfter=12),
        "h1": ParagraphStyle("h1", fontName=bold_font, fontSize=15, leading=18, textColor=colors.HexColor("#" + NAVY), spaceBefore=10, spaceAfter=7, keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName=bold_font, fontSize=12, leading=15, textColor=colors.HexColor("#" + NAVY), spaceBefore=7, spaceAfter=6, keepWithNext=True),
        "caption": ParagraphStyle("caption", fontName=body_font, fontSize=8.5, leading=10.5, textColor=colors.HexColor("#526373"), spaceAfter=9),
        "cell": ParagraphStyle("cell", fontName=body_font, fontSize=8, leading=10),
    }
    story, width = [], 511.2
    for kind, value in parsed:
        if kind == "heading":
            level, text = value
            document.add_paragraph(text, "Title" if level == 1 else "Heading " + str(level-1))
            story.append(Paragraph(pdf_inline(text), pdf_styles["title" if level == 1 else "h1" if level == 2 else "h2"]))
        elif kind == "image":
            alt, relative = value
            image_path = ROOT / relative
            with PILImage.open(image_path) as source:
                image_width, image_height = source.size
            document.add_picture(str(image_path), width=Inches(7.1))
            # Alternative text survives in the editable document.
            document.inline_shapes[-1]._inline.docPr.set("descr", alt)
            story.append(Image(str(image_path), width=width, height=width*image_height/image_width))
            story.append(Spacer(1, 4))
        elif kind == "paragraph":
            caption = value.startswith("Figure ")
            paragraph = document.add_paragraph(style="Caption" if caption else "Normal")
            word_inline(paragraph, value)
            story.append(Paragraph(pdf_inline(value), pdf_styles["caption" if caption else "body"]))
        else:
            rows = value
            require_columns = {len(row) for row in rows}
            if len(require_columns) != 1:
                raise ValueError("Inconsistent Markdown table columns")
            count = len(rows[0])
            weights = [max(8, min(60, max(len(re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", row[c])) for row in rows))) ** .65 for c in range(count)]
            widths = [width*w/sum(weights) for w in weights]
            table = document.add_table(rows=0, cols=count)
            table.style, table.autofit = "Light Shading Accent 1", False
            for col, cell_width in zip(table.columns, widths):
                col.width = Inches(cell_width/72)
            for index, row in enumerate(rows):
                cells = table.add_row().cells
                for cell, cell_width, text in zip(cells, widths, row):
                    cell.width = Inches(cell_width/72)
                    word_inline(cell.paragraphs[0], text)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(8)
                        run.bold = index == 0
                if index == 0:
                    repeat = OxmlElement("w:tblHeader")
                    table.rows[0]._tr.get_or_add_trPr().append(repeat)
            document.add_paragraph().paragraph_format.space_after = Pt(1)
            data = [[Paragraph(("<b>" if i == 0 else "") + pdf_inline(t) + ("</b>" if i == 0 else ""), pdf_styles["cell"]) for t in row] for i, row in enumerate(rows)]
            pdf_table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            pdf_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EEF5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LINEBELOW", (0, 0), (-1, 0), .6, colors.HexColor("#ABC1D0")),
            ]))
            story.append(KeepTogether([pdf_table, Spacer(1, 9)]))
    word_path, pdf_path = out / "Final_Report_Draft.docx", out / "Final_Report_Draft.pdf"
    document.save(word_path)

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont(body_font, 8)
        canvas.setFillColor(colors.HexColor("#526373"))
        canvas.drawString(50.4, 765, "CSC 478  |  GLASS IN DEPTH  |  REPORT DRAFT")
        canvas.drawString(50.4, 25, report_date)
        canvas.drawRightString(561.6, 25, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(str(pdf_path), pagesize=letter, leftMargin=50.4, rightMargin=50.4,
                      topMargin=46.8, bottomMargin=46.8, title=document.core_properties.title,
                      author=document.core_properties.author).build(story, onFirstPage=page, onLaterPages=page)
    print(word_path)
    print(pdf_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    build(parser.parse_args().out)
