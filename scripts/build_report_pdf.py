"""Build the readable PDF edition from urban_reid_report.tex."""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "assets" / "fonts" / "atkinson"
REGULAR = "AtkinsonHyperlegible"
BOLD = "AtkinsonHyperlegible-Bold"
INK = colors.HexColor("#20262b")
RULE = colors.HexColor("#c4cdd3")


def build_report(source: Path, destination: Path):
    pdfmetrics.registerFont(TTFont(REGULAR, str(FONTS / "AtkinsonHyperlegible-Regular.ttf")))
    pdfmetrics.registerFont(TTFont(BOLD, str(FONTS / "AtkinsonHyperlegible-Bold.ttf")))
    pdfmetrics.registerFontFamily(REGULAR, normal=REGULAR, bold=BOLD)
    latex = source.read_text(encoding="utf-8")
    title, subtitle = re.search(r"\\title\{(.*?)\\\\\s*\\large (.*?)\}", latex, re.S).groups()
    manuscript = latex.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    bibliography = re.findall(r"^\\bibitem\{([^}]+)\} (.+)$", latex, flags=re.M)
    reference_ids = {key: i for i, (key, _) in enumerate(bibliography, 1)}
    table_ids = {
        key: i for i, key in enumerate(re.findall(r"\\label\{([^}]+)\}", manuscript), 1)
    }

    def formatted(value):
        value = escape(value.replace("\n", " "))
        value = re.sub(
            r"\\cite\{([^}]+)\}",
            lambda match: ", ".join(f"[{reference_ids[key]}]" for key in match[1].split(",")),
            value,
        )
        value = re.sub(r"\\ref\{([^}]+)\}", lambda match: str(table_ids[match[1]]), value)
        value = re.sub(r"\\textbf\{([^}]+)\}", r"<b>\1</b>", value)
        value = re.sub(r"\\emph\{([^}]+)\}", r"\1", value)
        value = re.sub(r"\^\{(-?\d+)\}", lambda match: f"<super>{match[1].replace('-', '−')}</super>", value)
        return (value.replace(r"\times", " × ").replace(r"\(", "").replace(r"\)", "")
                .replace(r"\%", "%").replace(r"\noindent", "").replace("~", " ").replace("--", "–"))

    body = ParagraphStyle("Article", fontName=REGULAR, fontSize=11.5, leading=16,
                          textColor=INK, spaceAfter=9, splitLongWords=False)
    heading = ParagraphStyle("Section", parent=body, fontName=BOLD, fontSize=16,
                             leading=20, spaceBefore=12, spaceAfter=5, keepWithNext=True)
    subheading = ParagraphStyle("Subsection", parent=heading, fontSize=13,
                                leading=17, spaceBefore=8, spaceAfter=4)
    title_style = ParagraphStyle("Title", parent=heading, fontSize=25,
                                 leading=28, spaceBefore=0, spaceAfter=7)
    subtitle_style = ParagraphStyle("Subtitle", parent=body, fontSize=14, leading=18)
    caption = ParagraphStyle("Caption", parent=body, fontName=BOLD, spaceAfter=5)
    ref_style = ParagraphStyle("Reference", parent=body, fontSize=10.5, leading=14,
                               leftIndent=23, firstLineIndent=-23, spaceAfter=5)
    story = [
        Paragraph(escape(title), title_style),
        Paragraph(escape(subtitle), subtitle_style),
    ]
    element = re.compile(
        r"(\\begin\{abstract\}.*?\\end\{abstract\}|"
        r"\\begin\{table\}.*?\\end\{table\}|"
        r"\\(?:sub)?section\{[^}]+\})",
        flags=re.S,
    )
    for block in element.split(manuscript):
        if block.startswith(r"\begin{abstract}"):
            abstract = block.removeprefix(r"\begin{abstract}").removesuffix(r"\end{abstract}").strip()
            story.append(Paragraph("<b>Abstract.</b> " + formatted(abstract), body))
        elif block.startswith(r"\begin{table}"):
            label = re.search(r"\\label\{([^}]+)\}", block)[1]
            label_text = re.search(r"\\caption\{([^}]+)\}", block)[1]
            tabular = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", block, re.S)[1]
            rows = [[formatted(cell.strip()) for cell in row.split("&")]
                    for row in tabular.replace(r"\hline", "").split(r"\\") if row.strip()]
            widths = [310, 150] if len(rows[0]) == 2 else [220, 120, 120]
            table = Table(rows, colWidths=widths, hAlign="LEFT", spaceAfter=8)
            table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), REGULAR),
                ("FONTNAME", (0, 0), (-1, 0), BOLD),
                ("FONTSIZE", (0, 0), (-1, -1), 11),
                ("TEXTCOLOR", (0, 0), (-1, -1), INK),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f5")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
            ]))
            story.append(KeepTogether([
                Paragraph(f"Table {table_ids[label]}. {formatted(label_text)}", caption),
                table,
            ]))
        elif block.startswith((r"\section{", r"\subsection{")):
            name = block.split("{", 1)[1][:-1]
            if name in {"Data and Method", "Results and Error Analysis"}:
                story.append(PageBreak())
            style = subheading if block.startswith(r"\subsection{") else heading
            story.append(Paragraph(formatted(name), style))
        else:
            for paragraph in re.split(r"\n\s*\n", block.strip()):
                if paragraph:
                    story.append(Paragraph(formatted(paragraph), body))
    story.extend([PageBreak(), Paragraph("References", heading)])
    for key, entry in bibliography:
        story.append(Paragraph(f"[{reference_ids[key]}] {formatted(entry)}", ref_style))

    def footer(canvas, doc):
        canvas.setFont(REGULAR, 10)
        canvas.setFillColor(INK)
        canvas.drawRightString(A4[0] - doc.rightMargin, 27, str(doc.page))

    doc = SimpleDocTemplate(str(destination), pagesize=A4, title=title,
                            leftMargin=61, rightMargin=61, topMargin=43, bottomMargin=44)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build_report(ROOT / "urban_reid_report.tex", ROOT / "urban_reid_report.pdf")
