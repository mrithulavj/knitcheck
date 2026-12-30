"""Printable inspection report for one roll."""
from __future__ import annotations

import io
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from knitcheck.schema import COLOURS, LABELS

INK, MUTED, RULE = colors.HexColor("#191919"), colors.HexColor("#5c5c5c"), colors.HexColor("#d9d9d9")
W = A4[0] - 36 * mm
_s = lambda n, **k: ParagraphStyle(n, fontName=k.pop("font", "Helvetica"), textColor=k.pop("ink", INK), **k)  # noqa: E731
BODY = _s("b", fontSize=9.5, leading=13.5)
SMALL = _s("s", fontSize=8, leading=11, ink=MUTED)
H1 = _s("h1", fontSize=18, leading=22, font="Helvetica-Bold")
H2 = _s("h2", fontSize=11.5, leading=15, font="Helvetica-Bold", spaceBefore=12, spaceAfter=5)
MAX_CROPS = 12


def roll_map(roll, defects) -> Drawing:
    """The inspected strip from start (left) to end (right), with a dot at every defect."""
    h, top, bottom = 118, 100, 34
    d, length, width = Drawing(W, h), max(roll["length_m"], 0.01), max(roll["width_mm"], 1)
    d.add(Rect(0, bottom, W, top - bottom, fillColor=colors.HexColor("#f5f5f4"), strokeColor=RULE, strokeWidth=0.6))
    for k in range(6):
        x = W * k / 5
        d.add(Line(x, bottom, x, bottom - 4, strokeColor=MUTED, strokeWidth=0.5))
        d.add(String(min(max(x, 0), W), bottom - 14, f"{length * k / 5:.1f} m", fontSize=7.5, fillColor=MUTED,
                     textAnchor="start" if k == 0 else "end" if k == 5 else "middle"))
    for f in defects:
        x = min(W - 4, max(4, W * f["position_m"] / length))
        y = bottom + 5 + (top - bottom - 10) * (1 - min(1, max(0, f["across_mm"] / width)))
        d.add(Circle(x, y, 3.6, fillColor=colors.HexColor(COLOURS[f["category"]]), strokeColor=colors.white, strokeWidth=0.8))
        if len(defects) <= 40:
            right = x < W - 18
            d.add(String(x + (5 if right else -5), y - 2.5, str(f["number"]), fontSize=6.5, fillColor=INK,
                         textAnchor="start" if right else "end"))
    x = 0
    for c in dict.fromkeys(f["category"] for f in defects):
        d.add(Circle(x + 4, 7, 3.2, fillColor=colors.HexColor(COLOURS[c]), strokeColor=None))
        d.add(String(x + 10, 4.5, LABELS[c], fontSize=8, fillColor=INK))
        x += 24 + 4.6 * len(LABELS[c])
    return d


def _table(rows, widths, right=()):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8), ("FONT", (0, 1), (-1, -1), "Helvetica", 8.5),
                           ("TEXTCOLOR", (0, 0), (-1, 0), MUTED), ("TEXTCOLOR", (0, 1), (-1, -1), INK),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                           *[("ALIGN", (c, 0), (c, -1), "RIGHT") for c in right]]))
    return t


def _crops(defects) -> list:
    """Photos of the most confident defects, four per row."""
    have = [d for d in defects if d.get("crop") and Path(d["crop"]).exists()]
    have = sorted(sorted(have, key=lambda d: -d["confidence"])[:MAX_CROPS], key=lambda d: d["number"])
    cell, cells = W / 4 - 6, []
    for d in have:
        img = Image(d["crop"])
        k = min(cell / img.imageWidth, 28 * mm / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * k, img.imageHeight * k
        img.hAlign = "LEFT"
        cells.append([img, Paragraph(f"No. {d['number']}, {LABELS[d['category']].lower()}, {d['position_m']:.2f} m", SMALL)])
    if not cells:
        return []
    cells += [""] * (-len(cells) % 4)
    t = Table([cells[i:i + 4] for i in range(0, len(cells), 4)], colWidths=[W / 4] * 4)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    title = "Defect images" if len(have) == len(defects) else f"Defect images ({len(have)} most confident)"
    return [Paragraph(title, H2), t]


def build(roll: dict, defects: list[dict]) -> bytes:
    s, buf = roll["summary"], io.BytesIO()
    e = lambda v: escape(str(v)) if v not in (None, "") else "Not given"  # noqa: E731
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=f"Fabric inspection {roll['roll_id']}", author="KnitCheck")

    def footer(c, _):
        c.setFont("Helvetica", 7.5)
        c.setFillColor(MUTED)
        c.drawString(18 * mm, 9 * mm, f"KnitCheck research prototype. Roll {roll['roll_id']}")
        c.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {c.getPageNumber()}")

    notice = Table([[Paragraph(f"<b>Basis of these results.</b> {e(roll['provenance'])}", BODY)]], colWidths=[W])
    notice.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdf3dc" if not roll["trained"] or
                                 "SYNTHETIC" in roll["provenance"] else "#f3f3f2")),
                                ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    facts = [("Roll reference", e(roll["reference"])), ("Fabric", e(roll["fabric"])),
             ("Inspected", e(roll["started"].replace("T", " "))), ("Source", e(roll["source"])),
             ("Length inspected", f"{roll['length_m']:.2f} m"), ("Width in view", f"{roll['width_mm']:.0f} mm"),
             ("Position", e(roll["position_method"])), ("Detector", e(roll["detector"]))]
    cells = [[Paragraph(f'<font color="#5c5c5c" size="8">{k}</font><br/>{v}', BODY) for k, v in facts[i:i + 2]]
             for i in range(0, len(facts), 2)]
    grid = Table(cells, colWidths=[W / 2] * 2)
    grid.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story = [Paragraph("Fabric inspection report", H1), Paragraph(f"Roll {roll['roll_id']}", BODY), Spacer(1, 7), notice,
             Spacer(1, 7), grid]
    if roll["status"] != "complete":
        story.append(Paragraph("<b>The inspection stopped early, so the end of this roll was not checked.</b>", BODY))
    story += [Paragraph("Quality summary", H2), Paragraph(f"<b>{e(s['grade'])}.</b> {e(s['text'])}", BODY), Spacer(1, 5),
              _table([["Category", "Defects"], *[[LABELS[c], n] for c, n in s["by_category"].items()],
                      ["Total", s["total_defects"]]], [W * .35, W * .15], right=(1,)),
              KeepTogether([Paragraph("Position along the roll", H2), roll_map(roll, defects)])]
    if defects:
        story += [Paragraph("Defects", H2),
                  _table([["No.", "Category", "Position (m)", "Across (mm)", "Size (mm)", "Confidence", "Frames"],
                          *[[d["number"], LABELS[d["category"]], f"{d['position_m']:.2f}", f"{d['across_mm']:.0f}",
                             f"{d['length_mm']:.0f} x {d['width_mm']:.0f}", f"{d['confidence']:.2f}", d["frames_seen"]]
                            for d in defects]], [W * f for f in (.07, .27, .14, .14, .15, .13, .10)], right=(2, 3, 4, 5, 6)),
                  *_crops(defects)]
    story += [Spacer(1, 10), Paragraph(
        f"Detections below a confidence of {roll['threshold']:.2f} are not reported. Position is measured from the start of the "
        "inspection to the centre of the defect, across from the left edge of the view. Grading uses the four-point system on "
        "the width in view only, and is indicative.", SMALL)]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
