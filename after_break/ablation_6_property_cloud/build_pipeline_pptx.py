"""Editable supervisor slides for the property-cloud pipeline."""

from __future__ import annotations

from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path(__file__).with_name("property_cloud_pipeline.pptx")

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
SLATE = RGBColor(0x3D, 0x4C, 0x5C)
INK = RGBColor(0x1C, 0x1C, 0x1C)
MUTED = RGBColor(0x5C, 0x6B, 0x7A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BOX = RGBColor(0xF4, 0xF6, 0xF8)
LINE = RGBColor(0x8A, 0x96, 0xA3)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
SOFT = RGBColor(0xE7, 0xEE, 0xF5)
AMBER = RGBColor(0x8A, 0x5A, 0x00)
AMBER_BG = RGBColor(0xF8, 0xF1, 0xE3)


def _anchor(shape) -> None:
    shape.text_frame.word_wrap = True
    shape.text_frame.auto_size = None
    shape.text_frame.margin_left = Inches(0.08)
    shape.text_frame.margin_right = Inches(0.08)
    shape.text_frame.margin_top = Inches(0.06)
    shape.text_frame.margin_bottom = Inches(0.06)


def _run(paragraph, text, size, color, bold=False):
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return run


def add_box(slide, name, left, top, width, height, lines, fill, ink, line):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    shape.name = name
    shape.adjustments[0] = 0.12
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(1.25)
    _anchor(shape)
    shape.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    frame = shape.text_frame
    frame.clear()
    for index, (text, size, bold, color) in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_before = Pt(2 if index else 0)
        paragraph.space_after = Pt(0)
        _run(paragraph, text, size, color, bold)
    shape.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    # Vertical centering via body anchor.
    body = shape._element.find(qn("p:txBody"))
    bodyPr = body.find(qn("a:bodyPr"))
    bodyPr.set("anchor", "ctr")
    return shape


def add_label(slide, name, left, top, width, height, text, size, color, bold=False, align="left"):
    shape = slide.shapes.add_textbox(left, top, width, height)
    shape.name = name
    _anchor(shape)
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.alignment = {
        "left": PP_ALIGN.LEFT,
        "center": PP_ALIGN.CENTER,
        "right": PP_ALIGN.RIGHT,
    }[align]
    _run(paragraph, text, size, color, bold)
    return shape


def arrow(slide, x1, y1, x2, y2, color=LINE):
    shape = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2
    )
    shape.line.color.rgb = color
    shape.line.width = Pt(1.75)
    ln = shape._element.spPr.find(qn("a:ln"))
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return shape


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "Property cloud generation"
    prs.core_properties.subject = "ODAC N≤150 ablation 6"
    blank = prs.slide_layouts[6]

    slide = prs.slides.add_slide(blank)
    add_label(
        slide, "Title", Inches(0.45), Inches(0.28), Inches(12.4), Inches(0.46),
        "From a total energy to a generated crystal", 28, NAVY, True,
    )
    add_label(
        slide, "Subtitle", Inches(0.45), Inches(0.78), Inches(12.4), Inches(0.36),
        "ODAC, at most 150 atoms. Stage 2 is already trained and is not run again.",
        16, SLATE,
    )

    top = Inches(1.55)
    height = Inches(1.48)
    width = Inches(1.82)
    gap = Inches(0.28)
    left0 = Inches(0.42)
    specs = [
        ("Query", BOX, INK, LINE, [
            ("Total energy", 16, True, NAVY),
            ("Any value", 13, False, SLATE),
            ("Exact match not required", 11, False, MUTED),
        ]),
        ("Cloud", BOX, INK, LINE, [
            ("5 nearest crystals", 16, True, NAVY),
            ("From the training set", 13, False, SLATE),
            ("Closest total energy", 11, False, MUTED),
        ]),
        ("Stage 2", SOFT, INK, ACCENT, [
            ("Stage 2", 16, True, NAVY),
            ("Frozen", 13, False, SLATE),
            ("Composition and lattice", 11, False, MUTED),
        ]),
        ("Blend", ACCENT, WHITE, ACCENT, [
            ("60% / 40% start", 16, True, WHITE),
            ("Real crystal", 13, False, WHITE),
            ("plus Stage 2", 11, False, WHITE),
        ]),
        ("Stage 3", BOX, INK, LINE, [
            ("Stage 3 flow", 16, True, NAVY),
            ("ODE", 13, False, SLATE),
            ("Moves the atoms", 11, False, MUTED),
        ]),
        ("Output", ACCENT, WHITE, ACCENT, [
            ("Generated crystal", 16, True, WHITE),
            ("New coordinates", 13, False, WHITE),
            ("Energy is not set", 11, False, WHITE),
        ]),
    ]
    centers = []
    for index, (name, fill, _ink, line, lines) in enumerate(specs):
        left = left0 + index * (width + gap)
        add_box(slide, name, left, top, width, height, lines, fill, _ink, line)
        centers.append(left + width / 2)

    mid_y = top + height / 2
    for index in range(5):
        x1 = left0 + index * (width + gap) + width
        x2 = x1 + gap
        arrow(slide, x1, mid_y, x2, mid_y)

    add_label(
        slide, "Copy path", Inches(0.45), Inches(3.18), Inches(12.4), Inches(0.32),
        "Dashed in the live figure: atom count and coordinates are copied from each retrieved crystal and do not pass through Stage 2.",
        13, MUTED,
    )

    cards = [
        ("Copied", "Atom count and the starting coordinates come from the retrieved training crystal."),
        ("Mixed", "Composition and lattice are 60% that crystal and 40% the Stage 2 prediction."),
        ("Not assigned", "The energy you type only chooses the five crystals. It does not become the energy of the result."),
    ]
    card_w = Inches(3.95)
    card_gap = Inches(0.22)
    card_top = Inches(3.7)
    for index, (title, body) in enumerate(cards):
        left = Inches(0.42) + index * (card_w + card_gap)
        fill = AMBER_BG if index == 2 else BOX
        line = AMBER if index == 2 else LINE
        shape = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, left, card_top, card_w, Inches(1.7)
        )
        shape.name = f"Note {title}"
        shape.adjustments[0] = 0.08
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
        _anchor(shape)
        frame = shape.text_frame
        frame.clear()
        title_p = frame.paragraphs[0]
        title_p.alignment = PP_ALIGN.LEFT
        run = title_p.add_run()
        run.text = title
        run.font.name = "Calibri"
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = AMBER if index == 2 else NAVY
        body_p = frame.add_paragraph()
        body_p.alignment = PP_ALIGN.LEFT
        body_p.space_before = Pt(6)
        run = body_p.add_run()
        run.text = body
        run.font.name = "Calibri"
        run.font.size = Pt(14)
        run.font.color.rgb = INK
        body = shape._element.find(qn("p:txBody"))
        body.find(qn("a:bodyPr")).set("anchor", "ctr")

    add_label(
        slide, "Footer", Inches(0.45), Inches(6.85), Inches(12.4), Inches(0.32),
        "Ablation 6  ·  five crystals per query  ·  Stage 2 weights are the existing ablation-1 run",
        12, MUTED,
    )
    slide.notes_slide.notes_text_frame.text = (
        "The query does not have to be an energy that appears in training. "
        "The cloud returns the five closest training crystals. "
        "Each one is turned into its own sample. "
        "Do not say the generated crystal has that total energy."
    )

    slide2 = prs.slides.add_slide(blank)
    add_label(
        slide2, "Title 2", Inches(0.45), Inches(0.28), Inches(12.4), Inches(0.46),
        "Training the flow, and generating from it", 28, NAVY, True,
    )
    add_label(
        slide2, "Subtitle 2", Inches(0.45), Inches(0.78), Inches(12.4), Inches(0.4),
        "Stage 2 stays as it is. Only Stage 3 is a new run, and only its starting point changes.",
        16, SLATE,
    )

    rows = [
        ["", "Stage 3 training", "Generation"],
        ["Stage 2", "Loaded. Not trained again.", "Loaded. Not trained again."],
        ["Which crystal is retrieved", "Same atom count, close total energy", "Any atom count, closest total energy"],
        ["Atom count", "The crystal being learned, equal to the neighbor", "The retrieved crystal’s count"],
        ["Coordinates", "Copied from the neighbor, then the flow learns to move them", "Copied from the retrieved crystal, then the ODE moves them"],
        ["Composition and lattice", "60% neighbor, 40% Stage 2 of the crystal being learned", "60% retrieved crystal, 40% Stage 2 of that same crystal"],
        ["What the flow is aimed at", "The training crystal", "No paired target. The result is a new arrangement of the start."],
        ["Output energy", "Not a training target", "Not forced to the number you typed"],
    ]
    table_shape = slide2.shapes.add_table(
        len(rows), 3, Inches(0.45), Inches(1.4), Inches(12.4), Inches(4.7)
    )
    table_shape.name = "Training versus generation"
    table = table_shape.table
    table.columns[0].width = Inches(2.7)
    table.columns[1].width = Inches(4.85)
    table.columns[2].width = Inches(4.85)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT
            run = paragraph.add_run()
            run.text = value
            run.font.name = "Calibri"
            run.font.size = Pt(14 if r else 15)
            run.font.bold = r == 0 or c == 0
            run.font.color.rgb = WHITE if r == 0 else NAVY
            fill = cell.fill
            fill.solid()
            if r == 0:
                fill.fore_color.rgb = NAVY
            elif r == len(rows) - 1:
                fill.fore_color.rgb = AMBER_BG
            elif r % 2 == 0:
                fill.fore_color.rgb = SOFT
            else:
                fill.fore_color.rgb = WHITE

    add_label(
        slide2, "Footer 2", Inches(0.45), Inches(6.85), Inches(12.4), Inches(0.32),
        "Same atom count in training is required so the flow can pair atoms. Generation keeps whatever count the retrieved crystal has.",
        13, MUTED,
    )
    slide2.notes_slide.notes_text_frame.text = (
        "Training uses a neighbor with the same atom count because the flow matches atoms one to one. "
        "At generation the five crystals can have different counts. "
        "Each sample keeps the count of the crystal it started from."
    )

    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
