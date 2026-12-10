"""Editable supervisor slides: status, current pipeline, CDVAE comparison."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path(__file__).with_name("odac_status_slides.pptx")

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
INK = RGBColor(0x1C, 0x1C, 0x1C)
MUTED = RGBColor(0x5C, 0x6B, 0x7A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xE7, 0xEE, 0xF5)
LINE = RGBColor(0x8A, 0x96, 0xA3)
AMBER_BG = RGBColor(0xF8, 0xF1, 0xE3)


def _anchor(shape) -> None:
    frame = shape.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    frame.margin_left = Inches(0.08)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.05)
    frame.margin_bottom = Inches(0.04)


def _run(paragraph, text, size, color, bold=False):
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return run


def add_title(slide, text):
    box = slide.shapes.add_textbox(Inches(0.45), Inches(0.28), Inches(12.4), Inches(0.55))
    box.name = "Title"
    _anchor(box)
    paragraph = box.text_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    _run(paragraph, text, 28, NAVY, True)


def add_label(slide, name, left, top, width, height, text, size, color, bold=False):
    shape = slide.shapes.add_textbox(left, top, width, height)
    shape.name = name
    _anchor(shape)
    paragraph = shape.text_frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    _run(paragraph, text, size, color, bold)
    return shape


def add_box(slide, name, left, top, width, height, title, detail, fill, ink):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.name = name
    shape.adjustments[0] = 0.15
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = LINE
    shape.line.width = Pt(1.25)
    _anchor(shape)
    frame = shape.text_frame
    frame.clear()
    p0 = frame.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    _run(p0, title, 13, ink, True)
    p1 = frame.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    _run(p1, detail, 11, MUTED if fill == WHITE else WHITE)
    body = shape._element.find(qn("p:txBody"))
    body.find(qn("a:bodyPr")).set("anchor", "ctr")
    return shape


def add_arrow(slide, x, y):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, Inches(0.28), Inches(0.22))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LINE
    shape.line.fill.background()
    return shape


def fill_table(table, rows, emphasize_last=False):
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            if c == 0:
                paragraph.alignment = PP_ALIGN.LEFT
            run = paragraph.add_run()
            run.text = value
            run.font.name = "Calibri"
            run.font.size = Pt(13 if r else 14)
            run.font.bold = r == 0 or c == 0
            run.font.color.rgb = WHITE if r == 0 else NAVY
            fill = cell.fill
            fill.solid()
            if r == 0:
                fill.fore_color.rgb = NAVY
            elif emphasize_last and r == len(rows) - 1:
                fill.fore_color.rgb = AMBER_BG
            elif r % 2 == 0:
                fill.fore_color.rgb = SOFT
            else:
                fill.fore_color.rgb = WHITE


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    slide = prs.slides.add_slide(blank)
    add_title(slide, "ODAC generator, where the work stands")
    add_label(
        slide, "Lead", Inches(0.45), Inches(1.15), Inches(12.2), Inches(1.1),
        "A UMA latent plus a flow, trained on ODAC crystals with at most 150 atoms. "
        "At 1,000 samples it does not beat CDVAE on every GenEval number. "
        "CDVAE is more often geometrically valid. Our valid crystals sit closer to the test density and pass SMACT more often.",
        20, INK,
    )
    points = [
        "CDVAE reproduction on Perov-5, Carbon-24, and MP-20 is in line with the paper.",
        "The sequential ODAC model has a finished 1,000-sample GenEval, predicted atom count and true atom count.",
        "The current run conditions composition, lattice, and the flow on total energy, and copies atom count from a nearby training crystal.",
    ]
    top = 2.7
    for index, text in enumerate(points):
        add_label(slide, f"Point {index}", Inches(0.55), Inches(top), Inches(12.0), Inches(0.85), text, 20, NAVY)
        top += 0.95
    add_label(
        slide, "Footer", Inches(0.45), Inches(6.9), Inches(12.2), Inches(0.35),
        "CrystalFlow does not yet have an ODAC N≤150 file at this sample count, so it is not in the comparison.",
        14, MUTED,
    )
    slide.notes_slide.notes_text_frame.text = (
        "Do not claim a win over CDVAE. Structure validity and coverage recall favor CDVAE. "
        "Density match, SMACT composition, and composition distance favor the pipeline."
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "What is already finished")
    rows = [
        ["Piece", "Result"],
        ["CDVAE on the paper sets", "Match rate 97.04 / 65.67 / 42.31 on Perov, Carbon, MP-20 (paper 97.52 / 55.22 / 45.43)"],
        ["ODAC sequential model", "1,000 crystals scored against the 7,942-crystal test set, same protocol as CDVAE"],
        ["Predicted vs true atom count", "Structure validity 57.4% with predicted N and 54.7% with true N"],
        ["Energy as a count feature", "Linear readout exact on 5.5% of validation. Bitwise head with energy reached 19.6%."],
        ["Property-cloud flow", "Validation loss 0.805 to 0.684 by epoch 85. The drop is in coordinates."],
        ["Energy-conditioned Stage 2", "Done. Best epoch 31, validation loss 1.739. Composition near 1.40, lengths near 1.8 Å."],
    ]
    table_shape = slide.shapes.add_table(len(rows), 2, Inches(0.45), Inches(1.15), Inches(12.4), Inches(5.3))
    table_shape.name = "Finished work"
    table = table_shape.table
    table.columns[0].width = Inches(3.3)
    table.columns[1].width = Inches(9.1)
    fill_table(table, rows)
    add_label(
        slide, "Footer 2", Inches(0.45), Inches(6.7), Inches(12.4), Inches(0.5),
        "Stage 2 does not train the atom count. That head is frozen. The flow uses the crystal’s own count, or the neighbor’s count at generation.",
        14, MUTED,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "Current pipeline: energy in, neighbor as the start")
    add_label(
        slide, "Caption", Inches(0.45), Inches(0.95), Inches(12.4), Inches(0.7),
        "A total-energy query picks five training crystals. Their geometry is the start. The energy you asked for is concatenated with the structure code.",
        16, INK,
    )
    boxes = [
        ("Query", "total energy"),
        ("5 neighbors", "closest in energy"),
        ("UMA code", "neighbor mean"),
        ("Stage 2", "60/40 blend"),
        ("Flow", "ODE, 100 steps"),
        ("Crystal", "new structure"),
    ]
    left = 0.4
    for index, (title, detail) in enumerate(boxes):
        fill = NAVY if index in (0, 5) else WHITE
        ink = WHITE if index in (0, 5) else NAVY
        add_box(slide, f"Box {index}", Inches(left), Inches(2.15), Inches(1.75), Inches(1.15), title, detail, fill, ink)
        if index < len(boxes) - 1:
            add_arrow(slide, Inches(left + 1.78), Inches(2.6))
        left += 2.15
    add_label(
        slide, "Side path", Inches(0.45), Inches(3.6), Inches(12.4), Inches(0.9),
        "Copied from the neighbor, unchanged by Stage 2: atom count and coordinates.\n"
        "Condition on Stage 2 and on the flow: 50 fixed Gaussians of the query energy, concatenated with the 384-d code.",
        16, NAVY,
    )
    rows = [
        ["", "While training the flow", "At generation"],
        ["Energy vector", "The target crystal’s total energy", "The energy that was asked for"],
        ["Structure code", "The target crystal", "The neighbor"],
        ["Atom count", "The target’s true count", "The neighbor’s true count"],
        ["Output energy", "Not a loss term", "Unknown until DFT"],
    ]
    table_shape = slide.shapes.add_table(len(rows), 3, Inches(0.45), Inches(4.6), Inches(12.4), Inches(2.15))
    table_shape.name = "Train versus generate"
    table = table_shape.table
    table.columns[0].width = Inches(2.4)
    table.columns[1].width = Inches(5.0)
    table.columns[2].width = Inches(5.0)
    fill_table(table, rows, emphasize_last=True)

    slide = prs.slides.add_slide(blank)
    add_title(slide, "1,000 samples, SMACT on")
    add_label(
        slide, "Caption 4", Inches(0.45), Inches(0.95), Inches(12.4), Inches(0.45),
        "Percent of 1,000 crystals. Higher is better. ODAC test set, mp20 coverage cutoffs.",
        16, INK,
    )
    rows = [
        ["", "CDVAE, first 1000", "Pipeline, predicted N", "Pipeline, true N"],
        ["Composition valid", "12.4%", "26.5%", "27.1%"],
        ["Structure valid", "85.4%", "57.4%", "54.7%"],
        ["Both valid", "11.5%", "16.5%", "15.3%"],
        ["COV recall", "0.998", "0.896", "0.889"],
        ["COV precision", "0.914", "1.000", "1.000"],
    ]
    table_shape = slide.shapes.add_table(len(rows), 4, Inches(0.45), Inches(1.55), Inches(12.4), Inches(4.3))
    table_shape.name = "Validity"
    table = table_shape.table
    for index, width in enumerate((3.4, 3.0, 3.0, 3.0)):
        table.columns[index].width = Inches(width)
    fill_table(table, rows)
    add_label(
        slide, "Footer 4", Inches(0.45), Inches(6.15), Inches(12.4), Inches(0.95),
        "With SMACT ignored, structure validity is unchanged. Both-valid becomes 84.1% for CDVAE, 57.0% for predicted N, and 54.3% for true N. "
        "True atom count does not repair geometry.",
        16, MUTED,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "Distance to the test set, lower is closer")
    rows = [
        ["Metric", "CDVAE", "Predicted N", "True N", "Who is closer"],
        ["W1 density", "0.353", "0.103", "0.091", "Pipeline"],
        ["W1 number of elements", "0.682", "0.602", "0.701", "Predicted N"],
        ["AMSD recall", "0.102", "0.268", "0.280", "CDVAE"],
        ["AMSD precision", "0.099", "0.158", "0.158", "CDVAE"],
        ["AMCD recall", "1.520", "1.882", "1.879", "CDVAE"],
        ["AMCD precision", "3.404", "1.162", "1.189", "Pipeline"],
    ]
    table_shape = slide.shapes.add_table(len(rows), 5, Inches(0.45), Inches(1.15), Inches(12.4), Inches(4.6))
    table_shape.name = "Distances"
    table = table_shape.table
    for index, width in enumerate((3.2, 2.0, 2.2, 2.0, 3.0)):
        table.columns[index].width = Inches(width)
    fill_table(table, rows)
    add_label(
        slide, "Footer 5", Inches(0.45), Inches(6.05), Inches(12.4), Inches(1.1),
        "Wasserstein distances use only crystals that pass both checks: 115 CDVAE, 165 predicted N, 153 true N. "
        "Coverage and fingerprint distances use all 1,000. CDVAE’s structures sit nearer the test set. "
        "The pipeline’s valid crystals match density better, and their compositions are less far from the test compositions.",
        16, MUTED,
    )

    slide = prs.slides.add_slide(blank)
    add_title(slide, "What those numbers say")
    lines = [
        ("CDVAE", "85% of its crystals have a valid geometry, and it covers almost the whole test set. SMACT removes most of them, so only 11.5% pass both checks."),
        ("Our model", "57% are geometrically valid. Of the crystals that survive, density is closer to ODAC (W1 0.10 versus 0.35) and every fingerprint falls inside the test neighborhood."),
        ("True atom count", "Structure validity stays at 55%. The geometry error is not fixed by telling the flow the right number of atoms."),
        ("Next measurement", "Ablation 7 puts the asked-for energy into Stage 2 and the flow, starting from a real crystal of similar energy. Score it with the same 1,000-sample protocol before comparing it with this table."),
    ]
    top = 1.15
    for index, (head, body) in enumerate(lines):
        add_label(slide, f"Head {index}", Inches(0.5), Inches(top), Inches(12.2), Inches(0.35), head, 18, NAVY, True)
        add_label(slide, f"Body {index}", Inches(0.5), Inches(top + 0.35), Inches(12.2), Inches(0.7), body, 16, INK)
        top += 1.25

    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
