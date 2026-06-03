from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("STTR_PaperStyle_Architecture_Editable.pptx")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

FONT_EN = "Times New Roman"
FONT_KR = "나눔 스퀘어 네오 Bold"

BLACK = RGBColor(20, 24, 30)
MUTED = RGBColor(82, 90, 104)
BORDER = RGBColor(58, 66, 80)
OUTLINE = RGBColor(74, 86, 105)
WHITE = RGBColor(255, 255, 255)
BG = RGBColor(252, 252, 252)
PALE = RGBColor(247, 248, 250)
BLUE = RGBColor(88, 143, 198)
BLUE_LINE = RGBColor(43, 93, 153)
BLUE_FILL = RGBColor(218, 235, 249)
GREEN = RGBColor(114, 159, 106)
GREEN_FILL = RGBColor(224, 240, 218)
ORANGE = RGBColor(212, 139, 74)
ORANGE_FILL = RGBColor(252, 229, 204)
PINK = RGBColor(213, 145, 180)
PINK_FILL = RGBColor(248, 220, 235)
PURPLE = RGBColor(131, 106, 175)
PURPLE_FILL = RGBColor(234, 227, 248)
GRAY_FILL = RGBColor(234, 238, 243)
GRAY_LINE = RGBColor(149, 160, 175)
RED = RGBColor(183, 88, 94)
RED_FILL = RGBColor(243, 221, 222)


def emu(v):
    return Inches(v)


def font_for(text):
    return FONT_KR if any("\uac00" <= ch <= "\ud7a3" for ch in text) else FONT_EN


def fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def stroke(shape, color=OUTLINE, width=0.8, dash=None):
    shape.line.color.rgb = color
    shape.line.width = Pt(width)
    if dash is not None:
        shape.line.dash_style = dash


def text_in(shape, text, size=11, color=BLACK):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.92
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = line
        r.font.name = font_for(line)
        r.font.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return shape


def text_label(text, x, y, w, h, size=10, color=BLACK):
    shp = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    tf = shp.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.01)
    tf.margin_right = Inches(0.01)
    tf.margin_top = Inches(0.00)
    tf.margin_bottom = Inches(0.00)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line_text in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.90
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = line_text
        r.font.name = font_for(line_text)
        r.font.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return shp


def box(text, x, y, w, h, fill_color=WHITE, line_color=OUTLINE, size=11, radius=0.04, lw=0.8, dash=None):
    shp = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        emu(x), emu(y), emu(w), emu(h),
    )
    fill(shp, fill_color)
    stroke(shp, line_color, lw, dash)
    shp.adjustments[0] = radius
    if text:
        text_in(shp, text, size)
    return shp


def plain_rect(text, x, y, w, h, fill_color=WHITE, line_color=OUTLINE, size=10, lw=0.8):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    fill(shp, fill_color)
    stroke(shp, line_color, lw)
    if text:
        text_in(shp, text, size)
    return shp


def oval(cx, cy, r, fill_color=WHITE, line_color=OUTLINE, lw=0.7):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, emu(cx - r), emu(cy - r), emu(2 * r), emu(2 * r))
    fill(shp, fill_color)
    stroke(shp, line_color, lw)
    return shp


def line(x1, y1, x2, y2, color=OUTLINE, width=0.8, arrow=False, dash=None):
    shp = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(x1), emu(y1), emu(x2), emu(y2))
    stroke(shp, color, width, dash)
    if arrow:
        shp.line.end_arrowhead = True
    return shp


def arrow(x1, y1, x2, y2, color=BLUE_LINE, width=1.0):
    return line(x1, y1, x2, y2, color, width, True)


def elbow(points, color=BLUE_LINE, width=0.9, arrow_end=True):
    for i in range(len(points) - 1):
        line(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1], color, width, arrow=(arrow_end and i == len(points) - 2))


def polygon(points, fill_color=WHITE, line_color=OUTLINE, lw=0.7):
    builder = slide.shapes.build_freeform(emu(points[0][0]), emu(points[0][1]))
    builder.add_line_segments([(emu(x), emu(y)) for x, y in points[1:]], close=True)
    shp = builder.convert_to_shape()
    fill(shp, fill_color)
    stroke(shp, line_color, lw)
    return shp


def plus(cx, cy):
    oval(cx, cy, 0.15, WHITE, OUTLINE, 0.75)
    line(cx - 0.08, cy, cx + 0.08, cy, OUTLINE, 0.7)
    line(cx, cy - 0.08, cx, cy + 0.08, OUTLINE, 0.7)


def draw_skeleton(cx, cy, s=1.0):
    pts = {
        "h": (cx, cy - 0.42 * s),
        "n": (cx + 0.02 * s, cy - 0.25 * s),
        "ls": (cx - 0.18 * s, cy - 0.18 * s),
        "rs": (cx + 0.22 * s, cy - 0.17 * s),
        "le": (cx - 0.30 * s, cy + 0.04 * s),
        "re": (cx + 0.37 * s, cy + 0.04 * s),
        "lw": (cx - 0.22 * s, cy + 0.25 * s),
        "rw": (cx + 0.47 * s, cy - 0.10 * s),
        "p": (cx + 0.02 * s, cy + 0.05 * s),
        "lk": (cx - 0.20 * s, cy + 0.42 * s),
        "rk": (cx + 0.28 * s, cy + 0.42 * s),
        "la": (cx - 0.32 * s, cy + 0.70 * s),
        "ra": (cx + 0.43 * s, cy + 0.66 * s),
    }
    bones = [
        ("h", "n"), ("n", "ls"), ("n", "rs"), ("ls", "le"), ("le", "lw"),
        ("rs", "re"), ("re", "rw"), ("n", "p"), ("p", "lk"), ("p", "rk"),
        ("lk", "la"), ("rk", "ra"),
    ]
    for a, b in bones:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], BLUE_LINE, 0.55)
    for px, py in pts.values():
        oval(px, py, 0.030 * s, RGBColor(148, 184, 225), BLUE_LINE, 0.4)


def draw_input_tokens(x, y):
    # Three paper-like pose frames inside one input box.
    for i in range(3):
        yy = y + i * 0.25
        polygon(
            [(x + 0.10 * i, yy), (x + 0.90 + 0.10 * i, yy), (x + 1.05 + 0.10 * i, yy + 0.10), (x + 0.15 + 0.10 * i, yy + 0.10)],
            RGBColor(248, 251, 254),
            RGBColor(177, 190, 209),
            0.45,
        )
    draw_skeleton(x + 0.58, y + 0.87, 0.52)


def draw_spatial_icon(x, y):
    pts = [(x, y), (x + 0.25, y - 0.17), (x + 0.50, y), (x + 0.25, y + 0.20), (x + 0.74, y + 0.22)]
    for a, b in [(0, 1), (1, 2), (1, 3), (0, 3), (2, 4), (3, 4)]:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], GREEN, 0.55)
    for px, py in pts:
        oval(px, py, 0.035, WHITE, GREEN, 0.45)


def draw_temporal_icon(x, y):
    for i in range(5):
        plain_rect("", x + i * 0.18, y - 0.10, 0.10, 0.20, WHITE, BLUE_LINE, 0, 0.5)
        if i < 4:
            line(x + i * 0.18 + 0.10, y, x + (i + 1) * 0.18 - 0.02, y, BLUE_LINE, 0.45, True)


def draw_ffn_icon(x, y):
    pts = [
        (x, y - 0.14), (x, y + 0.14),
        (x + 0.26, y - 0.24), (x + 0.26, y), (x + 0.26, y + 0.24),
        (x + 0.54, y - 0.14), (x + 0.54, y + 0.14),
    ]
    for a, b in [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6)]:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], ORANGE, 0.45)
    for px, py in pts:
        oval(px, py, 0.030, WHITE, ORANGE, 0.45)


def draw_encoder_stack():
    # Outer encoder boundary.
    box("", 4.70, 0.88, 3.55, 5.85, PALE, BORDER, 13, 0.03, 0.9, MSO_LINE_DASH_STYLE.DASH)
    # N bracket.
    line(4.44, 2.00, 4.44, 5.85, BORDER, 0.8)
    line(4.44, 2.00, 4.60, 2.00, BORDER, 0.8)
    line(4.44, 5.85, 4.60, 5.85, BORDER, 0.8)
    plain_rect("N x", 4.15, 3.72, 0.42, 0.34, WHITE, GRAY_LINE, 11, 0.65)

    # Repeated ST-TR block boundary.
    box("", 5.05, 1.55, 2.78, 4.78, WHITE, GRAY_LINE, 11, 0.03, 0.75, MSO_LINE_DASH_STYLE.DASH)

    # Sublayers, bottom-to-top.
    layers = [
        ("Spatial\nAttn", 5.34, 4.92, GREEN_FILL, GREEN, draw_spatial_icon),
        ("Add & Norm", 5.61, 4.52, BLUE_FILL, BLUE_LINE, None),
        ("Temporal\nAttn", 5.34, 3.78, ORANGE_FILL, ORANGE, draw_temporal_icon),
        ("Add & Norm", 5.61, 3.38, BLUE_FILL, BLUE_LINE, None),
        ("FFN", 5.34, 2.64, PINK_FILL, PINK, draw_ffn_icon),
        ("Add & Norm", 5.61, 2.24, BLUE_FILL, BLUE_LINE, None),
    ]
    for label, x, y, fc, lc, icon in layers:
        w, h = (1.95, 0.45) if "Add" not in label else (1.42, 0.30)
        bx = x if "Add" not in label else x
        if icon:
            box("", bx, y, w, h, fc, lc, 10, 0.02, 0.7)
            text_label(label, bx + 0.10, y + 0.08, 0.78, h - 0.16, 9)
            icon(bx + 1.30, y + h / 2)
        else:
            box(label, bx, y, w, h, fc, lc, 9, 0.02, 0.7)

    # Internal arrows through gaps only.
    arrow(6.31, 5.85, 6.31, 5.37, BLUE_LINE, 0.85)
    arrow(6.31, 4.92, 6.31, 4.82, BLUE_LINE, 0.85)
    arrow(6.31, 4.52, 6.31, 4.23, BLUE_LINE, 0.85)
    arrow(6.31, 3.78, 6.31, 3.68, BLUE_LINE, 0.85)
    arrow(6.31, 3.38, 6.31, 3.09, BLUE_LINE, 0.85)
    arrow(6.31, 2.64, 6.31, 2.54, BLUE_LINE, 0.85)
    arrow(6.31, 2.24, 6.31, 1.92, BLUE_LINE, 0.85)

    # Residual routes outside sublayer boxes.
    for y1, y2 in [(5.38, 4.68), (4.24, 3.54), (3.10, 2.40)]:
        elbow([(5.12, y1), (5.00, y1), (5.00, y2), (5.58, y2)], BORDER, 0.55, True)

    box("Features", 5.68, 1.30, 1.26, 0.34, GRAY_FILL, GRAY_LINE, 10, 0.04, 0.7)
    arrow(6.31, 1.92, 6.31, 1.64, BLUE_LINE, 0.85)


def draw_pipeline():
    # Input box.
    box("", 0.65, 2.98, 1.95, 2.84, WHITE, OUTLINE, 13, 0.04, 0.9)
    box("Input", 1.12, 3.18, 1.00, 0.30, WHITE, WHITE, 13, 0.01, 0)
    draw_input_tokens(0.95, 3.78)
    box("T x 36 x 3", 1.02, 5.28, 1.22, 0.30, GRAY_FILL, GRAY_LINE, 10, 0.03, 0.55)

    # Embedding and PE.
    box("Embedding", 3.03, 4.78, 1.36, 0.38, BLUE_FILL, BLUE_LINE, 10, 0.03, 0.7)
    box("Positional\nEncoding", 2.84, 5.62, 1.74, 0.50, GREEN_FILL, GREEN, 9, 0.03, 0.7)
    # Encoder.
    draw_encoder_stack()

    # Visible routes, drawn above encoder background.
    arrow(2.60, 4.58, 3.03, 4.97, BLUE_LINE, 0.8)
    arrow(3.71, 5.62, 3.71, 5.16, GREEN, 0.7)
    arrow(4.39, 4.97, 5.34, 5.14, BLUE_LINE, 0.8)

    # Multi-task branch.
    box("Multi-Task\nHead", 8.95, 2.95, 1.18, 0.86, PURPLE_FILL, PURPLE, 10, 0.04, 0.8)
    arrow(6.94, 1.47, 8.95, 3.38, BLUE_LINE, 0.8)

    outputs = [
        ("Exercise", "9-Class", 11.10, 1.55, BLUE_FILL, BLUE_LINE),
        ("Phase", "3-Class", 11.10, 3.08, GREEN_FILL, GREEN),
        ("Error", "Type", 11.10, 4.61, RED_FILL, RED),
    ]
    for title, sub, x, y, fc, lc in outputs:
        box(title, x, y, 1.45, 0.46, fc, lc, 11, 0.03, 0.75)
        box(sub, x, y + 0.46, 1.45, 0.34, WHITE, lc, 9, 0.02, 0.55)
    elbow([(10.13, 3.38), (10.64, 3.38), (10.64, 1.95), (11.10, 1.95)], BLUE_LINE, 0.75, True)
    arrow(10.13, 3.38, 11.10, 3.48, GREEN, 0.75)
    elbow([(10.13, 3.38), (10.64, 3.38), (10.64, 5.01), (11.10, 5.01)], RED, 0.75, True)


# Background and caption-style title.
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = BG
box("ST-TR Multi-Task Transformer", 4.14, 0.26, 5.05, 0.42, WHITE, WHITE, 17, 0.01, 0)
draw_pipeline()

prs.save(OUT)
print(OUT)
