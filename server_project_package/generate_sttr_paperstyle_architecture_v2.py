from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("STTR_PaperStyle_Architecture_Editable_v2.pptx")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

FONT_EN = "Times New Roman"
FONT_KR = "나눔 스퀘어 네오 Bold"

BLACK = RGBColor(18, 22, 29)
MUTED = RGBColor(78, 87, 102)
BORDER = RGBColor(48, 56, 70)
OUTLINE = RGBColor(78, 91, 112)
WHITE = RGBColor(255, 255, 255)
BG = RGBColor(252, 252, 252)
PANEL = RGBColor(247, 249, 252)
BLUE = RGBColor(43, 92, 151)
BLUE_FILL = RGBColor(220, 237, 251)
GREEN = RGBColor(86, 137, 88)
GREEN_FILL = RGBColor(222, 239, 219)
ORANGE = RGBColor(194, 118, 44)
ORANGE_FILL = RGBColor(253, 230, 200)
PINK = RGBColor(191, 96, 143)
PINK_FILL = RGBColor(247, 221, 236)
PURPLE = RGBColor(107, 82, 160)
PURPLE_FILL = RGBColor(235, 228, 248)
RED = RGBColor(179, 78, 87)
RED_FILL = RGBColor(244, 222, 224)
GRAY_FILL = RGBColor(233, 238, 244)
GRAY_LINE = RGBColor(145, 157, 174)
LAYER_TOP = RGBColor(243, 248, 253)
LAYER_SIDE = RGBColor(201, 215, 232)
LAYER_EDGE = RGBColor(148, 164, 187)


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


def text_in(shape, text, size=10, color=BLACK):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.035)
    tf.margin_right = Inches(0.035)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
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
    return shape


def text_label(text, x, y, w, h, size=9, color=BLACK):
    shp = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    tf = shp.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.01)
    tf.margin_right = Inches(0.01)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    for i, line_text in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.88
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = line_text
        r.font.name = font_for(line_text)
        r.font.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return shp


def box(text, x, y, w, h, fill_color=WHITE, line_color=OUTLINE, size=10, radius=0.035, lw=0.8, dash=None):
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


def rect(text, x, y, w, h, fill_color=WHITE, line_color=OUTLINE, size=9, lw=0.7):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    fill(shp, fill_color)
    stroke(shp, line_color, lw)
    if text:
        text_in(shp, text, size)
    return shp


def oval(cx, cy, r, fill_color=WHITE, line_color=OUTLINE, lw=0.65):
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


def arrow(x1, y1, x2, y2, color=BLUE, width=0.9):
    return line(x1, y1, x2, y2, color, width, True)


def elbow(points, color=BLUE, width=0.85, arrow_end=True):
    for i in range(len(points) - 1):
        line(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1], color, width, arrow=(arrow_end and i == len(points) - 2))


def polygon(points, fill_color=WHITE, line_color=OUTLINE, lw=0.65):
    builder = slide.shapes.build_freeform(emu(points[0][0]), emu(points[0][1]))
    builder.add_line_segments([(emu(x), emu(y)) for x, y in points[1:]], close=True)
    shp = builder.convert_to_shape()
    fill(shp, fill_color)
    stroke(shp, line_color, lw)
    return shp


def map_point(x, y, w, dx, dy, u, v):
    return x + u * w + v * dx, y + v * dy


def mapped_line(x, y, w, dx, dy, p1, p2, color=BLUE, width=0.5):
    x1, y1 = map_point(x, y, w, dx, dy, *p1)
    x2, y2 = map_point(x, y, w, dx, dy, *p2)
    return line(x1, y1, x2, y2, color, width)


def mapped_dot(x, y, w, dx, dy, p, r=0.020):
    px, py = map_point(x, y, w, dx, dy, *p)
    return oval(px, py, r, RGBColor(142, 179, 223), BLUE, 0.35)


def slab(x, y, w, dx, dy, thick, top=LAYER_TOP):
    polygon([(x, y), (x + w, y), (x + w + dx, y + dy), (x + dx, y + dy)], top, LAYER_EDGE, 0.55)
    polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + dy + thick), (x + w, y + thick)], LAYER_SIDE, LAYER_EDGE, 0.55)
    polygon([(x + dx, y + dy), (x + w + dx, y + dy), (x + w + dx, y + dy + thick), (x + dx, y + dy + thick)], RGBColor(188, 205, 226), LAYER_EDGE, 0.55)


def draw_pose_on_slab(x, y, w, dx, dy, shift=0.0):
    pts = {
        "h": (0.38 + shift, 0.25), "n": (0.48 + shift, 0.38),
        "ls": (0.28 + shift, 0.44), "rs": (0.70 + shift, 0.42),
        "le": (0.20 + shift, 0.62), "re": (0.78 + shift, 0.60),
        "p": (0.50 + shift, 0.60),
        "lk": (0.35 + shift, 0.78), "rk": (0.62 + shift, 0.78),
        "lf": (0.24 + shift, 0.94), "rf": (0.78 + shift, 0.92),
    }
    for a, b in [("h", "n"), ("n", "ls"), ("n", "rs"), ("ls", "le"), ("rs", "re"), ("n", "p"), ("p", "lk"), ("p", "rk"), ("lk", "lf"), ("rk", "rf")]:
        mapped_line(x, y, w, dx, dy, pts[a], pts[b], BLUE, 0.42)
    for p in pts.values():
        mapped_dot(x, y, w, dx, dy, p, 0.014)


def draw_input_stack(x, y):
    w, dx, dy, th = 1.30, 0.34, 0.22, 0.11
    for i in range(4):
        yy = y + i * 0.34
        xx = x + i * 0.05
        slab(xx, yy, w, dx, dy, th)
        draw_pose_on_slab(xx, yy, w, dx, dy, (i - 1.5) * 0.012)


def draw_spatial_icon(x, y):
    pts = [(x, y), (x + 0.28, y - 0.17), (x + 0.56, y), (x + 0.28, y + 0.20), (x + 0.78, y + 0.22)]
    for a, b in [(0, 1), (1, 2), (1, 3), (0, 3), (2, 4), (3, 4)]:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], GREEN, 0.48)
    for px, py in pts:
        oval(px, py, 0.032, WHITE, GREEN, 0.45)


def draw_temporal_icon(x, y):
    for i in range(5):
        rect("", x + i * 0.16, y - 0.10, 0.10, 0.20, WHITE, BLUE, 0, 0.45)
        if i < 4:
            line(x + i * 0.16 + 0.10, y, x + (i + 1) * 0.16 - 0.02, y, BLUE, 0.40, True)


def draw_ffn_icon(x, y):
    pts = [
        (x, y - 0.13), (x, y + 0.13),
        (x + 0.25, y - 0.23), (x + 0.25, y), (x + 0.25, y + 0.23),
        (x + 0.52, y - 0.13), (x + 0.52, y + 0.13),
    ]
    for a, b in [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6)]:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], ORANGE, 0.42)
    for px, py in pts:
        oval(px, py, 0.028, WHITE, ORANGE, 0.42)


def module_block(label, x, y, fill_color, line_color, icon_fn):
    box("", x, y, 2.20, 0.58, fill_color, line_color, 10, 0.025, 0.75)
    text_label(label, x + 0.12, y + 0.13, 0.80, 0.32, 9)
    icon_fn(x + 1.18, y + 0.29)


def output_box(title, rows, x, y, fill_color, line_color):
    box("", x, y, 1.75, 1.10, WHITE, line_color, 10, 0.025, 0.85)
    rect(title, x, y, 1.75, 0.36, fill_color, line_color, 10, 0.7)
    text_label(rows, x + 0.08, y + 0.43, 1.59, 0.58, 7.5, BLACK)


def build_figure():
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    box("ST-TR Multi-Task Transformer", 4.00, 0.34, 5.35, 0.42, WHITE, WHITE, 17, 0.01, 0)

    # Input: centered 3D sequence stack.
    box("", 0.62, 2.05, 2.20, 3.40, WHITE, OUTLINE, 12, 0.035, 0.9)
    box("Input", 1.18, 2.26, 1.04, 0.30, WHITE, WHITE, 13, 0.01, 0)
    draw_input_stack(0.90, 2.88)
    box("T x 36 x 3", 1.10, 4.88, 1.22, 0.30, GRAY_FILL, GRAY_LINE, 10, 0.025, 0.55)

    # Embedding and positional encoding.
    box("Embedding", 3.35, 3.32, 1.42, 0.42, BLUE_FILL, BLUE, 10, 0.025, 0.75)
    box("Joint PE", 3.12, 4.10, 0.90, 0.34, GREEN_FILL, GREEN, 9, 0.025, 0.65)
    box("Frame PE", 4.14, 4.10, 0.90, 0.34, GREEN_FILL, GREEN, 9, 0.025, 0.65)
    oval(4.98, 3.52, 0.14, WHITE, OUTLINE, 0.65)
    line(4.91, 3.52, 5.05, 3.52, OUTLINE, 0.55)
    line(4.98, 3.45, 4.98, 3.59, OUTLINE, 0.55)

    # Encoder.
    box("", 5.80, 1.26, 3.10, 5.00, PANEL, BORDER, 12, 0.025, 0.9, MSO_LINE_DASH_STYLE.DASH)
    box("Encoder", 6.58, 1.45, 1.52, 0.30, WHITE, GRAY_LINE, 10, 0.020, 0.55)
    box("", 6.17, 1.92, 2.36, 3.86, WHITE, GRAY_LINE, 10, 0.025, 0.7, MSO_LINE_DASH_STYLE.DASH)

    # N-layer bracket, outside all blocks.
    line(5.53, 2.28, 5.53, 5.42, BORDER, 0.75)
    line(5.53, 2.28, 5.68, 2.28, BORDER, 0.75)
    line(5.53, 5.42, 5.68, 5.42, BORDER, 0.75)
    box("N x", 5.25, 3.58, 0.42, 0.34, WHITE, GRAY_LINE, 10, 0.020, 0.55)

    # Bottom-to-top ST block.
    module_block("Spatial\nAttn", 6.45, 4.86, GREEN_FILL, GREEN, draw_spatial_icon)
    box("Add & Norm", 6.72, 4.39, 1.62, 0.30, BLUE_FILL, BLUE, 8.5, 0.020, 0.65)
    module_block("Temporal\nAttn", 6.45, 3.62, ORANGE_FILL, ORANGE, draw_temporal_icon)
    box("Add & Norm", 6.72, 3.15, 1.62, 0.30, BLUE_FILL, BLUE, 8.5, 0.020, 0.65)
    module_block("FFN", 6.45, 2.38, PINK_FILL, PINK, draw_ffn_icon)
    box("Add & Norm", 6.72, 1.91, 1.62, 0.30, BLUE_FILL, BLUE, 8.5, 0.020, 0.65)
    box("Features", 6.86, 1.02, 1.35, 0.34, GRAY_FILL, GRAY_LINE, 10, 0.025, 0.65)

    # Encoder internal arrows through center gaps.
    arrow(7.55, 5.68, 7.55, 5.44, BLUE, 0.75)
    arrow(7.55, 4.86, 7.55, 4.69, BLUE, 0.75)
    arrow(7.55, 4.39, 7.55, 4.20, BLUE, 0.75)
    arrow(7.55, 3.62, 7.55, 3.45, BLUE, 0.75)
    arrow(7.55, 3.15, 7.55, 2.96, BLUE, 0.75)
    arrow(7.55, 2.38, 7.55, 2.21, BLUE, 0.75)
    arrow(7.55, 1.91, 7.55, 1.36, BLUE, 0.75)

    # Residual paths inside ST block, kept on left margin.
    for y1, y2 in [(5.14, 4.54), (3.90, 3.30), (2.66, 2.06)]:
        elbow([(6.23, y1), (6.13, y1), (6.13, y2), (6.70, y2)], BORDER, 0.48, True)

    # Multi-task head and outputs.
    box("Multi-Task\nHead", 9.62, 3.28, 1.18, 0.86, PURPLE_FILL, PURPLE, 10, 0.035, 0.85)
    output_box("Exercise", "Air / Front / Overhead\nShoulder / Push / Jerk\nDeadlift / SDHP / MBC", 11.15, 1.72, BLUE_FILL, BLUE)
    output_box("Phase", "Preparation\nExecution\nRecovery", 11.15, 3.18, GREEN_FILL, GREEN)
    output_box("Error", "Normal\nChest-Hip\nKnee / Back", 11.15, 4.64, RED_FILL, RED)

    # Main routes.
    arrow(2.82, 3.78, 3.35, 3.53, BLUE, 0.85)
    elbow([(3.57, 4.10), (3.57, 3.84), (4.84, 3.52)], GREEN, 0.68, True)
    elbow([(4.59, 4.10), (4.59, 3.84), (4.84, 3.52)], GREEN, 0.68, True)
    arrow(4.77, 3.53, 4.84, 3.52, BLUE, 0.75)
    arrow(5.12, 3.52, 6.45, 5.15, BLUE, 0.85)
    arrow(8.21, 1.19, 9.62, 3.71, BLUE, 0.78)
    elbow([(10.80, 3.71), (10.98, 3.71), (10.98, 2.27), (11.15, 2.27)], BLUE, 0.72, True)
    arrow(10.80, 3.71, 11.15, 3.73, GREEN, 0.72)
    elbow([(10.80, 3.71), (10.98, 3.71), (10.98, 5.19), (11.15, 5.19)], RED, 0.72, True)


build_figure()
prs.save(OUT)
print(OUT)
