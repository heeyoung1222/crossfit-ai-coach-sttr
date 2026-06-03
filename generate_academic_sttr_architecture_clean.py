from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("STTR_MultiTask_Architecture_Editable_수정본.pptx")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

FONT_EN = "Times New Roman"
FONT_KR = "나눔 스퀘어 네오 Bold"

BLACK = RGBColor(18, 22, 28)
MUTED = RGBColor(80, 90, 106)
BORDER = RGBColor(92, 106, 128)
WHITE = RGBColor(255, 255, 255)
BG = RGBColor(249, 250, 252)
PANEL = RGBColor(246, 248, 251)
BLUE = RGBColor(73, 107, 164)
BLUE_DARK = RGBColor(45, 68, 112)
BLUE_FILL = RGBColor(229, 240, 251)
GREEN = RGBColor(86, 139, 92)
GREEN_FILL = RGBColor(219, 238, 220)
ORANGE = RGBColor(195, 120, 45)
ORANGE_FILL = RGBColor(252, 229, 197)
PURPLE = RGBColor(104, 82, 160)
PURPLE_FILL = RGBColor(235, 228, 247)
RED = RGBColor(166, 76, 85)
RED_FILL = RGBColor(238, 217, 218)
GRAY_FILL = RGBColor(229, 234, 240)
GRAY_LINE = RGBColor(148, 158, 174)


def emu(value):
    return Inches(value)


def font_for(text):
    return FONT_KR if any("\uac00" <= ch <= "\ud7a3" for ch in text) else FONT_EN


def apply_text(shape, text, size=13, color=BLACK, align=PP_ALIGN.CENTER):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        p.line_spacing = 0.92
        run = p.add_run()
        run.text = line
        run.font.name = font_for(line)
        run.font.bold = True
        run.font.size = Pt(size)
        run.font.color.rgb = color
    return shape


def textbox(text, x, y, w, h, size=13, color=BLACK, align=PP_ALIGN.CENTER):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    return apply_text(box, text, size, color, align)


def fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def stroke(shape, color=BORDER, width=0.9):
    shape.line.color.rgb = color
    shape.line.width = Pt(width)


def rounded(x, y, w, h, fill_color=WHITE, line_color=BORDER, radius=0.06, width=0.9):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        emu(x), emu(y), emu(w), emu(h)
    )
    fill(shape, fill_color)
    stroke(shape, line_color, width)
    shape.adjustments[0] = radius
    return shape


def rect(x, y, w, h, fill_color=WHITE, line_color=BORDER, width=0.8):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        emu(x), emu(y), emu(w), emu(h)
    )
    fill(shape, fill_color)
    stroke(shape, line_color, width)
    return shape


def oval(cx, cy, r, fill_color=BLUE_FILL, line_color=BLUE_DARK, width=0.65):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL,
        emu(cx - r), emu(cy - r), emu(2 * r), emu(2 * r)
    )
    fill(shape, fill_color)
    stroke(shape, line_color, width)
    return shape


def line(x1, y1, x2, y2, color=BORDER, width=1.0, arrow=False):
    shape = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        emu(x1), emu(y1), emu(x2), emu(y2)
    )
    stroke(shape, color, width)
    if arrow:
        shape.line.end_arrowhead = True
    return shape


def polygon(points, fill_color=WHITE, line_color=BORDER, width=0.65):
    builder = slide.shapes.build_freeform(emu(points[0][0]), emu(points[0][1]))
    builder.add_line_segments([(emu(x), emu(y)) for x, y in points[1:]], close=True)
    shape = builder.convert_to_shape()
    fill(shape, fill_color)
    stroke(shape, line_color, width)
    return shape


def pill(text, x, y, w, h, fill_color, line_color, size=12):
    shape = rounded(x, y, w, h, fill_color, line_color, 0.08, 0.9)
    apply_text(shape, text, size)
    return shape


def arrow(x1, y1, x2, y2, color=BLUE_DARK, width=1.35):
    return line(x1, y1, x2, y2, color, width, True)


def elbow(points, color=BLUE_DARK, width=1.15, final_arrow=True):
    for i in range(len(points) - 1):
        line(
            points[i][0], points[i][1], points[i + 1][0], points[i + 1][1],
            color, width, arrow=(final_arrow and i == len(points) - 2)
        )


def draw_skeleton(cx, cy, s=1.0):
    pts = {
        "head": (cx, cy - 0.60 * s),
        "neck": (cx + 0.03 * s, cy - 0.38 * s),
        "lsho": (cx - 0.25 * s, cy - 0.30 * s),
        "rsho": (cx + 0.30 * s, cy - 0.30 * s),
        "lel": (cx - 0.40 * s, cy - 0.02 * s),
        "rel": (cx + 0.48 * s, cy - 0.02 * s),
        "lw": (cx - 0.32 * s, cy + 0.25 * s),
        "rw": (cx + 0.62 * s, cy - 0.18 * s),
        "hip": (cx + 0.03 * s, cy + 0.05 * s),
        "lhip": (cx - 0.15 * s, cy + 0.13 * s),
        "rhip": (cx + 0.23 * s, cy + 0.13 * s),
        "lk": (cx - 0.29 * s, cy + 0.53 * s),
        "rk": (cx + 0.37 * s, cy + 0.53 * s),
        "la": (cx - 0.42 * s, cy + 0.91 * s),
        "ra": (cx + 0.56 * s, cy + 0.88 * s),
    }
    bones = [
        ("head", "neck"), ("neck", "lsho"), ("neck", "rsho"),
        ("lsho", "lel"), ("lel", "lw"), ("rsho", "rel"), ("rel", "rw"),
        ("neck", "hip"), ("hip", "lhip"), ("hip", "rhip"),
        ("lhip", "lk"), ("rhip", "rk"), ("lk", "la"), ("rk", "ra"),
    ]
    for a, b in bones:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], BLUE, 0.85)
    for px, py in pts.values():
        oval(px, py, 0.040 * s, RGBColor(125, 164, 215), BLUE_DARK, 0.55)


def draw_frame(x, y, w, h, offset=0.0):
    polygon(
        [(x, y), (x + w, y), (x + w + 0.17, y + 0.13), (x + 0.17, y + 0.13)],
        RGBColor(246, 249, 253), RGBColor(181, 192, 209), 0.55
    )
    draw_skeleton(x + 0.54 + offset, y + 0.77, 0.37)


def draw_spatial_icon(x, y):
    pts = [(x, y), (x + 0.24, y - 0.17), (x + 0.50, y), (x + 0.24, y + 0.20), (x + 0.72, y + 0.22)]
    for a, b in [(0, 1), (1, 2), (1, 3), (3, 4), (2, 4), (0, 3)]:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], GREEN, 0.65)
    for px, py in pts:
        oval(px, py, 0.040, WHITE, GREEN, 0.55)


def draw_temporal_icon(x, y):
    for i in range(4):
        rect(x + i * 0.22, y - 0.12, 0.13, 0.24, WHITE, BLUE, 0.55)
        if i < 3:
            line(x + i * 0.22 + 0.14, y, x + (i + 1) * 0.22 - 0.02, y, BLUE, 0.55, True)


def draw_ffn_icon(x, y):
    pts = [
        (x, y - 0.14), (x, y + 0.14),
        (x + 0.28, y - 0.25), (x + 0.28, y), (x + 0.28, y + 0.25),
        (x + 0.58, y - 0.14), (x + 0.58, y + 0.14),
    ]
    edges = [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6)]
    for a, b in edges:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], ORANGE, 0.55)
    for px, py in pts:
        oval(px, py, 0.036, WHITE, ORANGE, 0.50)


def input_panel():
    rounded(0.55, 1.38, 2.10, 5.35, WHITE, BORDER, 0.04, 1.0)
    textbox("Input", 1.05, 1.70, 1.10, 0.34, 17, BLUE_DARK)
    draw_frame(0.92, 2.38, 1.18, 0.98, -0.03)
    draw_frame(0.82, 2.75, 1.18, 0.98, 0.00)
    draw_frame(0.72, 3.12, 1.18, 0.98, 0.03)
    textbox("T Frames", 0.90, 4.72, 1.40, 0.23, 12, MUTED)
    textbox("36 Joints", 0.90, 5.10, 1.40, 0.23, 12, MUTED)
    textbox("3D Coordinates", 0.82, 5.48, 1.55, 0.23, 12, MUTED)
    textbox("x  y  z", 1.05, 5.92, 1.05, 0.22, 13, BLACK)


def embedding_panel():
    rounded(3.02, 1.38, 2.05, 5.35, WHITE, BORDER, 0.04, 1.0)
    textbox("Embedding", 3.23, 1.70, 1.62, 0.34, 16, BLUE_DARK)
    items = [
        ("Projection", 2.68, BLUE_FILL, BLUE),
        ("Joint PE", 3.48, GREEN_FILL, GREEN),
        ("Frame PE", 4.28, PURPLE_FILL, PURPLE),
        ("Tokens", 5.32, GRAY_FILL, GRAY_LINE),
    ]
    for label, y, fc, lc in items:
        pill(label, 3.38, y, 1.32, 0.42, fc, lc, 12)
    textbox("+", 3.86, 3.13, 0.34, 0.25, 18, MUTED)
    textbox("+", 3.86, 3.93, 0.34, 0.25, 18, MUTED)
    arrow(4.04, 4.72, 4.04, 5.30, BLUE_DARK, 1.15)


def encoder_panel():
    rounded(5.62, 0.92, 3.38, 6.05, PANEL, BORDER, 0.04, 1.1)
    textbox("ST-TR Encoder", 6.30, 1.18, 2.05, 0.34, 17, BLUE_DARK)
    # N Layers badge inside encoder, away from arrows.
    pill("N Layers", 5.88, 3.44, 0.66, 0.52, WHITE, GRAY_LINE, 12)

    blocks = [
        ("Spatial\nSelf-Attn", 2.12, GREEN_FILL, GREEN, draw_spatial_icon),
        ("Temporal\nSelf-Attn", 3.52, BLUE_FILL, BLUE, draw_temporal_icon),
        ("FFN", 4.92, ORANGE_FILL, ORANGE, draw_ffn_icon),
    ]
    for label, y, fc, lc, icon in blocks:
        rounded(6.68, y, 1.95, 0.78, fc, lc, 0.04, 0.9)
        textbox(label, 6.80, y + 0.13, 0.95, 0.48, 12, BLACK)
        icon(7.82, y + 0.39)
    arrow(7.66, 1.76, 7.66, 2.10, BLUE_DARK, 1.15)
    arrow(7.66, 2.90, 7.66, 3.50, BLUE_DARK, 1.15)
    arrow(7.66, 4.30, 7.66, 4.90, BLUE_DARK, 1.15)
    arrow(7.66, 5.70, 7.66, 6.12, BLUE_DARK, 1.15)
    pill("Features", 7.03, 6.14, 1.26, 0.42, GRAY_FILL, GRAY_LINE, 12)


def task_panel():
    rounded(9.58, 3.12, 1.22, 1.02, PURPLE_FILL, PURPLE, 0.06, 1.0)
    textbox("Multi-Task\nHead", 9.75, 3.34, 0.88, 0.47, 12, BLACK)

    tasks = [
        ("Exercise\nClass", "9-Class", 11.18, 1.46, BLUE_FILL, BLUE),
        ("Phase\nClass", "3-Class", 11.18, 3.18, GREEN_FILL, GREEN),
        ("Error\nType", "Normal\nError", 11.18, 4.90, RED_FILL, RED),
    ]
    for title, sub, x, y, fc, lc in tasks:
        rounded(x, y, 1.72, 1.14, fc, lc, 0.05, 1.0)
        textbox(title, x + 0.22, y + 0.20, 1.28, 0.38, 12, BLACK)
        textbox(sub, x + 0.26, y + 0.72, 1.20, 0.25, 11, MUTED)
    pill("Task Heads", 11.24, 0.88, 1.45, 0.34, WHITE, GRAY_LINE, 13)
    pill("Softmax", 11.50, 6.24, 0.98, 0.30, WHITE, GRAY_LINE, 11)


# Background
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = BG
rect(0.18, 0.16, 12.98, 7.18, WHITE, RGBColor(229, 233, 239), 0.6)
textbox("ST-TR Multi-Task Architecture", 3.92, 0.44, 5.50, 0.38, 22, BLACK)

input_panel()
embedding_panel()
encoder_panel()
task_panel()

# Clean external routes, all anchored at box edges.
arrow(2.65, 4.05, 3.02, 4.05, BLUE_DARK, 1.25)
arrow(5.07, 4.05, 5.62, 4.05, BLUE_DARK, 1.25)
arrow(9.00, 3.63, 9.58, 3.63, BLUE_DARK, 1.25)

# Task branches. Lines run only through the open space between head and task boxes.
line(10.80, 3.63, 10.96, 3.63, BLUE_DARK, 1.2)
elbow([(10.96, 3.63), (10.96, 2.03), (11.18, 2.03)], BLUE, 1.15, True)
elbow([(10.96, 3.63), (11.18, 3.75)], GREEN, 1.15, True)
elbow([(10.96, 3.63), (10.96, 5.47), (11.18, 5.47)], RED, 1.15, True)

prs.save(OUT)
print(OUT)
