from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("STTR_MultiTask_Architecture_Editable.pptx")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

FONT_EN = "Times New Roman"
FONT_KR = "나눔 스퀘어 네오 Bold"

BLACK = RGBColor(18, 22, 28)
MUTED = RGBColor(82, 91, 106)
GRID = RGBColor(230, 234, 240)
BORDER = RGBColor(98, 111, 132)
PANEL = RGBColor(246, 248, 251)
LIGHT_BLUE = RGBColor(232, 241, 250)
BLUE = RGBColor(75, 111, 168)
BLUE_DARK = RGBColor(48, 72, 118)
GREEN = RGBColor(213, 232, 214)
GREEN_DARK = RGBColor(87, 140, 95)
ORANGE = RGBColor(249, 225, 190)
ORANGE_DARK = RGBColor(196, 124, 48)
PURPLE = RGBColor(231, 224, 244)
PURPLE_DARK = RGBColor(107, 82, 160)
GRAY = RGBColor(226, 230, 235)
WHITE = RGBColor(255, 255, 255)
CYAN = RGBColor(90, 180, 220)
RED = RGBColor(228, 206, 207)
RED_DARK = RGBColor(165, 74, 82)


def emu(v):
    return Inches(v)


def is_korean(text):
    return any("\uac00" <= ch <= "\ud7a3" for ch in text)


def run_font(run, text, size=13, color=BLACK):
    run.font.name = FONT_KR if is_korean(text) else FONT_EN
    run.font.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = color


def add_text(text, x, y, w, h, size=13, color=BLACK, align=PP_ALIGN.CENTER):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 0.95
    r = p.add_run()
    r.text = text
    run_font(r, text, size, color)
    return box


def set_fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def set_line(shape, color=BORDER, width=0.9, dash=None):
    shape.line.color.rgb = color
    shape.line.width = Pt(width)
    if dash is not None:
        shape.line.dash_style = dash


def rounded(x, y, w, h, fill=WHITE, outline=BORDER, radius=0.06, width=0.9):
    shp = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, emu(x), emu(y), emu(w), emu(h)
    )
    set_fill(shp, fill)
    set_line(shp, outline, width)
    shp.adjustments[0] = radius
    return shp


def rect(x, y, w, h, fill=WHITE, outline=BORDER, width=0.8):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    set_fill(shp, fill)
    set_line(shp, outline, width)
    return shp


def line(x1, y1, x2, y2, color=BORDER, width=1.0, dash=None, arrow=False):
    shp = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, emu(x1), emu(y1), emu(x2), emu(y2)
    )
    set_line(shp, color, width, dash)
    if arrow:
        shp.line.end_arrowhead = True
    return shp


def oval(cx, cy, r, fill=LIGHT_BLUE, outline=BLUE_DARK, width=0.7):
    shp = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL, emu(cx - r), emu(cy - r), emu(2 * r), emu(2 * r)
    )
    set_fill(shp, fill)
    set_line(shp, outline, width)
    return shp


def polygon(points, fill, outline=BORDER, width=0.7):
    builder = slide.shapes.build_freeform(emu(points[0][0]), emu(points[0][1]))
    builder.add_line_segments([(emu(x), emu(y)) for x, y in points[1:]], close=True)
    shp = builder.convert_to_shape()
    set_fill(shp, fill)
    set_line(shp, outline, width)
    return shp


def label_box(text, x, y, w, h, fill, outline, size=12):
    shp = rounded(x, y, w, h, fill, outline, 0.08, 0.9)
    add_text(text, x + 0.04, y + 0.03, w - 0.08, h - 0.06, size, BLACK)
    return shp


def arrow_between(x1, y1, x2, y2, color=BLUE_DARK, width=1.4):
    return line(x1, y1, x2, y2, color, width, arrow=True)


def draw_skeleton(cx, cy, scale=1.0, offset=0.0):
    pts = {
        "head": (cx + 0.00 * scale + offset, cy - 0.55 * scale),
        "neck": (cx + 0.02 * scale + offset, cy - 0.33 * scale),
        "lsho": (cx - 0.24 * scale + offset, cy - 0.26 * scale),
        "rsho": (cx + 0.29 * scale + offset, cy - 0.25 * scale),
        "lel": (cx - 0.39 * scale + offset, cy + 0.02 * scale),
        "rel": (cx + 0.47 * scale + offset, cy + 0.02 * scale),
        "lw": (cx - 0.30 * scale + offset, cy + 0.28 * scale),
        "rw": (cx + 0.61 * scale + offset, cy - 0.16 * scale),
        "hip": (cx + 0.04 * scale + offset, cy + 0.08 * scale),
        "lhip": (cx - 0.15 * scale + offset, cy + 0.14 * scale),
        "rhip": (cx + 0.22 * scale + offset, cy + 0.15 * scale),
        "lk": (cx - 0.28 * scale + offset, cy + 0.55 * scale),
        "rk": (cx + 0.36 * scale + offset, cy + 0.56 * scale),
        "la": (cx - 0.43 * scale + offset, cy + 0.95 * scale),
        "ra": (cx + 0.56 * scale + offset, cy + 0.91 * scale),
    }
    bones = [
        ("head", "neck"), ("neck", "lsho"), ("neck", "rsho"), ("lsho", "lel"),
        ("lel", "lw"), ("rsho", "rel"), ("rel", "rw"), ("neck", "hip"),
        ("hip", "lhip"), ("hip", "rhip"), ("lhip", "lk"), ("rhip", "rk"),
        ("lk", "la"), ("rk", "ra"),
    ]
    for a, b in bones:
        line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], BLUE, 1.0)
    for p in pts.values():
        oval(p[0], p[1], 0.045 * scale, RGBColor(129, 165, 214), BLUE_DARK, 0.55)


def draw_frame_card(x, y, w, h, shift):
    polygon(
        [(x, y), (x + w, y), (x + w + 0.18, y + 0.15), (x + 0.18, y + 0.15)],
        RGBColor(244, 248, 252),
        RGBColor(178, 190, 207),
        0.65,
    )
    draw_skeleton(x + 0.48, y + 0.78, 0.42, shift)


def draw_input_stack():
    rounded(0.55, 1.55, 2.05, 4.80, WHITE, BORDER, 0.05, 0.9)
    add_text("Input", 1.02, 1.78, 1.10, 0.30, 16, BLUE_DARK)
    for i, (x, y) in enumerate([(0.90, 2.45), (0.80, 2.80), (0.70, 3.15)]):
        draw_frame_card(x, y, 1.20, 1.02, i * 0.015)
    add_text("T Frames", 0.84, 4.58, 1.35, 0.25, 12, MUTED)
    add_text("36 Joints", 0.84, 4.92, 1.35, 0.25, 12, MUTED)
    add_text("3D Coordinates", 0.71, 5.26, 1.62, 0.25, 12, MUTED)
    add_text("x y z", 1.05, 5.62, 0.95, 0.23, 12, BLACK)


def draw_embedding():
    rounded(3.05, 1.55, 1.95, 4.80, WHITE, BORDER, 0.05, 0.9)
    add_text("Embedding", 3.42, 1.80, 1.18, 0.28, 15, BLUE_DARK)
    label_box("Projection", 3.38, 2.62, 1.30, 0.43, LIGHT_BLUE, BLUE, 12)
    label_box("Joint PE", 3.38, 3.35, 1.30, 0.43, GREEN, GREEN_DARK, 12)
    label_box("Frame PE", 3.38, 4.08, 1.30, 0.43, PURPLE, PURPLE_DARK, 12)
    for y in [3.15, 3.88]:
        line(3.97, y, 3.97, y + 0.16, MUTED, 1.0)
        line(3.85, y + 0.08, 4.09, y + 0.08, MUTED, 1.0)
    label_box("Tokens", 3.38, 5.08, 1.30, 0.43, GRAY, BORDER, 12)
    arrow_between(4.03, 4.54, 4.03, 5.05, BLUE_DARK, 1.1)


def draw_spatial_icon(x, y):
    coords = [(x, y), (x + 0.30, y - 0.18), (x + 0.62, y), (x + 0.30, y + 0.22), (x + 0.86, y + 0.26)]
    for a, b in [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (0, 3)]:
        line(coords[a][0], coords[a][1], coords[b][0], coords[b][1], GREEN_DARK, 0.8)
    for cx, cy in coords:
        oval(cx, cy, 0.045, WHITE, GREEN_DARK, 0.65)


def draw_temporal_icon(x, y):
    for i in range(4):
        rect(x + i * 0.24, y - 0.13, 0.15, 0.26, WHITE, BLUE, 0.6)
        if i < 3:
            line(x + i * 0.24 + 0.16, y, x + (i + 1) * 0.24 - 0.02, y, BLUE, 0.75, arrow=True)


def draw_ffn_icon(x, y):
    coords = [
        (x, y - 0.16), (x, y + 0.16),
        (x + 0.32, y - 0.28), (x + 0.32, y), (x + 0.32, y + 0.28),
        (x + 0.66, y - 0.16), (x + 0.66, y + 0.16),
    ]
    edges = [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6)]
    for a, b in edges:
        line(coords[a][0], coords[a][1], coords[b][0], coords[b][1], ORANGE_DARK, 0.65)
    for cx, cy in coords:
        oval(cx, cy, 0.040, WHITE, ORANGE_DARK, 0.55)


def draw_encoder():
    rounded(5.65, 0.98, 3.10, 5.98, PANEL, BORDER, 0.04, 1.1)
    add_text("ST-TR Encoder", 6.22, 1.18, 1.95, 0.30, 16, BLUE_DARK)

    x, w = 6.10, 2.20
    blocks = [
        ("Spatial\nSelf-Attention", 2.04, GREEN, GREEN_DARK, draw_spatial_icon),
        ("Temporal\nSelf-Attention", 3.38, LIGHT_BLUE, BLUE, draw_temporal_icon),
        ("Feed-Forward\nNetwork", 4.72, ORANGE, ORANGE_DARK, draw_ffn_icon),
    ]
    for label, y, fill, outline, icon_fn in blocks:
        rounded(x, y, w, 0.76, fill, outline, 0.05, 0.95)
        add_text(label, x + 0.15, y + 0.10, 1.10, 0.50, 12, BLACK)
        icon_fn(x + 1.44, y + 0.38)

    arrow_between(7.20, 1.76, 7.20, 2.02, BLUE_DARK, 1.2)
    arrow_between(7.20, 2.82, 7.20, 3.36, BLUE_DARK, 1.2)
    arrow_between(7.20, 4.16, 7.20, 4.70, BLUE_DARK, 1.2)
    arrow_between(7.20, 5.50, 7.20, 5.93, BLUE_DARK, 1.2)

    # Residual paths, unlabeled
    line(5.92, 2.18, 5.92, 2.62, MUTED, 1.0)
    line(5.92, 2.62, 6.10, 2.62, MUTED, 1.0, arrow=True)
    line(5.92, 3.52, 5.92, 3.96, MUTED, 1.0)
    line(5.92, 3.96, 6.10, 3.96, MUTED, 1.0, arrow=True)
    line(5.92, 4.86, 5.92, 5.30, MUTED, 1.0)
    line(5.92, 5.30, 6.10, 5.30, MUTED, 1.0, arrow=True)

    # × N bracket
    line(5.35, 2.02, 5.35, 5.50, MUTED, 1.2)
    line(5.35, 2.02, 5.57, 2.02, MUTED, 1.2)
    line(5.35, 5.50, 5.57, 5.50, MUTED, 1.2)
    add_text("N Layers", 4.76, 3.55, 0.54, 0.42, 14, BLACK)

    label_box("Features", 6.58, 6.08, 1.25, 0.40, GRAY, BORDER, 12)


def draw_task_heads():
    rounded(9.38, 2.78, 1.18, 1.22, PURPLE, PURPLE_DARK, 0.06, 1.0)
    add_text("Multi-Task\nHead", 9.55, 3.05, 0.84, 0.55, 12, BLACK)

    heads = [
        ("Exercise\nClass", "9-Class", 11.02, 1.65, LIGHT_BLUE, BLUE),
        ("Phase\nClass", "3-Class", 11.02, 3.35, GREEN, GREEN_DARK),
        ("Error\nType", "Normal\nError", 11.02, 5.05, RED, RED_DARK),
    ]
    for title, sub, x, y, fill, outline in heads:
        rounded(x, y, 1.70, 1.12, fill, outline, 0.06, 1.0)
        add_text(title, x + 0.20, y + 0.16, 1.30, 0.40, 12, BLACK)
        add_text(sub, x + 0.25, y + 0.68, 1.20, 0.26, 11, MUTED)
        arrow_between(10.56, 3.39, x, y + 0.56, outline, 1.25)
    add_text("Softmax", 11.33, 6.50, 1.05, 0.22, 11, MUTED)


# Background
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = WHITE
for gx in [0.66 + 0.66 * i for i in range(19)]:
    line(gx, 0.0, gx, 7.5, GRID, 0.25)
for gy in [0.50 + 0.50 * i for i in range(14)]:
    line(0.0, gy, 13.333, gy, GRID, 0.25)

# Figure
add_text("ST-TR Multi-Task Architecture", 3.80, 0.24, 5.70, 0.36, 21, BLACK)
draw_input_stack()
draw_embedding()
draw_encoder()
draw_task_heads()

# Main arrows
arrow_between(2.60, 3.95, 3.04, 3.95, BLUE_DARK, 1.5)
arrow_between(5.00, 3.95, 5.65, 3.95, BLUE_DARK, 1.5)
arrow_between(8.75, 6.28, 9.52, 3.39, BLUE_DARK, 1.2)

# Tiny notation
add_text("Joint Tokens", 5.08, 4.12, 0.55, 0.25, 10, MUTED, PP_ALIGN.RIGHT)
add_text("Task Heads", 10.74, 0.98, 1.50, 0.28, 13, BLUE_DARK)

prs.save(OUT)
print(OUT)
