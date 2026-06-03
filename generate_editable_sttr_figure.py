from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("첨부이미지_STTR_도형피규어.pptx")

prs = Presentation()
prs.slide_width = Inches(4.0)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

bg = slide.background.fill
bg.solid()
bg.fore_color.rgb = RGBColor(255, 255, 255)

FONT = "나눔 스퀘어 네오 Bold"
BLACK = RGBColor(18, 22, 28)
LINE = RGBColor(84, 93, 108)
PALE = RGBColor(223, 232, 246)
PALE2 = RGBColor(205, 220, 239)
SIDE = RGBColor(186, 201, 222)
SIDE_DARK = RGBColor(138, 154, 180)
DARK = RGBColor(27, 38, 66)
DARK2 = RGBColor(18, 26, 47)
BLUE = RGBColor(58, 96, 160)
CYAN = RGBColor(69, 206, 237)
CYAN2 = RGBColor(88, 169, 224)
SOFT_CYAN = RGBColor(151, 218, 235)
GRAY = RGBColor(170, 174, 182)


def emu(v):
    return Inches(v)


def set_line(shape, color=LINE, width=0.8, dash=None):
    shape.line.color.rgb = color
    shape.line.width = Pt(width)
    if dash:
        shape.line.dash_style = dash


def set_fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def polygon(points, fill, line=LINE, width=0.75):
    builder = slide.shapes.build_freeform(emu(points[0][0]), emu(points[0][1]))
    builder.add_line_segments([(emu(x), emu(y)) for x, y in points[1:]], close=True)
    shp = builder.convert_to_shape()
    set_fill(shp, fill)
    set_line(shp, line, width)
    return shp


def line(x1, y1, x2, y2, color=LINE, width=0.8, dash=None, arrow=False):
    shp = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, emu(x1), emu(y1), emu(x2), emu(y2)
    )
    set_line(shp, color, width, dash)
    if arrow:
        shp.line.end_arrowhead = True
    return shp


def oval(cx, cy, r, fill=BLUE, outline=None):
    shp = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL, emu(cx - r), emu(cy - r), emu(r * 2), emu(r * 2)
    )
    set_fill(shp, fill)
    set_line(shp, outline or fill, 0.4)
    return shp


def text(txt, x, y, w, h, size=12, color=BLACK, rotate=0):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    box.rotation = rotate
    tf = box.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = txt
    r.font.name = FONT
    r.font.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = color
    return box


def map_point(x, y, w, dx, dy, u, v):
    return x + u * w + v * dx, y + v * dy


def mapped_line(x, y, w, dx, dy, p1, p2, color=BLUE, width=1.0):
    x1, y1 = map_point(x, y, w, dx, dy, *p1)
    x2, y2 = map_point(x, y, w, dx, dy, *p2)
    return line(x1, y1, x2, y2, color, width)


def mapped_dot(x, y, w, dx, dy, p, r=0.025, color=BLUE):
    px, py = map_point(x, y, w, dx, dy, *p)
    return oval(px, py, r, color)


def mapped_quad(x, y, w, dx, dy, u1, v1, u2, v2, fill, outline=None, width=0.6):
    pts = [
        map_point(x, y, w, dx, dy, u1, v1),
        map_point(x, y, w, dx, dy, u2, v1),
        map_point(x, y, w, dx, dy, u2, v2),
        map_point(x, y, w, dx, dy, u1, v2),
    ]
    return polygon(pts, fill, outline or fill, width)


def slab(x, y, w, dx, dy, thick, fill=PALE, side=SIDE, outline=LINE, grid=False):
    top = polygon(
        [(x, y), (x + w, y), (x + w + dx, y + dy), (x + dx, y + dy)],
        fill,
        outline,
        0.7,
    )
    right = polygon(
        [
            (x + w, y),
            (x + w + dx, y + dy),
            (x + w + dx, y + dy + thick),
            (x + w, y + thick),
        ],
        side,
        outline,
        0.7,
    )
    front = polygon(
        [
            (x + dx, y + dy),
            (x + w + dx, y + dy),
            (x + w + dx, y + dy + thick),
            (x + dx, y + dy + thick),
        ],
        side,
        outline,
        0.7,
    )
    if grid:
        for u in [0.18, 0.36, 0.54, 0.72, 0.90]:
            mapped_line(x, y, w, dx, dy, (u, 0.02), (u, 0.98), RGBColor(155, 166, 184), 0.35)
        for v in [0.35, 0.67]:
            mapped_line(x, y, w, dx, dy, (0.02, v), (0.98, v), RGBColor(155, 166, 184), 0.35)
    return top, right, front


def draw_pose_on_slab(x, y, w, dx, dy, shift=0.0):
    pts = {
        "head": (0.36 + shift, 0.28),
        "neck": (0.48 + shift, 0.40),
        "lh": (0.26 + shift, 0.44),
        "rh": (0.72 + shift, 0.39),
        "hip": (0.52 + shift, 0.56),
        "lk": (0.39 + shift, 0.69),
        "rk": (0.61 + shift, 0.72),
        "lf": (0.29 + shift, 0.86),
        "rf": (0.78 + shift, 0.86),
    }
    bones = [
        ("head", "neck"), ("neck", "lh"), ("neck", "rh"), ("neck", "hip"),
        ("hip", "lk"), ("hip", "rk"), ("lk", "lf"), ("rk", "rf"),
    ]
    for a, b in bones:
        mapped_line(x, y, w, dx, dy, pts[a], pts[b], BLUE, 0.75)
    for p in pts.values():
        mapped_dot(x, y, w, dx, dy, p, 0.025, BLUE)


def feature_slab(x, y, w, dx, dy, thick, top_fill, side_fill, outline=LINE):
    slab(x, y, w, dx, dy, thick, top_fill, side_fill, outline, grid=False)
    line(x, y, x + w, y, RGBColor(235, 242, 250), 0.8)
    line(x + dx, y + dy + thick, x + w + dx, y + dy + thick, SIDE_DARK, 0.7)


def draw_activation_layer(x, y, w, dx, dy, mode):
    if mode == 1:
        mapped_quad(x, y, w, dx, dy, 0.12, 0.10, 0.90, 0.86, DARK2, RGBColor(58, 74, 112), 0.5)
        for p in [(0.31, 0.28), (0.42, 0.36), (0.56, 0.32), (0.66, 0.48), (0.48, 0.60)]:
            mapped_dot(x, y, w, dx, dy, p, 0.020, CYAN)
        for p1, p2 in [
            ((0.24, 0.54), (0.66, 0.38)),
            ((0.36, 0.65), (0.76, 0.48)),
            ((0.32, 0.30), (0.58, 0.31)),
            ((0.44, 0.44), (0.62, 0.57)),
        ]:
            mapped_line(x, y, w, dx, dy, p1, p2, CYAN, 1.0)
        for p1, p2 in [
            ((0.18, 0.78), (0.82, 0.68)),
            ((0.20, 0.22), (0.80, 0.18)),
        ]:
            mapped_line(x, y, w, dx, dy, p1, p2, RGBColor(84, 112, 169), 0.7)
    elif mode == 2:
        mapped_quad(x, y, w, dx, dy, 0.10, 0.08, 0.92, 0.88, DARK2, RGBColor(53, 72, 112), 0.5)
        blocks = [
            (0.16, 0.16, 0.27, 0.72, CYAN2),
            (0.31, 0.20, 0.42, 0.82, RGBColor(62, 89, 174)),
            (0.47, 0.17, 0.61, 0.78, CYAN),
            (0.67, 0.22, 0.81, 0.82, RGBColor(46, 73, 143)),
        ]
        for u1, v1, u2, v2, c in blocks:
            mapped_quad(x, y, w, dx, dy, u1, v1, u2, v2, c, c, 0.35)
        for p1, p2 in [
            ((0.12, 0.12), (0.92, 0.86)),
            ((0.18, 0.82), (0.86, 0.12)),
            ((0.04, 0.48), (0.78, 0.92)),
        ]:
            mapped_line(x, y, w, dx, dy, p1, p2, RGBColor(104, 180, 227), 0.8)
    elif mode == 3:
        mapped_quad(x, y, w, dx, dy, 0.13, 0.12, 0.88, 0.84, RGBColor(144, 205, 231), BLUE, 0.55)
        mapped_quad(x, y, w, dx, dy, 0.22, 0.22, 0.79, 0.74, RGBColor(177, 222, 238), RGBColor(112, 151, 212), 0.65)
        mapped_quad(x, y, w, dx, dy, 0.31, 0.32, 0.70, 0.65, RGBColor(206, 232, 244), RGBColor(100, 141, 204), 0.65)
        for v in [0.36, 0.50, 0.64]:
            mapped_line(x, y, w, dx, dy, (0.26, v), (0.75, v), RGBColor(118, 164, 214), 0.45)
        for u in [0.38, 0.52, 0.66]:
            mapped_line(x, y, w, dx, dy, (u, 0.26), (u, 0.72), RGBColor(118, 164, 214), 0.45)


# Upper input sequence
top_x = 0.72
top_y = 0.28
w = 1.68
dx = 0.45
dy = 0.34
thick = 0.20
ys = [top_y, top_y + 0.48, top_y + 0.96, top_y + 1.44]
for idx, y in enumerate(ys):
    slab(top_x, y, w, dx, dy, thick, fill=PALE, side=SIDE, outline=LINE, grid=(idx == 0))
    draw_pose_on_slab(top_x, y, w, dx, dy, shift=(-0.02 + idx * 0.01))

text("×", 0.20, ys[0] - 0.04, 0.24, 0.22, size=13)
text("<", 0.20, ys[1] - 0.04, 0.24, 0.22, size=13)
text("N", 0.21, ys[2] - 0.04, 0.24, 0.22, size=13)

brace_x = top_x + w + dx + 0.25
line(brace_x, ys[0] + 0.27, brace_x, ys[-1] + dy + 0.03, RGBColor(108, 115, 124), 0.75, MSO_LINE_DASH_STYLE.DASH)
for y in [ys[0] + 0.27, ys[1] + 0.27, ys[2] + 0.27, ys[-1] + dy + 0.03]:
    line(brace_x - 0.14, y, brace_x, y, RGBColor(108, 115, 124), 0.75, MSO_LINE_DASH_STYLE.DASH)

# Down arrow
arrow = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.DOWN_ARROW, emu(1.52), emu(2.63), emu(0.55), emu(0.58))
set_fill(arrow, RGBColor(185, 189, 197))
set_line(arrow, RGBColor(115, 120, 130), 0.7)

# Lower feature stack
fx = 0.55
fw = 2.15
fdx = 0.58
fdy = 0.43
ft = 0.24
feature_ys = [3.32, 4.17, 5.02, 5.87]

feature_slab(fx, feature_ys[0], fw, fdx, fdy, ft, DARK, RGBColor(52, 64, 95))
draw_activation_layer(fx, feature_ys[0], fw, fdx, fdy, 1)

feature_slab(fx, feature_ys[1], fw, fdx, fdy, ft, RGBColor(31, 47, 82), RGBColor(57, 71, 107))
draw_activation_layer(fx, feature_ys[1], fw, fdx, fdy, 2)

feature_slab(fx, feature_ys[2], fw, fdx, fdy, ft, RGBColor(180, 223, 238), RGBColor(130, 174, 205))
draw_activation_layer(fx, feature_ys[2], fw, fdx, fdy, 3)

feature_slab(fx, feature_ys[3], fw, fdx, fdy, ft, RGBColor(203, 220, 235), RGBColor(176, 197, 217))
mapped_quad(fx, feature_ys[3], fw, fdx, fdy, 0.05, 0.08, 0.95, 0.90, RGBColor(203, 220, 235), RGBColor(103, 117, 138), 0.45)

# Thin edge highlights between lower layers
for y in feature_ys[:3]:
    line(fx + 0.02, y + fdy + ft + 0.03, fx + fw + fdx - 0.02, y + fdy + ft + 0.03, RGBColor(226, 236, 245), 0.55)

prs.save(OUT)
print(OUT)
