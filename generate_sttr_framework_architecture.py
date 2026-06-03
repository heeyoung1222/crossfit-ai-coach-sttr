from pathlib import Path
from re import finditer

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
PERSON_IMAGE = max(
    Path(r"C:/Users/jungheeyoung/Downloads").glob("*removebg-preview.png"),
    key=lambda p: p.stat().st_mtime,
)
OUT = ROOT / "STTR_프레임워크_아키텍처_도형.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])

FONT_KR = "나눔 스퀘어 네오 Bold"
FONT_EN = "Times New Roman"

BLACK = RGBColor(10, 12, 16)
GRID = RGBColor(224, 229, 237)
BORDER = RGBColor(118, 126, 139)
PANEL = RGBColor(239, 246, 252)
PANEL2 = RGBColor(227, 237, 247)
BLUE = RGBColor(74, 103, 151)
BLUE_DARK = RGBColor(53, 78, 121)
BLUE_LIGHT = RGBColor(111, 138, 181)
GRAY = RGBColor(226, 226, 224)
GRAY_DARK = RGBColor(172, 174, 176)
WHITE = RGBColor(255, 255, 255)
CYAN = RGBColor(88, 204, 235)
NAVY = RGBColor(33, 47, 78)
PALE = RGBColor(216, 226, 241)
SIDE = RGBColor(183, 199, 220)


def emu(v):
    return Inches(v)


def has_kr(s):
    return any("\uac00" <= ch <= "\ud7a3" for ch in s)


def chunks_by_font(text):
    if not text:
        return []
    chunks = []
    buf = text[0]
    mode = "kr" if has_kr(text[0]) else "en"
    for ch in text[1:]:
        m = "kr" if has_kr(ch) else "en"
        if ch in " \n·,./:-()&×":
            m = mode
        if m == mode:
            buf += ch
        else:
            chunks.append((buf, mode))
            buf = ch
            mode = m
    chunks.append((buf, mode))
    return chunks


def set_run(run, mode, size, color=BLACK):
    run.font.name = FONT_KR if mode == "kr" else FONT_EN
    run.font.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = color


def mixed_text(shape, text, size=10, color=BLACK, align=PP_ALIGN.CENTER):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        p.line_spacing = 0.95
        for chunk, mode in chunks_by_font(line):
            r = p.add_run()
            r.text = chunk
            set_run(r, mode, size, color)
    return shape


def add_text(text, x, y, w, h, size=10, color=BLACK, align=PP_ALIGN.CENTER):
    box = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    mixed_text(box, text, size, color, align)
    return box


def set_line(shape, color=BORDER, width=0.8, dash=None):
    shape.line.color.rgb = color
    shape.line.width = Pt(width)
    if dash is not None:
        shape.line.dash_style = dash


def set_fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color


def rounded_rect(x, y, w, h, fill=PANEL, line=BORDER, radius=0.08, lw=0.9):
    shp = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, emu(x), emu(y), emu(w), emu(h)
    )
    set_fill(shp, fill)
    set_line(shp, line, lw)
    shp.adjustments[0] = radius
    return shp


def rect(x, y, w, h, fill=PANEL, line=BORDER, lw=0.8):
    shp = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    set_fill(shp, fill)
    set_line(shp, line, lw)
    return shp


def line(x1, y1, x2, y2, color=BORDER, width=0.8, dash=None, arrow=False):
    shp = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(x1), emu(y1), emu(x2), emu(y2))
    set_line(shp, color, width, dash)
    if arrow:
        shp.line.end_arrowhead = True
    return shp


def oval(cx, cy, r, fill=BLUE_LIGHT, outline=BLUE_DARK, width=0.7):
    shp = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.OVAL, emu(cx - r), emu(cy - r), emu(2 * r), emu(2 * r)
    )
    set_fill(shp, fill)
    set_line(shp, outline, width)
    return shp


def polygon(points, fill, outline=BORDER, lw=0.65):
    builder = slide.shapes.build_freeform(emu(points[0][0]), emu(points[0][1]))
    builder.add_line_segments([(emu(x), emu(y)) for x, y in points[1:]], close=True)
    shp = builder.convert_to_shape()
    set_fill(shp, fill)
    set_line(shp, outline, lw)
    return shp


def add_header(panel_x, panel_y, panel_w, text):
    hdr = rounded_rect(panel_x + 0.16, panel_y + 0.13, panel_w - 0.32, 0.55, BLUE, BLUE_DARK, 0.08, 0.5)
    mixed_text(hdr, text, 8, WHITE)
    return hdr


def panel(x, y, w, h, header):
    rounded_rect(x, y, w, h, PANEL, BORDER, 0.06, 1.0)
    add_header(x, y, w, header)


def small_label_box(text, x, y, w, h, size=8):
    shp = rounded_rect(x, y, w, h, GRAY, GRAY_DARK, 0.05, 0.45)
    mixed_text(shp, text, size, BLACK)
    return shp


def map_point(x, y, w, dx, dy, u, v):
    return x + u * w + v * dx, y + v * dy


def mapped_line(x, y, w, dx, dy, p1, p2, color=BLUE_DARK, width=0.75):
    x1, y1 = map_point(x, y, w, dx, dy, *p1)
    x2, y2 = map_point(x, y, w, dx, dy, *p2)
    return line(x1, y1, x2, y2, color, width)


def mapped_dot(x, y, w, dx, dy, p, r=0.015, color=BLUE_LIGHT):
    px, py = map_point(x, y, w, dx, dy, *p)
    return oval(px, py, r, color, BLUE_DARK, 0.35)


def slab(x, y, w, dx, dy, thick, fill=PALE, side=SIDE, outline=BORDER, grid=False):
    polygon([(x, y), (x + w, y), (x + w + dx, y + dy), (x + dx, y + dy)], fill, outline, 0.55)
    polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + dy + thick), (x + w, y + thick)], side, outline, 0.55)
    polygon([(x + dx, y + dy), (x + w + dx, y + dy), (x + w + dx, y + dy + thick), (x + dx, y + dy + thick)], side, outline, 0.55)
    if grid:
        for u in [0.20, 0.40, 0.60, 0.80]:
            mapped_line(x, y, w, dx, dy, (u, 0.03), (u, 0.98), RGBColor(154, 163, 178), 0.25)
        for v in [0.35, 0.67]:
            mapped_line(x, y, w, dx, dy, (0.02, v), (0.98, v), RGBColor(154, 163, 178), 0.25)


def draw_tiny_pose(x, y, w, dx, dy, shift=0):
    pts = {
        "head": (0.35 + shift, 0.28),
        "neck": (0.48 + shift, 0.40),
        "lh": (0.27 + shift, 0.45),
        "rh": (0.73 + shift, 0.40),
        "hip": (0.52 + shift, 0.57),
        "lk": (0.40 + shift, 0.70),
        "rk": (0.62 + shift, 0.72),
        "lf": (0.30 + shift, 0.86),
        "rf": (0.78 + shift, 0.86),
    }
    for a, b in [("head", "neck"), ("neck", "lh"), ("neck", "rh"), ("neck", "hip"), ("hip", "lk"), ("hip", "rk"), ("lk", "lf"), ("rk", "rf")]:
        mapped_line(x, y, w, dx, dy, pts[a], pts[b], BLUE_DARK, 0.45)
    for p in pts.values():
        mapped_dot(x, y, w, dx, dy, p, 0.012, BLUE_LIGHT)


def draw_embedding_stack(x, y):
    w, dx, dy, th = 0.88, 0.26, 0.19, 0.10
    for i in range(4):
        yy = y + i * 0.26
        slab(x, yy, w, dx, dy, th, PALE, SIDE, BORDER, grid=(i == 0))
        draw_tiny_pose(x, yy, w, dx, dy, shift=i * 0.01)
    add_text("×", x - 0.24, y + 0.05, 0.15, 0.12, 8)
    add_text("<", x - 0.24, y + 0.31, 0.15, 0.12, 8)
    add_text("N", x - 0.24, y + 0.57, 0.15, 0.12, 8)

    arr = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.DOWN_ARROW, emu(x + 0.47), emu(y + 1.04), emu(0.34), emu(0.33))
    set_fill(arr, RGBColor(178, 183, 192))
    set_line(arr, RGBColor(110, 117, 128), 0.45)

    by = y + 1.46
    for idx, yy in enumerate([by, by + 0.45, by + 0.90, by + 1.35]):
        top_color = [NAVY, RGBColor(30, 44, 78), RGBColor(151, 207, 232), RGBColor(201, 218, 235)][idx]
        side_color = [RGBColor(54, 64, 94), RGBColor(58, 70, 107), RGBColor(132, 178, 207), RGBColor(178, 198, 218)][idx]
        slab(x - 0.04, yy, 1.03, 0.30, 0.22, 0.12, top_color, side_color, BORDER)
        if idx == 0:
            for p in [(0.30, 0.28), (0.45, 0.44), (0.62, 0.37)]:
                mapped_dot(x - 0.04, yy, 1.03, 0.30, 0.22, p, 0.010, CYAN)
            mapped_line(x - 0.04, yy, 1.03, 0.30, 0.22, (0.20, 0.55), (0.78, 0.36), CYAN, 0.55)
            mapped_line(x - 0.04, yy, 1.03, 0.30, 0.22, (0.34, 0.72), (0.85, 0.62), CYAN, 0.55)
        elif idx == 1:
            for u1, u2, c in [(0.18, 0.31, CYAN), (0.42, 0.55, RGBColor(75, 104, 184)), (0.65, 0.78, CYAN)]:
                pts = [
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, u1, 0.18),
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, u2, 0.18),
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, u2, 0.82),
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, u1, 0.82),
                ]
                polygon(pts, c, c, 0.25)
        elif idx == 2:
            for inset, c in [(0.13, RGBColor(170, 221, 239)), (0.24, RGBColor(204, 233, 243))]:
                pts = [
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, inset, inset),
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, 1 - inset, inset),
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, 1 - inset, 1 - inset),
                    map_point(x - 0.04, yy, 1.03, 0.30, 0.22, inset, 1 - inset),
                ]
                polygon(pts, c, BLUE_LIGHT, 0.3)


def draw_attention_icon(cx, cy, label):
    oval(cx, cy, 0.20, RGBColor(232, 238, 246), BLUE_LIGHT, 1.0)
    if label == "gear":
        oval(cx, cy, 0.055, WHITE, BLUE_DARK, 0.8)
        for a, b in [(-0.10, 0), (0.10, 0), (0, -0.10), (0, 0.10), (-0.07, -0.07), (0.07, 0.07), (-0.07, 0.07), (0.07, -0.07)]:
            line(cx, cy, cx + a, cy + b, BLUE_DARK, 0.5)
    elif label == "clock":
        oval(cx, cy, 0.07, WHITE, BLUE_DARK, 0.8)
        line(cx, cy, cx, cy - 0.05, BLUE_DARK, 0.6)
        line(cx, cy, cx + 0.05, cy, BLUE_DARK, 0.6)
    elif label == "star":
        line(cx - 0.08, cy, cx + 0.08, cy, BLUE_DARK, 0.7)
        line(cx, cy - 0.08, cx, cy + 0.08, BLUE_DARK, 0.7)
        line(cx - 0.055, cy - 0.055, cx + 0.055, cy + 0.055, BLUE_DARK, 0.7)
        line(cx - 0.055, cy + 0.055, cx + 0.055, cy - 0.055, BLUE_DARK, 0.7)
    else:
        rect(cx - 0.08, cy + 0.02, 0.05, 0.08, WHITE, BLUE_DARK, 0.4)
        rect(cx - 0.02, cy - 0.04, 0.05, 0.14, WHITE, BLUE_DARK, 0.4)
        rect(cx + 0.04, cy - 0.09, 0.05, 0.19, WHITE, BLUE_DARK, 0.4)
        line(cx - 0.10, cy + 0.10, cx + 0.12, cy + 0.10, BLUE_DARK, 0.5)


def draw_network(x, y):
    coords = [
        (x, y), (x, y + 0.42), (x + 0.38, y - 0.18), (x + 0.38, y + 0.20),
        (x + 0.38, y + 0.58), (x + 0.76, y), (x + 0.76, y + 0.42), (x + 1.14, y + 0.20)
    ]
    edges = [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6), (5, 7), (6, 7)]
    for a, b in edges:
        line(coords[a][0], coords[a][1], coords[b][0], coords[b][1], BLUE_LIGHT, 0.8)
    for cx, cy in coords:
        oval(cx, cy, 0.055, RGBColor(217, 226, 239), BLUE_LIGHT, 0.5)


# Background grid
slide.background.fill.solid()
slide.background.fill.fore_color.rgb = WHITE
for gx in [i * 1.33 for i in range(1, 10)]:
    line(gx, 0, gx, 7.5, GRID, 0.35)
for gy in [i * 0.82 for i in range(1, 9)]:
    line(0, gy, 13.333, gy, GRID, 0.35)

# Title
add_text("ST-TR (Spatial-Temporal Transformer) 프레임워크 아키텍처", 0.55, 0.20, 12.2, 0.48, 20, BLACK)

# Outer frame and panels
rounded_rect(0.25, 0.88, 12.82, 6.05, WHITE, BORDER, 0.03, 0.9)

panel(0.42, 1.15, 2.20, 5.62, "데이터 입력 및 특징 추출\n(Input & Feature Extraction)")
panel(2.78, 1.15, 2.20, 5.62, "Embedding &\nPositional Encoding")
panel(5.13, 1.15, 3.70, 5.62, "핵심 연산 및 다중 과제 출력\n(Core Processing & Multi-Task Output)")
panel(10.45, 1.15, 2.32, 5.62, "다중 과제 출력\n(Multi-Task Output)")

# Input panel
add_text("3D Skeleton\nSequence\n(Input)", 0.77, 2.03, 1.50, 0.72, 12, BLACK)
slide.shapes.add_picture(str(PERSON_IMAGE), emu(0.84), emu(3.00), height=emu(2.40))
add_text("36개 관절 3D 좌표\n(시계열 데이터)", 0.72, 5.98, 1.65, 0.35, 9, BLACK)

# Embedding panel
add_text("Embedding &\nPositional Encoding", 3.14, 2.00, 1.45, 0.45, 11, BLACK)
draw_embedding_stack(3.32, 2.62)
add_text("고차원 벡터 변환 &\n위치/순서 정보", 3.13, 6.08, 1.48, 0.42, 8.5, BLACK)

# Core processing panel
add_text("Transformer Block\n(× N Layers)", 5.92, 2.00, 2.12, 0.42, 11, BLACK)
core = rounded_rect(5.48, 2.55, 2.98, 3.70, PANEL2, RGBColor(143, 151, 170), 0.06, 1.4)

attn = rounded_rect(5.65, 2.78, 2.64, 1.35, WHITE, RGBColor(144, 153, 170), 0.04, 0.8)
add_text("Spatial & Temporal Self-Attention", 5.86, 2.92, 2.25, 0.20, 8.2, BLACK)
draw_attention_icon(6.28, 3.50, "gear")
draw_attention_icon(6.28, 4.02, "clock")
draw_attention_icon(7.55, 3.50, "star")
draw_attention_icon(7.55, 4.02, "bar")
for y1, y2 in [(3.50, 3.50), (3.50, 4.02), (4.02, 3.50), (4.02, 4.02)]:
    line(6.48, y1, 7.35, y2, BLUE_LIGHT, 3.0)
for yy in [3.42, 3.58, 3.94, 4.10]:
    line(5.88, yy, 6.08, yy, BLUE_LIGHT, 1.2)
    line(7.75, yy, 7.96, yy, BLUE_LIGHT, 1.2)

line(6.93, 4.18, 6.93, 4.45, RGBColor(128, 136, 150), 1.5, arrow=True)
ffn = rounded_rect(5.65, 4.50, 2.64, 1.15, WHITE, RGBColor(144, 153, 170), 0.04, 0.8)
add_text("Feed-Forward Network", 5.96, 4.62, 2.02, 0.22, 8.4, BLACK)
draw_network(6.35, 5.12)
line(6.93, 5.67, 6.93, 5.94, RGBColor(128, 136, 150), 1.5, arrow=True)
line(5.47, 3.05, 5.47, 5.85, RGBColor(128, 136, 150), 1.6)
line(5.47, 5.85, 5.92, 5.85, RGBColor(128, 136, 150), 1.6, arrow=True)
line(7.08, 6.02, 8.18, 6.02, RGBColor(128, 136, 150), 1.3)
add_text("◇ × N Layers", 6.02, 6.18, 1.85, 0.25, 12, BLUE_DARK)

# Multi-task head and output connector
line(8.46, 4.28, 8.97, 4.28, RGBColor(128, 136, 150), 1.7, arrow=True)
head = rounded_rect(9.00, 3.83, 1.17, 0.86, PANEL2, RGBColor(144, 153, 170), 0.06, 0.9)
add_text("Multi-Task\nHead\n(Output)", 9.12, 3.95, 0.92, 0.58, 8.5, BLACK)
line(10.17, 4.28, 10.44, 4.28, RGBColor(128, 136, 150), 1.7, arrow=True)

# Output panel
task_y = [1.95, 3.28, 4.93]
task_titles = ["Task 1:\nExercise Class", "Task 2: Phase Class", "Task 3: Error Type"]
for y, title in zip(task_y, task_titles):
    title_box = rounded_rect(10.67, y, 1.88, 0.47, BLUE, BLUE_DARK, 0.08, 0.5)
    mixed_text(title_box, title, 9, WHITE)

small_label_box("9가지 운동 종류 분류", 10.76, 2.58, 1.70, 0.32, 8)
for txt, yy in [("준비 (Preparation)", 3.90), ("수행 (Execution)", 4.22), ("복귀 (Recovery)", 4.54)]:
    small_label_box(txt, 10.76, yy, 1.70, 0.27, 7.4)
for txt, yy, hh in [("정상 (Normal)", 5.55, 0.28), ("세부 오류 유형", 5.88, 0.28), ("무릎 내측붕괴\n허리 과신전", 6.21, 0.37)]:
    small_label_box(txt, 10.76, yy, 1.70, hh, 7.4)

# Small blue circles on person overlay to echo the original styling
# They remain separate editable shapes over the inserted person image.
for cx, cy in [
    (1.48, 3.25), (1.38, 3.64), (1.72, 3.58), (1.32, 4.08), (1.66, 4.04),
    (1.23, 4.52), (1.69, 4.53), (1.12, 5.00), (1.86, 5.04),
]:
    oval(cx, cy, 0.045, RGBColor(91, 136, 197), BLUE_DARK, 0.45)

# Credit-like vertical mark from source style, kept editable and tiny.
add_text("@ Movements.ai", 0.04, 6.54, 0.23, 0.78, 5.5, BLACK).rotation = 270

prs.save(OUT)
print(OUT)
