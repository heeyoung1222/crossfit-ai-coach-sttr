from pathlib import Path
from copy import deepcopy

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
TEMPLATE = Path(r"C:/Users/jungheeyoung/Desktop/LAB/피피티 양식 2.pptx")
OUT = ROOT / "모션기반_AI코치_프로젝트_제안서_수정본.pptx"

FONT = "나눔 스퀘어 네오 Bold"
NAVY = RGBColor(35, 52, 88)
BLUE = RGBColor(45, 95, 165)
TEAL = RGBColor(40, 140, 150)
GREEN = RGBColor(74, 145, 96)
ORANGE = RGBColor(218, 132, 58)
RED = RGBColor(191, 77, 78)
PURPLE = RGBColor(114, 86, 166)
DARK = RGBColor(20, 24, 31)
MUTED = RGBColor(84, 92, 105)
LIGHT = RGBColor(246, 248, 252)
LINE = RGBColor(218, 224, 233)
WHITE = RGBColor(255, 255, 255)


prs = Presentation(str(TEMPLATE))


def delete_slides_after(count: int) -> None:
    sld_id_lst = prs.slides._sldIdLst
    while len(sld_id_lst) > count:
        r_id = sld_id_lst[-1].rId
        prs.part.drop_rel(r_id)
        sld_id_lst.remove(sld_id_lst[-1])


def set_run(run, size=14, bold=True, color=DARK):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def clear_template_text(slide):
    for shape in slide.shapes:
        if getattr(shape, "has_text_frame", False):
            shape.text_frame.clear()
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                for cell in row.cells:
                    cell.text = ""


def add_text(slide, text, x, y, w, h, size=14, color=DARK,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.05
    r = p.add_run()
    r.text = text
    set_run(r, size=size, bold=True, color=color)
    return box


def add_multiline(slide, lines, x, y, w, h, size=14, sub_size=12,
                  color=DARK, sub_color=MUTED):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, item in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(5)
        p.line_spacing = 1.0
        main, sub = item if isinstance(item, tuple) else (item, None)
        r = p.add_run()
        r.text = main
        set_run(r, size=size, bold=True, color=color)
        if sub:
            p2 = tf.add_paragraph()
            p2.alignment = PP_ALIGN.LEFT
            p2.space_after = Pt(8)
            r2 = p2.add_run()
            r2.text = sub
            set_run(r2, size=sub_size, bold=True, color=sub_color)
    return box


def add_body_cover(slide):
    cover = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(0.33), Inches(1.18), Inches(12.65), Inches(5.82)
    )
    cover.fill.solid()
    cover.fill.fore_color.rgb = WHITE
    cover.line.fill.background()
    return cover


def add_header(slide, section, roman, page):
    add_text(slide, section, 1.62, 0.62, 5.9, 0.45, size=14, color=NAVY)
    add_text(slide, roman, 0.35, 0.33, 0.72, 0.62, size=18, color=WHITE,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, str(page), 6.46, 7.13, 0.42, 0.25, size=10,
             color=MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def add_section_title(slide, title, subtitle, roman):
    add_text(slide, title, 0.64, 3.22, 12.05, 0.74, size=28,
             color=NAVY, align=PP_ALIGN.CENTER)
    add_text(slide, subtitle, 0.64, 4.06, 12.05, 0.32, size=12,
             color=MUTED, align=PP_ALIGN.CENTER)
    add_text(slide, roman, 5.95, 2.72, 1.45, 0.28, size=14,
             color=BLUE, align=PP_ALIGN.CENTER)


def add_subtitle(slide, text, x=0.56, y=1.36, w=4.5):
    add_text(slide, text, x, y, w, 0.42, size=14, color=NAVY)


def add_small_title(slide, text, x, y, w, color=BLUE):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(0.38)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.adjustments[0] = 0.08
    tf = shape.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run(r, size=12, bold=True, color=WHITE)
    return shape


def add_card(slide, title, body, x, y, w, h, color=BLUE, body_size=14, sub=None):
    rect = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    rect.fill.solid()
    rect.fill.fore_color.rgb = WHITE
    rect.line.color.rgb = LINE
    rect.line.width = Pt(1)
    rect.adjustments[0] = 0.05
    bar = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.RECTANGLE,
        Inches(x), Inches(y), Inches(0.1), Inches(h)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    add_text(slide, title, x + 0.25, y + 0.17, w - 0.38, 0.32,
             size=14, color=NAVY)
    if sub:
        add_multiline(slide, [(body, sub)], x + 0.25, y + 0.65,
                      w - 0.42, h - 0.78, size=body_size, sub_size=12)
    else:
        add_text(slide, body, x + 0.25, y + 0.68, w - 0.42, h - 0.78,
                 size=body_size, color=DARK)
    return rect


def add_box(slide, text, x, y, w, h, color=BLUE, size=12):
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.adjustments[0] = 0.07
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run(r, size=size, bold=True, color=WHITE)
    return shape


def add_arrow(slide, x1, y1, x2, y2, color=BLUE):
    arrow = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    arrow.line.color.rgb = color
    arrow.line.width = Pt(2)
    arrow.line.end_arrowhead = True
    return arrow


def add_table(slide, headers, rows, x, y, w, h, col_widths=None):
    table_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)
    )
    table = table_shape.table
    if col_widths:
        for idx, width in enumerate(col_widths):
            table.columns[idx].width = Inches(width)
    for r_idx in range(len(rows) + 1):
        for c_idx in range(len(headers)):
            cell = table.cell(r_idx, c_idx)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_idx == 0 else WHITE
            cell.text_frame.word_wrap = True
            cell.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            text = headers[c_idx] if r_idx == 0 else rows[r_idx - 1][c_idx]
            cell.text = text
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if c_idx != 1 else PP_ALIGN.LEFT
                for run in p.runs:
                    set_run(run, size=12 if r_idx == 0 else 11,
                            bold=True, color=WHITE if r_idx == 0 else DARK)
    return table


def style_all_fonts():
    for slide in prs.slides:
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False):
                for p in shape.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.name = FONT
                        r.font.bold = True
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            for r in p.runs:
                                r.font.name = FONT
                                r.font.bold = True


delete_slides_after(15)
for s in prs.slides:
    clear_template_text(s)


# 1. Cover
s = prs.slides[0]
add_text(s, "2026 딥러닝 프로젝트 제안서", 0.67, 1.50, 4.9, 0.42, size=14, color=WHITE,
         align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
add_text(s, "모션 기반 실시간\n운동 자세 교정 AI 코치", 0.66, 1.98, 8.2, 1.08,
         size=28, color=NAVY)
add_text(s, "3D 관절 좌표 기반 Spatial-Temporal Transformer 다중 과제 학습", 0.68, 3.18,
         7.2, 0.38, size=14, color=DARK, valign=MSO_ANCHOR.MIDDLE)
add_text(s, "운동 종류 분류 · 동작 구간 분류 · 오류유형 분류", 0.68, 3.63,
         7.1, 0.28, size=12, color=MUTED)
add_text(s, "2026. 04. 28", 0.67, 5.57, 1.5, 0.28, size=12, color=WHITE,
         align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
add_text(s, "AI빅데이터학과 3학년 정희영", 0.67, 5.86, 3.3, 0.36, size=14, color=DARK)
add_text(s, "Codex 구현 · Claude Code 설계 협업", 0.67, 6.40, 3.7, 0.34, size=12, color=MUTED)
add_card(s, "핵심 제안", "크로스핏 9가지 동작을 3D 관절 시계열로 분석함", 8.5, 3.36,
         3.6, 1.3, color=BLUE, body_size=12)
add_card(s, "최종 목표", "운동 종류·구간·오류유형을 동시에 예측함", 8.5, 4.93,
         3.6, 1.3, color=TEAL, body_size=12)

# 2. Contents
s = prs.slides[1]
add_text(s, "Contents", 0.67, 1.98, 12.1, 0.72, size=30, color=NAVY)
contents = [
    ("01", "프로젝트 배경", "개요, 문제 정의"),
    ("02", "데이터셋 설명", "사용 데이터 구성, 상세 데이터, 대상 동작"),
    ("03", "방법론", "입력 데이터, 처리 과정, 출력 결과"),
    ("04", "사용 기술", "기술 스택, ST-TR 선정 이유"),
    ("05", "구현 계획", "전처리, 모델 학습, 테스트 및 적용"),
    ("06", "기대 결과", "성능 목표, 데모, 산출물"),
]
for i, (num, title, sub) in enumerate(contents):
    x = 0.92 if i < 3 else 6.65
    y = 3.05 + (i % 3) * 1.02
    add_text(s, num, x, y, 0.58, 0.34, size=14, color=BLUE)
    add_text(s, title, x + 0.68, y - 0.03, 3.1, 0.34, size=14, color=DARK)
    add_text(s, sub, x + 0.68, y + 0.34, 4.4, 0.28, size=12, color=MUTED)

# 3. Section
s = prs.slides[2]
add_section_title(s, "프로젝트 배경", "운동 자세 교정 문제와 AI 코치 필요성", "Ⅰ")

# 4. Background
s = prs.slides[3]
add_body_cover(s)
add_header(s, "프로젝트 배경", "Ⅰ", 4)
add_subtitle(s, "개요 및 문제 정의")
add_card(s, "개요", "3D 관절 좌표를 활용해 운동 자세를 정량 분석함",
         0.70, 2.00, 5.45, 1.30, color=BLUE, body_size=14,
         sub="크로스핏 동작의 공간 관계와 시간 흐름을 함께 반영")
add_card(s, "문제 정의", "전문가 피드백 의존도가 높아 실시간 확장에 한계 존재함",
         0.70, 3.72, 5.45, 1.30, color=RED, body_size=14,
         sub="동작 종류뿐 아니라 구간과 오류유형 판단이 함께 필요")
add_card(s, "해결 방향", "Spatial-Temporal Transformer 기반 다중 과제 모델 제안함",
         6.85, 2.00, 5.38, 1.30, color=TEAL, body_size=14,
         sub="운동 종류, 동작 구간, 정상/오류를 동시에 예측")
add_box(s, "3D Pose\nSequence", 7.0, 4.12, 1.75, 0.82, NAVY)
add_arrow(s, 8.75, 4.53, 9.25, 4.53)
add_box(s, "ST-TR\nEncoder", 9.25, 4.12, 1.65, 0.82, BLUE)
add_arrow(s, 10.9, 4.53, 11.35, 4.53)
add_box(s, "AI Coach\nFeedback", 11.35, 4.12, 1.05, 0.82, ORANGE, size=10)
add_text(s, "발표 핵심", 6.9, 5.52, 1.1, 0.28, size=12, color=BLUE)
add_multiline(s, [
    ("3주 내 구현 가능한 범위 제시", "전처리, 모델 학습, 시각화 데모까지 단계화"),
    ("수정 가능한 산출물 중심 구성", "코드, 학습 로그, 성능 분석 자료 확보"),
], 8.0, 5.47, 4.2, 0.9)

# 5. Dataset composition
s = prs.slides[4]
add_body_cover(s)
add_header(s, "데이터셋 설명", "Ⅱ", 5)
add_subtitle(s, "사용 데이터 구성")
add_card(s, "데이터 출처", "AI Hub 크로스핏 동작 데이터 71422",
         0.70, 2.00, 3.85, 1.28, color=BLUE, body_size=14,
         sub="승인 및 다운로드 완료")
add_card(s, "저장 위치", "D:/크로스핏_동작_데이터/02_라벨링데이터/",
         4.78, 2.00, 3.85, 1.28, color=TEAL, body_size=12,
         sub="Training, Validation 폴더 분리")
add_card(s, "샘플 단위", "세트번호 폴더 기준으로 CSV와 JSON 매칭함",
         8.86, 2.00, 3.55, 1.28, color=ORANGE, body_size=13,
         sub="3D 좌표와 라벨을 하나의 샘플로 구성")
add_table(s, ["구분", "구성", "활용"], [
    ("Training", "CSV 29,160개, JSON 25,920개", "모델 학습"),
    ("Validation", "Training과 동일한 폴더 구조", "성능 검증"),
    ("카메라", "camera0 ~ camera7", "시각화 보조"),
], 0.85, 4.12, 11.25, 1.72, col_widths=[1.65, 5.55, 3.95])

# 6. Dataset detail
s = prs.slides[5]
add_body_cover(s)
add_header(s, "데이터셋 설명", "Ⅱ", 6)
add_subtitle(s, "데이터 상세 설명")
add_card(s, "3D 키포인트 데이터", "3d_points.csv",
         0.70, 2.00, 3.75, 1.50, color=BLUE, body_size=14,
         sub="36관절 x 3D 좌표 = 108개 피처")
add_card(s, "어노테이션 데이터", "annotation.json",
         4.82, 2.00, 3.75, 1.50, color=TEAL, body_size=14,
         sub="동작종류, 오류유형, 시작/종료 프레임 포함")
add_card(s, "대상 동작 9가지", "스쿼트 3종 · 프레스 3종 · 데드리프트 2종 · 클린 1종",
         8.92, 2.00, 3.42, 1.50, color=ORANGE, body_size=12,
         sub="9-class 운동 종류 분류 라벨")
add_table(s, ["분류", "동작"], [
    ("스쿼트", "에어스쿼트, 프런트스쿼트, 오버헤드스쿼트"),
    ("프레스", "숄더프레스, 푸쉬프레스, 저크프레스"),
    ("데드리프트", "데드리프트, 스모데드리프트하이풀"),
    ("클린", "메디신볼클린"),
], 1.05, 4.18, 10.78, 1.82, col_widths=[2.3, 8.45])

# 7. Methodology section
s = prs.slides[6]
add_section_title(s, "방법론", "입력 데이터, 처리 과정, 출력 결과 설계", "Ⅲ")

# 8. Input and process
s = prs.slides[7]
add_body_cover(s)
add_header(s, "방법론", "Ⅲ", 8)
add_subtitle(s, "입력 데이터 및 처리 과정")
add_box(s, "3D 좌표\n108 피처", 0.85, 2.25, 1.58, 0.82, NAVY)
add_arrow(s, 2.43, 2.66, 2.92, 2.66)
add_box(s, "Hip 중심\n정규화", 2.92, 2.25, 1.58, 0.82, BLUE)
add_arrow(s, 4.50, 2.66, 4.98, 2.66)
add_box(s, "관절각도\n계산", 4.98, 2.25, 1.58, 0.82, TEAL)
add_arrow(s, 6.56, 2.66, 7.05, 2.66)
add_box(s, "슬라이딩\n윈도우", 7.05, 2.25, 1.58, 0.82, GREEN)
add_arrow(s, 8.63, 2.66, 9.12, 2.66)
add_box(s, "라벨 인코딩\nDataLoader", 9.12, 2.25, 1.92, 0.82, ORANGE)
add_arrow(s, 11.04, 2.66, 11.42, 2.66)
add_box(s, "ST-TR\n입력", 11.42, 2.25, 0.92, 0.82, PURPLE, size=10)
add_card(s, "입력 설명", "T프레임 단위 시계열 tensor 사용함",
         0.90, 4.18, 3.55, 1.25, color=BLUE, body_size=14,
         sub="좌표 피처와 관절각도 피처를 결합")
add_card(s, "처리 설명", "공간 관계와 시간 패턴을 순차적으로 학습함",
         4.85, 4.18, 3.55, 1.25, color=TEAL, body_size=14,
         sub="Spatial Attention 이후 Temporal Attention 적용")
add_card(s, "학습 설명", "다중 과제 손실을 합산해 최적화함",
         8.80, 4.18, 3.35, 1.25, color=ORANGE, body_size=14,
         sub="Task별 head를 분리해 예측 안정성 확보")

# 9. Output
s = prs.slides[8]
add_body_cover(s)
add_header(s, "방법론", "Ⅲ", 9)
add_subtitle(s, "출력 결과")
add_card(s, "Task 1", "운동 종류 분류",
         0.70, 2.10, 3.65, 1.70, color=BLUE, body_size=14,
         sub="9-class Softmax")
add_card(s, "Task 2", "동작 구간 분류",
         4.85, 2.10, 3.65, 1.70, color=TEAL, body_size=14,
         sub="준비 · 수행 · 복귀")
add_card(s, "Task 3", "정상/오류 및 오류유형 분류",
         9.00, 2.10, 3.35, 1.70, color=ORANGE, body_size=13,
         sub="정상 포함 세부 오류 라벨")
add_box(s, "공유 ST-TR Encoder", 2.20, 4.78, 2.25, 0.70, NAVY)
add_arrow(s, 4.45, 5.13, 5.40, 5.13)
add_box(s, "Multi-Task Head", 5.40, 4.78, 2.15, 0.70, PURPLE)
add_arrow(s, 7.55, 5.13, 8.52, 5.13)
add_box(s, "실시간 피드백", 8.52, 4.78, 2.15, 0.70, GREEN)
add_text(s, "출력값은 데모 화면에서 운동명, 현재 구간, 오류유형으로 표시함",
         2.20, 5.80, 8.6, 0.32, size=12, color=MUTED, align=PP_ALIGN.CENTER)

# 10. Technology section
s = prs.slides[9]
add_section_title(s, "사용 기술", "기술 스택과 Spatial-Temporal Transformer 선정 이유", "Ⅳ")

# 11. Technology
s = prs.slides[10]
add_body_cover(s)
add_header(s, "사용 기술", "Ⅳ", 11)
add_subtitle(s, "기술 스택 및 선정 이유")
add_table(s, ["구분", "기술", "용도"], [
    ("언어", "Python", "전처리, 학습, 시각화 구현"),
    ("딥러닝", "PyTorch", "ST-TR 모델 학습 및 추론"),
    ("데이터", "Pandas, NumPy", "CSV/JSON 처리와 tensor 변환"),
    ("시각화", "Matplotlib, OpenCV", "스켈레톤 렌더링과 결과 분석"),
], 0.72, 1.95, 6.95, 3.05, col_widths=[1.55, 2.25, 3.15])
add_card(s, "ST-TR 선정 이유", "관절 간 공간 관계와 프레임 간 시간 패턴을 동시에 학습함",
         8.05, 1.95, 4.05, 1.35, color=BLUE, body_size=13,
         sub="스켈레톤 기반 행동 인식에 적합")
add_card(s, "프로젝트 적합성", "3D 관절 좌표 시계열 입력과 직접 연결 가능함",
         8.05, 3.55, 4.05, 1.35, color=TEAL, body_size=13,
         sub="복잡한 영상 처리보다 구현 범위가 명확")
add_card(s, "해석 가능성", "Attention Map으로 중요 관절과 프레임을 확인 가능함",
         8.05, 5.15, 4.05, 1.10, color=ORANGE, body_size=12)

# 12. Plan section
s = prs.slides[11]
add_section_title(s, "구현 계획", "전처리, 모델 학습, 테스트 및 실제 적용", "Ⅴ")

# 13. Plan detail
s = prs.slides[12]
add_body_cover(s)
add_header(s, "구현 계획", "Ⅴ", 13)
add_subtitle(s, "3주 단계별 구현 계획")
add_card(s, "1주차", "데이터 수집 및 전처리",
         0.80, 2.00, 3.55, 2.00, color=BLUE, body_size=14,
         sub="CSV/JSON 매칭, 정규화, 관절각도, DataLoader")
add_card(s, "2주차", "모델 구현 및 학습",
         4.88, 2.00, 3.55, 2.00, color=TEAL, body_size=14,
         sub="ST-TR, Multi-Task Head, 학습 스크립트")
add_card(s, "3주차", "테스트 및 실제 적용",
         8.95, 2.00, 3.25, 2.00, color=ORANGE, body_size=14,
         sub="성능 분석, Attention Map, 스켈레톤 데모")
add_table(s, ["단계", "확인 기준", "산출물"], [
    ("전처리", "샘플 tensor와 라벨 매칭 검증", "전처리 코드"),
    ("학습", "Validation metric 기록", "모델 가중치"),
    ("데모", "예측 결과 시각화 확인", "발표 화면"),
], 1.05, 4.62, 10.75, 1.43, col_widths=[1.9, 5.05, 3.75])

# 14. Expected section
s = prs.slides[13]
add_section_title(s, "기대 결과", "성능 목표와 발표 산출물", "Ⅵ")

# 15. Expected detail
s = prs.slides[14]
add_body_cover(s)
add_header(s, "기대 결과", "Ⅵ", 15)
add_subtitle(s, "예상 성과 및 제출 산출물")
add_card(s, "성능 목표", "운동 종류 95% 이상, 오류 판별 90% 이상 목표",
         0.70, 2.00, 5.35, 1.35, color=BLUE, body_size=14,
         sub="오류유형 macro-F1 85% 이상을 핵심 지표로 사용")
add_card(s, "시각화 결과", "스켈레톤 렌더링과 Attention Map 제공함",
         6.70, 2.00, 5.35, 1.35, color=TEAL, body_size=14,
         sub="모델이 주목한 관절과 프레임을 발표 자료에 포함")
add_card(s, "최종 산출물", "전처리 코드, 학습 스크립트, 성능 리포트, 데모 완성함",
         0.70, 3.82, 11.35, 1.30, color=ORANGE, body_size=14,
         sub="교수님 피드백 이후 범위와 평가 기준을 확정")
add_text(s, "제안 요약", 0.70, 5.62, 1.2, 0.28, size=12, color=BLUE)
add_text(s, "3D 관절 좌표 기반 AI 코치로 운동 종류, 동작 구간, 오류유형을 동시에 판단함",
         1.88, 5.60, 9.95, 0.34, size=14, color=DARK)

style_all_fonts()
prs.save(OUT)
print(OUT)
