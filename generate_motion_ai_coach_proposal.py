from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("모션기반_AI코치_프로젝트_제안서.pptx")

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

FONT = "맑은 고딕"
NAVY = RGBColor(28, 45, 72)
BLUE = RGBColor(44, 104, 166)
TEAL = RGBColor(35, 145, 141)
GREEN = RGBColor(81, 157, 95)
ORANGE = RGBColor(230, 137, 67)
RED = RGBColor(201, 78, 78)
PURPLE = RGBColor(118, 91, 172)
INK = RGBColor(34, 39, 48)
MUTED = RGBColor(94, 104, 117)
LIGHT_BG = RGBColor(246, 248, 251)
LINE = RGBColor(220, 226, 235)
WHITE = RGBColor(255, 255, 255)


def set_run(run, size=20, bold=False, color=INK):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_textbox(slide, text, x, y, w, h, size=20, bold=False, color=INK,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    set_run(run, size, bold, color)
    return box


def add_title(slide, title, subtitle=None):
    add_textbox(slide, title, 0.72, 0.45, 8.7, 0.55, 26, True, NAVY)
    if subtitle:
        add_textbox(slide, subtitle, 0.75, 0.96, 8.9, 0.35, 11, False, MUTED)
    add_line(slide, 0.73, 1.34, 11.9, 0, BLUE, 2.0)


def add_line(slide, x, y, w, h, color=LINE, width=1.0):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x), Inches(y), Inches(x + w), Inches(y + h)
    )
    line.line.color.rgb = color
    line.line.width = Pt(width)
    return line


def add_bg(slide):
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = LIGHT_BG
    bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.18))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()


def add_footer(slide, n):
    add_textbox(slide, f"{n:02d}", 12.38, 7.05, 0.38, 0.2, 8, True, MUTED, PP_ALIGN.RIGHT)
    add_textbox(slide, "Motion AI Coach Proposal", 0.72, 7.05, 2.3, 0.2, 8, False, MUTED)


def add_pill(slide, text, x, y, w, h, fill, color=WHITE):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.adjustments[0] = 0.18
    tf = shape.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run(r, 12, True, color)
    return shape


def add_card(slide, title, body, x, y, w, h, accent=BLUE, title_size=16, body_size=13):
    rect = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.fill.solid()
    rect.fill.fore_color.rgb = WHITE
    rect.line.color.rgb = LINE
    rect.line.width = Pt(1.0)
    rect.adjustments[0] = 0.06
    accent_bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = accent
    accent_bar.line.fill.background()
    add_textbox(slide, title, x + 0.22, y + 0.18, w - 0.36, 0.35, title_size, True, NAVY)
    add_textbox(slide, body, x + 0.22, y + 0.68, w - 0.36, h - 0.82, body_size, False, INK)
    return rect


def add_bullets(slide, bullets, x, y, w, h, size=17, color=INK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = ""
        p.level = 0
        p.space_after = Pt(10)
        p.line_spacing = 1.08
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.color.rgb = color
        run = p.add_run()
        run.text = f"• {bullet}"
        set_run(run, size, False, color)
    return box


def add_slide(title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(slide)
    add_title(slide, title, subtitle)
    add_footer(slide, len(prs.slides))
    return slide


def add_flow_box(slide, text, x, y, w, h, fill, size=14):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.adjustments[0] = 0.07
    tf = shape.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run(r, size, True, WHITE)
    return shape


def add_arrow(slide, x1, y1, x2, y2, color=BLUE):
    arrow = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    arrow.line.color.rgb = color
    arrow.line.width = Pt(2.0)
    arrow.line.end_arrowhead = True
    return arrow


def add_table(slide, rows, cols, x, y, w, h, headers=None, widths=None):
    table_shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    if widths:
        for idx, width in enumerate(widths):
            table.columns[idx].width = Inches(width)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r != 0 else NAVY
            cell.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if c != 1 else PP_ALIGN.LEFT
                for run in p.runs:
                    set_run(run, 11, r == 0, WHITE if r == 0 else INK)
    if headers:
        for c, header in enumerate(headers):
            cell = table.cell(0, c)
            cell.text = header
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for run in p.runs:
                    set_run(run, 11, True, WHITE)
    return table


# 1. Cover
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_pill(slide, "AI빅데이터학과 3학년 딥러닝 프로젝트", 0.82, 0.72, 3.0, 0.38, BLUE)
add_textbox(slide, "모션 기반 실시간\n운동 자세 교정 AI 코치", 0.8, 1.45, 8.8, 1.5, 34, True, NAVY)
add_textbox(slide, "3D 관절 좌표 기반 Spatial-Temporal Transformer 다중 과제 학습", 0.85, 3.1, 9.3, 0.42, 18, False, INK)
add_textbox(slide, "운동 종류 분류 · 동작 구간 분류 · 정상/오류 및 오류유형 분류", 0.86, 3.58, 8.6, 0.34, 13, False, MUTED)
for i, (label, color) in enumerate([("3D Pose", TEAL), ("ST-TR", BLUE), ("Multi-Task", ORANGE)]):
    add_pill(slide, label, 0.86 + i * 1.42, 4.24, 1.18, 0.34, color)
add_card(slide, "발표 목적", "3주 내 구현 가능한 딥러닝 프로젝트 범위, 데이터 활용 방식, 모델 구조, 일정 계획 제안", 8.35, 1.38, 3.9, 2.05, TEAL, 16, 13)
add_card(slide, "핵심 산출물", "전처리 파이프라인, PyTorch 모델, 학습 결과, Attention Map, 스켈레톤 데모", 8.35, 3.72, 3.9, 2.05, ORANGE, 16, 13)
add_footer(slide, 1)

# 2. Background
slide = add_slide("프로젝트 배경", "운동 자세 분석의 수동 피드백 한계와 AI 코치 필요성")
add_bullets(slide, [
    "크로스핏 동작은 관절 협응과 시간 순서가 함께 중요한 고난도 운동",
    "영상 기반 피드백은 전문가 의존도가 높고 실시간 교정 확장에 한계 존재",
    "3D 관절 좌표 시계열을 활용하면 자세 오류를 정량적으로 판단 가능함",
], 0.95, 1.85, 6.0, 2.5, 18)
add_card(slide, "문제 인식", "동작 종류만 분류하는 모델보다 동작 구간과 오류유형까지 함께 예측하는 모델 필요", 7.4, 1.82, 4.75, 1.5, RED)
add_card(slide, "접근 방향", "관절 간 공간 관계와 프레임 간 시간 패턴을 동시에 학습하는 ST-TR 구조 활용", 7.4, 3.62, 4.75, 1.5, BLUE)

# 3. Objectives
slide = add_slide("프로젝트 목표", "하나의 입력으로 세 가지 판단을 동시에 수행하는 AI 코치")
for i, (title, body, color) in enumerate([
    ("Task 1", "운동 종류 분류\n9개 크로스핏 동작 판별", BLUE),
    ("Task 2", "동작 구간 분류\n준비·수행·복귀 단계 예측", TEAL),
    ("Task 3", "오류유형 분류\n정상/오류 및 세부 오류 판단", ORANGE),
]):
    add_card(slide, title, body, 0.95 + i * 4.1, 2.0, 3.55, 2.35, color, 18, 16)
add_bullets(slide, [
    "입력: 36관절 3D 좌표와 관절각도 기반 시계열 특징",
    "출력: 운동 종류, 동작 구간, 오류유형을 동시에 예측",
    "활용: 실시간 피드백과 발표용 데모 화면으로 확장 가능함",
], 1.05, 5.18, 11.2, 1.05, 15)

# 4. Dataset
slide = add_slide("데이터셋 구성", "AI Hub 크로스핏 동작 데이터 71422 활용")
add_card(slide, "데이터 위치", "D:/크로스핏_동작_데이터/02_라벨링데이터/\nTraining 및 Validation 폴더 구성", 0.95, 1.72, 4.1, 1.55, BLUE)
add_card(slide, "핵심 입력", "3d_points.csv\n36관절 x 3D 좌표 = 108개 피처", 0.95, 3.56, 4.1, 1.55, TEAL)
add_card(slide, "라벨 정보", "annotation.json\n동작종류, 오류유형, 구간 프레임, 시연자 정보", 0.95, 5.4, 4.1, 1.0, ORANGE)
table = add_table(slide, 5, 3, 5.55, 1.72, 6.55, 4.7, ["분류", "운동 동작", "개수"])
data = [
    ("스쿼트", "에어스쿼트, 프런트스쿼트, 오버헤드스쿼트", "3종"),
    ("프레스", "숄더프레스, 푸쉬프레스, 저크프레스", "3종"),
    ("데드리프트", "데드리프트, 스모데드리프트하이풀", "2종"),
    ("클린", "메디신볼클린", "1종"),
]
for r, row in enumerate(data, start=1):
    for c, text in enumerate(row):
        table.cell(r, c).text = text
        for p in table.cell(r, c).text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER if c != 1 else PP_ALIGN.LEFT
            for run in p.runs:
                set_run(run, 10.5, False, INK)

# 5. Sample Structure
slide = add_slide("샘플 구조", "한 세트 폴더에서 3D 좌표와 카메라별 라벨을 함께 사용")
add_flow_box(slide, "세트번호 폴더", 0.95, 2.2, 1.7, 0.68, NAVY)
add_arrow(slide, 2.65, 2.54, 3.35, 2.54)
add_flow_box(slide, "3d_points.csv\n108 피처", 3.35, 1.65, 2.05, 0.9, TEAL)
add_flow_box(slide, "camera0~7\n2D 키포인트", 3.35, 2.95, 2.05, 0.9, BLUE)
add_arrow(slide, 5.4, 2.1, 6.25, 2.1)
add_arrow(slide, 5.4, 3.4, 6.25, 3.4)
add_flow_box(slide, "annotation.json\n라벨·구간", 6.25, 2.28, 2.05, 0.9, ORANGE)
add_arrow(slide, 8.3, 2.74, 9.05, 2.74)
add_flow_box(slide, "전처리 샘플\n시퀀스+라벨", 9.05, 2.28, 2.25, 0.9, GREEN)
add_bullets(slide, [
    "3D 좌표 파일을 모델 입력의 기준 데이터로 사용",
    "annotation.json의 프레임 구간을 동작 구간 라벨로 매핑",
    "카메라별 2D 정보는 시각화와 검증 보조 자료로 활용",
], 1.0, 5.15, 10.8, 1.1, 16)

# 6. Preprocessing
slide = add_slide("전처리 파이프라인", "좌표 정규화와 시계열 윈도우 생성 중심")
steps = [
    ("1", "CSV 로드", BLUE),
    ("2", "Hip 중심\n좌표 정규화", TEAL),
    ("3", "관절각도\n피처 계산", GREEN),
    ("4", "슬라이딩\n윈도우 생성", ORANGE),
    ("5", "라벨 인코딩\nDataLoader", PURPLE),
]
for i, (num, text, color) in enumerate(steps):
    x = 0.82 + i * 2.45
    add_flow_box(slide, f"{num}\n{text}", x, 2.05, 1.75, 1.25, color, 13)
    if i < len(steps) - 1:
        add_arrow(slide, x + 1.75, 2.67, x + 2.35, 2.67)
add_bullets(slide, [
    "골반 중심 기준 정규화로 사람 위치와 카메라 거리 영향 완화",
    "무릎·허리·팔꿈치 등 주요 관절각도 추가로 자세 오류 표현력 강화",
    "T프레임 단위 윈도우와 stride 조절로 학습 샘플 수 확보",
], 1.0, 4.82, 11.0, 1.2, 16)

# 7. Model Architecture
slide = add_slide("모델 아키텍처", "Spatial-Temporal Transformer 기반 Multi-Task 구조")
add_flow_box(slide, "입력\n좌표+각도", 0.9, 2.45, 1.55, 0.9, NAVY)
add_arrow(slide, 2.45, 2.9, 3.05, 2.9)
add_flow_box(slide, "Input Embedding\nPositional Encoding", 3.05, 2.32, 2.05, 1.15, BLUE, 12)
add_arrow(slide, 5.1, 2.9, 5.7, 2.9)
add_flow_box(slide, "Spatial\nSelf-Attention", 5.7, 2.32, 1.85, 1.15, TEAL, 12)
add_arrow(slide, 7.55, 2.9, 8.15, 2.9)
add_flow_box(slide, "Temporal\nSelf-Attention", 8.15, 2.32, 1.95, 1.15, GREEN, 12)
add_arrow(slide, 10.1, 2.9, 10.72, 2.9)
add_flow_box(slide, "Multi-Task\nHead", 10.72, 2.32, 1.55, 1.15, ORANGE, 12)
add_bullets(slide, [
    "Spatial Attention: 한 프레임 내 관절 간 관계 학습",
    "Temporal Attention: 프레임 흐름과 반복 동작 패턴 학습",
    "Task별 Head 분리로 분류 목적별 손실을 함께 최적화함",
], 1.0, 4.78, 10.8, 1.2, 16)

# 8. Multi-task labels
slide = add_slide("다중 과제 학습 설계", "공유 표현 학습 후 Task별 예측 Head 분리")
add_card(slide, "공유 Backbone", "ST-TR Encoder가 모든 Task에 공통 표현 제공\n좌표 변화·관절 관계·시간 패턴 통합", 0.95, 1.85, 4.0, 1.65, BLUE, 16, 13)
add_card(slide, "손실 함수", "L = L운동 + αL구간 + βL오류\nTask 난이도에 따라 가중치 조절", 0.95, 3.85, 4.0, 1.65, TEAL, 16, 13)
for i, (title, body, color) in enumerate([
    ("운동 종류", "9-class Softmax", BLUE),
    ("동작 구간", "3-class Softmax", GREEN),
    ("오류유형", "정상 포함 Softmax", ORANGE),
]):
    add_card(slide, title, body, 5.55, 1.75 + i * 1.55, 5.2, 1.05, color, 16, 14)
add_bullets(slide, [
    "운동 분류와 오류 분류가 서로 보완되는 특징을 공유",
    "구간 라벨을 통해 같은 동작 안의 시간적 의미를 모델에 제공",
    "오류 클래스 불균형은 class weight와 F1 기반 평가로 보정",
], 5.62, 6.18, 5.65, 0.75, 13)

# 9. Training
slide = add_slide("학습 및 검증 전략", "짧은 기간 안에 재현 가능한 실험 흐름 구축")
add_bullets(slide, [
    "Training/Validation 폴더를 그대로 분리하여 데이터 누수 방지",
    "Early Stopping, Cosine LR, AMP 적용으로 안정적인 학습 진행",
    "혼동행렬, 클래스별 F1, Attention Map으로 결과 해석 강화",
], 0.95, 1.9, 5.85, 2.35, 18)
add_card(slide, "기본 실험", "window T=64 또는 96\nstride=16 또는 32\nbatch size=32 기준 시작", 7.28, 1.82, 4.45, 1.55, BLUE)
add_card(slide, "튜닝 후보", "embedding dim, layer 수, head 수,\nloss weight, dropout 조합 비교", 7.28, 3.62, 4.45, 1.55, TEAL)
add_card(slide, "검증 기준", "Validation accuracy와 오류유형 macro-F1 중심 비교", 7.28, 5.42, 4.45, 0.9, ORANGE)

# 10. Metrics
slide = add_slide("평가 지표", "분류 정확도와 오류유형 F1-Score 중심")
metrics = [
    ("운동 종류 분류", "Accuracy", "95% 이상 목표", BLUE),
    ("정상/오류 판별", "Accuracy", "90% 이상 목표", TEAL),
    ("오류유형 분류", "Macro F1-Score", "85% 이상 목표", ORANGE),
]
for i, (name, metric, target, color) in enumerate(metrics):
    add_card(slide, name, f"{metric}\n{target}", 0.95 + i * 4.08, 2.05, 3.55, 2.0, color, 17, 17)
add_bullets(slide, [
    "전체 정확도뿐 아니라 클래스별 성능을 함께 확인",
    "오류유형은 불균형 가능성이 높아 macro-F1을 핵심 지표로 사용",
    "발표에는 confusion matrix와 대표 성공/실패 사례 포함",
], 1.05, 5.08, 11.0, 1.05, 16)

# 11. Schedule
slide = add_slide("3주 개발 일정", "전처리부터 데모까지 단계별 완성")
table = add_table(slide, 4, 3, 0.9, 1.78, 11.55, 4.65, ["주차", "Codex 구현 작업", "완료 산출물"], widths=[1.4, 6.3, 3.85])
rows = [
    ("1주차", "데이터 전처리, 라벨 매핑, DataLoader, 관절각도 계산", "전처리 코드\n샘플 검증 노트북"),
    ("2주차", "ST-TR 모델, 학습 스크립트, 하이퍼파라미터 튜닝", "학습 로그\n최적 모델 가중치"),
    ("3주차", "Attention Map, 스켈레톤 렌더링, 성능 분석, 데모", "시각화 결과\n발표 데모"),
]
for r, row in enumerate(rows, start=1):
    for c, text in enumerate(row):
        table.cell(r, c).text = text
        for p in table.cell(r, c).text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER if c != 1 else PP_ALIGN.LEFT
            for run in p.runs:
                set_run(run, 11.5, False, INK)
add_bullets(slide, [
    "Claude Code는 설계·리뷰·발표 구조 담당",
    "Codex는 구현·전처리·학습·시각화 담당",
    "매주 실행 가능한 산출물을 기준으로 진행 상황 점검",
], 1.05, 6.45, 11.1, 0.5, 13)

# 12. Collaboration
slide = add_slide("협업 구조", "Claude Code와 Codex 역할 분담 기반 개발")
add_card(slide, "Claude Code", "설계 방향 결정\n아키텍처 검토\n성능 분석 및 발표 구조 설계", 1.0, 2.0, 4.7, 2.65, PURPLE, 18, 15)
add_card(slide, "Codex", "전처리 코드 구현\nPyTorch 모델 및 학습 스크립트 작성\n시각화·테스트·데모 제작", 7.0, 2.0, 4.7, 2.65, BLUE, 18, 15)
add_arrow(slide, 5.78, 3.32, 6.82, 3.32, TEAL)
add_bullets(slide, [
    "설계와 구현을 분리하여 3주 일정 내 병렬 작업 가능",
    "코드 리뷰와 실험 결과 분석을 반복해 모델 품질 개선",
    "최종 발표는 구조·결과·데모가 연결되도록 구성",
], 1.2, 5.42, 10.6, 0.95, 15)

# 13. Expected Output
slide = add_slide("기대 산출물", "제안서 이후 구현 단계에서 완성할 결과물")
for i, (title, body, color) in enumerate([
    ("데이터 파이프라인", "원천 CSV/JSON에서 학습 가능한 tensor 생성", BLUE),
    ("ST-TR 모델", "운동·구간·오류유형을 동시에 예측", TEAL),
    ("시각화 데모", "스켈레톤 렌더링과 Attention Map 제공", ORANGE),
]):
    add_card(slide, title, body, 0.95 + i * 4.05, 2.0, 3.55, 2.05, color, 17, 14)
add_bullets(slide, [
    "교수님 피드백 이후 범위와 평가 기준을 확정",
    "1주차에는 데이터 샘플 검증과 라벨 체계 정리를 우선 진행",
    "최종 결과는 재현 가능한 코드와 발표용 데모로 제출",
], 1.05, 5.18, 11.0, 1.05, 16)

# 14. Closing
slide = add_slide("제안 요약", "실시간 운동 자세 교정 AI 코치 구현 가능성")
add_card(slide, "핵심 아이디어", "3D 관절 좌표 시계열을 ST-TR 모델에 입력하여 동작과 오류를 동시에 판단", 1.05, 1.85, 10.9, 1.25, BLUE, 18, 15)
add_card(slide, "기대 효과", "운동 피드백 자동화, 오류유형 정량 분석, 실시간 코치 데모 확장 가능", 1.05, 3.45, 10.9, 1.25, TEAL, 18, 15)
add_card(slide, "진행 계획", "3주 안에 전처리, 모델 학습, 시각화, 성능 분석까지 단계별 완성", 1.05, 5.05, 10.9, 1.25, ORANGE, 18, 15)


for slide in prs.slides:
    for shape in slide.shapes:
        if not getattr(shape, "has_text_frame", False):
            continue
        for p in shape.text_frame.paragraphs:
            for run in p.runs:
                run.font.name = FONT

prs.save(OUT)
print(OUT)
