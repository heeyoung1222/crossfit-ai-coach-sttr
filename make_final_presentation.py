from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path.cwd()
RUNS = ROOT / "runs"
OUT = ROOT / "AI_Coach_Final_Presentation_Draft.pptx"
MD = ROOT / "AI_Coach_Final_Presentation_Slides.md"


def load_json(relative_path: str) -> dict:
    return json.loads((RUNS / relative_path).read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


sttr_sample = load_json("sttr_sample_supervised/train_summary.json")
sample_exercise = load_json("sample_exercise_head/train_summary.json")
sample_error = load_json("sample_error_head/train_summary.json")
push_jerk = load_json("push_jerk_sample_head/train_summary.json")
press = load_json("press_specialist/train_summary.json")
push_jerk_specialist = load_json("push_jerk_specialist/train_summary.json")

ss_hold = sttr_sample["best_record"]["holdout"]
se_hold = sample_exercise["best_record"]["holdout"]
err_val = sample_error["best_record"]["val"]
pj_hold = push_jerk["best_record"]["holdout"]
press_val = press["best_record"]["val"]
pj_spec_val = push_jerk_specialist["best_record"]["val"]

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

NAVY = RGBColor(18, 32, 64)
BLUE = RGBColor(47, 111, 189)
TEAL = RGBColor(28, 150, 135)
AMBER = RGBColor(217, 139, 34)
LIGHT = RGBColor(244, 247, 251)
MID = RGBColor(101, 112, 132)
DARK = RGBColor(23, 32, 51)
WHITE = RGBColor(255, 255, 255)
LINE = RGBColor(214, 222, 235)
FONT = "Malgun Gothic"

slide_records: list[tuple[str, list[str]]] = []


def set_font(run, size: float = 16, bold: bool = False, color=DARK) -> None:
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_title(slide, title: str, subtitle: str = "", section: str = "") -> None:
    if section:
        sec = slide.shapes.add_shape(MSO_SHAPE.RIGHT_TRIANGLE, Inches(0), Inches(0), Inches(1.05), Inches(0.65))
        sec.fill.solid()
        sec.fill.fore_color.rgb = NAVY
        sec.line.color.rgb = NAVY
        box = slide.shapes.add_textbox(Inches(0.18), Inches(0.07), Inches(0.55), Inches(0.36))
        p = box.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = section
        set_font(r, 16, True, WHITE)

    box = slide.shapes.add_textbox(Inches(0.65), Inches(0.28), Inches(11.8), Inches(0.55))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    set_font(r, 26, True, DARK)

    if subtitle:
        box2 = slide.shapes.add_textbox(Inches(0.67), Inches(0.86), Inches(11.8), Inches(0.35))
        p2 = box2.text_frame.paragraphs[0]
        r2 = p2.add_run()
        r2.text = subtitle
        set_font(r2, 12.5, False, MID)

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.18), Inches(12.0), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = NAVY
    line.line.fill.background()


def add_box(slide, x: float, y: float, w: float, h: float, text: str, size: float = 14, bold: bool = False,
            color=DARK, fill=None, line=None, center: bool = False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill or RGBColor(255, 255, 255)
    shape.line.color.rgb = line or LINE
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.08)
    tf.margin_bottom = Inches(0.08)
    for i, line_text in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER if center else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = line_text
        set_font(r, size, bold, color)
    return shape


def add_bullets(slide, x: float, y: float, w: float, h: float, bullets: list[str], size: float = 15):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = "• " + bullet
        set_font(r, size, False, DARK)
    return box


def add_table(slide, x: float, y: float, w: float, h: float, headers: list[str], rows: list[list[str]], size: float = 10.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    for c, header in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for run in p.runs:
                set_font(run, size, True, WHITE)
    for r_i, row in enumerate(rows, start=1):
        for c_i, value in enumerate(row):
            cell = table.cell(r_i, c_i)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(255, 255, 255) if r_i % 2 else LIGHT
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    set_font(run, size, False, DARK)
    return shape


def add_placeholder(slide, x: float, y: float, w: float, h: float, title: str, detail: str = ""):
    return add_box(slide, x, y, w, h, title + ("\n" + detail if detail else ""), 13, True, NAVY, LIGHT, BLUE, True)


def add_flow(slide, x: float, y: float, labels: list[str], colors: list[RGBColor] | None = None,
             w: float = 1.55, h: float = 0.58, gap: float = 0.16):
    colors = colors or [BLUE] * len(labels)
    for i, label in enumerate(labels):
        sx = x + i * (w + gap)
        add_box(slide, sx, y, w, h, label, 9.3, True, WHITE, colors[i], colors[i], True)
        if i < len(labels) - 1:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + w + 0.03), Inches(y + 0.18), Inches(gap - 0.04), Inches(0.18))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = MID
            arrow.line.color.rgb = MID


def blank_slide():
    return prs.slides.add_slide(prs.slide_layouts[6])


# 1
s = blank_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
box = s.shapes.add_textbox(Inches(0.8), Inches(1.25), Inches(11.8), Inches(1.2))
p = box.text_frame.paragraphs[0]
r = p.add_run()
r.text = "모션 기반 실시간 운동 자세 교정 AI 코치"
set_font(r, 34, True, WHITE)
box2 = s.shapes.add_textbox(Inches(0.85), Inches(2.45), Inches(11.4), Inches(0.65))
p2 = box2.text_frame.paragraphs[0]
r2 = p2.add_run()
r2.text = "AI Hub CrossFit Skeleton Data + Spatial-Temporal Transformer + Sample-Level Coaching"
set_font(r2, 17, False, RGBColor(218, 229, 247))
add_box(s, 0.85, 5.85, 7.5, 0.55, "2026 딥러닝 프로젝트 | 정희영 · 이수빈 · 홍지성", 15, False, WHITE, NAVY, NAVY)
add_placeholder(s, 8.8, 4.7, 3.5, 1.35, "삽입 추천", "웹캠 데모 대표 캡처")
slide_records.append(("1. Title", ["프로젝트 제목, 팀원, 웹캠 데모 대표 이미지"]))

# 2
s = blank_slide()
add_title(s, "연구 배경 및 문제 정의", "홈트레이닝 환경에서 잘못된 자세를 실시간으로 감지하고 교정하는 AI 코치", "Ⅰ")
add_bullets(s, 0.9, 1.55, 6.1, 4.6, [
    "전문 트레이너 없이 운동하는 사용자가 증가하면서 자세 오류와 부상 위험이 커짐",
    "크로스핏은 스쿼트, 프레스, 데드리프트처럼 관절 협응이 큰 복합 동작으로 구성됨",
    "단순 운동 분류가 아니라 운동 종류, 동작 구간, 오류 유형을 함께 판단해야 실시간 코칭이 가능함",
    "제안서 목표: 웹캠 기반 실시간 자세 분석 + Transformer 기반 오류 감지 + 교정 피드백 제공",
])
add_placeholder(s, 7.4, 1.55, 4.9, 4.5, "삽입 자료", "제안서 연구 배경 이미지 또는 홈트레이닝 예시")
slide_records.append(("2. 연구 배경", ["홈트레이닝/크로스핏 문제 정의", "제안서 목표"]))

# 3
s = blank_slide()
add_title(s, "프로젝트 목표와 최종 구현 범위", "제안서의 Multi-Task ST-TR 구조를 실제 웹캠 코칭 시스템으로 확장", "Ⅰ")
add_table(s, 0.75, 1.45, 11.9, 2.6, ["구분", "제안서 목표", "최종 구현"], [
    ["입력", "3D Skeleton 시계열 + 관절 각도", "64프레임 × 26관절 × 3좌표 + 10각도 특징"],
    ["예측", "운동 종류 / 동작 구간 / 오류 유형", "Exercise 9-class / Phase 3-class / Error 21-class"],
    ["모델", "Spatial-Temporal Transformer", "Sample-Supervised ST-TR + Sample-Level 보정 Head"],
    ["서비스", "실시간 자세 피드백", "웹캠 웹페이지, 스켈레톤 오버레이, 다중 오류 피드백"],
], 10.5)
add_bullets(s, 0.95, 4.35, 11.2, 1.5, [
    "제안서의 핵심 모델 방향은 유지하되 실제 웹캠 시연 안정성을 위해 sample-level 판단을 추가함",
    "프레임 단위 예측보다 한 동작 전체의 맥락을 모아 최종 코칭 결과를 출력하도록 개선함",
])
slide_records.append(("3. 목표와 구현 범위", ["제안서 대비 최종 구현 비교"]))

# 4
s = blank_slide()
add_title(s, "Related Works: Skeleton Action Recognition", "관절 좌표 기반 운동 인식에서 ST-TR을 선택한 이유", "Ⅱ")
add_table(s, 0.75, 1.45, 11.9, 2.55, ["모델 계열", "정의", "장점", "한계"], [
    ["LSTM/GRU", "프레임 순서를 순차 처리", "시간 흐름 모델링", "관절 간 공간 관계 표현 약함"],
    ["ST-GCN", "관절을 그래프로 보고 인접 관절 관계 학습", "스켈레톤 구조 반영", "멀리 떨어진 관절 관계 제한"],
    ["ST-TR", "Self-Attention을 공간축과 시간축에 적용", "모든 관절쌍/프레임 관계 학습", "입력 품질과 전처리에 민감"],
], 9.8)
add_bullets(s, 0.95, 4.25, 11.4, 1.4, [
    "본 프로젝트는 손목-어깨-고관절-무릎처럼 멀리 떨어진 관절 관계가 중요하므로 Transformer 기반 ST-TR을 사용함",
    "시간 축 attention으로 준비-수행-복귀 흐름을 함께 반영함",
])
slide_records.append(("4. Related Works", ["LSTM, ST-GCN, ST-TR 비교"]))

# 5
s = blank_slide()
add_title(s, "데이터셋: AI Hub CrossFit 동작 데이터", "제안서에서 선정한 AI Hub 데이터를 전처리하여 학습/검증에 사용", "Ⅲ")
add_table(s, 0.75, 1.45, 5.8, 2.95, ["항목", "값"], [
    ["원천 데이터", "AI Hub 크로스핏 동작 데이터"],
    ["대상 운동", "9종"],
    ["오류 유형", "21종"],
    ["샘플 수", "Training 3,240 / Validation 405"],
    ["윈도우 수", "Training 58,214 / Validation 7,156"],
    ["최종 입력", "64 × 26 × 3 + 64 × 10"],
], 11)
add_table(s, 6.9, 1.45, 5.65, 2.95, ["운동군", "세부 동작"], [
    ["스쿼트", "에어스쿼트, 프런트스쿼트, 오버헤드스쿼트"],
    ["프레스", "숄더프레스, 푸쉬프레스, 저크프레스"],
    ["데드리프트", "데드리프트, 스모데드리프트하이풀"],
    ["클린", "메디신볼클린"],
], 10.5)
add_box(s, 0.9, 4.8, 11.5, 0.85, "삽입 추천: AI Hub 데이터 예시 이미지 또는 제안서의 대상 동작 표, 실제 CSV/JSON 화면", 13, False, MID, LIGHT, LINE)
slide_records.append(("5. 데이터셋", ["AI Hub 데이터, 9운동, 21오류, 샘플/윈도우 수"]))

# 6
s = blank_slide()
add_title(s, "라벨 구조와 Multi-Task 문제 정의", "하나의 입력 시퀀스에서 세 가지 예측을 동시에 수행", "Ⅲ")
add_table(s, 0.85, 1.45, 11.65, 2.6, ["Task", "라벨 필드", "클래스 수", "역할"], [
    ["Task 1", "motion_category3", "9-class", "운동 종류 분류"],
    ["Task 2", "start/end frame 기반 phase", "3-class", "준비 / 수행 / 복귀 구간 분류"],
    ["Task 3", "motion_category4", "21-class", "정상 및 오류 유형 분류"],
], 12)
add_bullets(s, 0.95, 4.25, 11.4, 1.4, [
    "운동 종류를 알면 해당 운동에서 가능한 오류 기준을 적용할 수 있음",
    "동작 구간을 알면 준비/복귀 구간에서는 오류 판단을 보류하고 수행 구간에서만 코칭할 수 있음",
    "오류 유형은 코칭 메시지와 직접 연결되는 최종 의사결정 항목임",
])
slide_records.append(("6. 라벨과 Task", ["Exercise, Phase, Error 정의"]))

# 7
s = blank_slide()
add_title(s, "전처리 파이프라인", "위치 차이를 줄이고 자세 자체의 움직임을 모델 입력으로 구성", "Ⅲ")
add_flow(s, 0.85, 1.55, ["CSV/JSON", "라벨 매칭", "Hip 정규화", "10개 각도", "64-frame Window", "ST-TR 입력"], [BLUE, BLUE, TEAL, TEAL, AMBER, NAVY], 1.7, 0.62, 0.17)
add_table(s, 0.9, 2.65, 5.7, 2.6, ["전처리", "설명"], [
    ["좌표 정규화", "Hip 중심 기준 상대 좌표화"],
    ["각도 특징", "좌/우 Knee, Elbow, Hip, Shoulder, Ankle"],
    ["Window", "연속 64프레임을 하나의 입력 시퀀스로 구성"],
    ["Stride", "16프레임 간격으로 윈도우 생성"],
], 10.5)
add_placeholder(s, 7.1, 2.65, 5.0, 2.6, "Figure 삽입 위치", "전처리 흐름도 또는 64-window 시각화")
slide_records.append(("7. 전처리", ["Hip 정규화, 10각도, 64-window"]))

# 8
s = blank_slide()
add_title(s, "메인 모델: Sample-Supervised ST-TR", "ST-TR 백본은 유지하고 웹캠 코칭에 맞게 sample-level 학습을 추가", "Ⅲ")
add_table(s, 0.8, 1.45, 5.7, 2.7, ["항목", "정의"], [
    ["모델", "Spatial-Temporal Transformer 기반 Multi-Task Classifier"],
    ["입력", "3D Skeleton Sequence (64×26×3) + Angle Features (64×10)"],
    ["학습 방식", "Window-level feature를 sample-level로 pooling"],
    ["출력", "Exercise / Phase / Error Head"],
], 10.2)
add_table(s, 6.75, 1.45, 5.75, 2.7, ["Holdout 성능", "Accuracy", "Macro F1"], [
    ["Exercise Class", pct(ss_hold["sample_exercise_acc"]), pct(ss_hold["sample_exercise_macro_f1"])],
    ["Phase Class", pct(ss_hold["phase_acc"]), pct(ss_hold["phase_macro_f1"])],
    ["Error Type", pct(ss_hold["sample_error_acc"]), pct(ss_hold["sample_error_macro_f1"])],
], 11)
add_box(s, 0.95, 4.55, 11.4, 0.85, "삽입 추천: 직접 만든 최종 모델 Figure. Encoder-Decoder가 아니라 Encoder-only Classification Transformer 구조로 표시", 13, False, MID, LIGHT, LINE)
slide_records.append(("8. 메인 모델", ["Sample-Supervised ST-TR 정의와 holdout 성능"]))

# 9
s = blank_slide()
add_title(s, "ST-TR Encoder 구조", "공간 Attention과 시간 Attention으로 관절 관계와 동작 흐름을 학습", "Ⅲ")
add_flow(s, 1.0, 1.55, ["Joint/Angle Embedding", "Spatial Pos. Enc.", "Temporal Pos. Enc.", "N×ST-TR Encoder", "Global Pooling", "Multi-Task Head"], [BLUE, TEAL, TEAL, NAVY, AMBER, BLUE], 1.75, 0.65, 0.18)
add_table(s, 0.95, 2.75, 11.4, 2.3, ["구성 요소", "정의", "예시"], [
    ["Spatial Self-Attention", "같은 프레임 안에서 관절 간 관계 학습", "데드리프트: 어깨-고관절-손목 관계"],
    ["Temporal Self-Attention", "여러 프레임 중 중요한 순간 학습", "저크프레스: 무릎 반동 후 팔 상승"],
    ["FFN", "Attention 결과를 비선형 변환하여 특징 재조합", "각도 변화 + 위치 변화 조합"],
    ["Global Pooling", "윈도우 전체 정보를 하나의 표현으로 요약", "64프레임 동작 맥락"],
], 10.2)
slide_records.append(("9. ST-TR Encoder", ["Spatial/Temporal Attention, FFN, Pooling 정의"]))

# 10
s = blank_slide()
add_title(s, "Multi-Task Head", "운동 종류, 동작 구간, 오류 유형을 동시에 예측", "Ⅲ")
add_table(s, 0.8, 1.45, 11.8, 2.6, ["Head", "출력", "활용"], [
    ["Exercise Head", "9개 운동 종류", "운동별 오류 규칙과 화면 표시"],
    ["Phase Head", "준비 / 수행 / 복귀", "준비·복귀 구간에서는 오류 판단 보류"],
    ["Error Head", "정상 + 20개 오류 유형", "코칭 메시지 생성"],
], 12)
add_bullets(s, 0.95, 4.25, 11.4, 1.4, [
    "세 Head는 같은 ST-TR Encoder 표현을 공유하므로 운동 맥락과 오류 판별이 서로 보완됨",
    "실제 웹캠에서는 Phase가 수행일 때만 Exercise와 Error를 적극적으로 표시하도록 후처리함",
])
slide_records.append(("10. Multi-Task Head", ["3개 Head 정의와 활용"]))

# 11
s = blank_slide()
add_title(s, "Sample-Level 판단을 추가한 이유", "프레임 하나보다 한 번의 반복 동작 전체가 코칭에 더 적합", "Ⅲ")
add_table(s, 0.8, 1.45, 11.8, 2.5, ["구분", "Window-Level", "Sample-Level"], [
    ["판단 단위", "64프레임 윈도우 각각", "한 동작 sample의 여러 window 통합"],
    ["장점", "짧은 구간 반응 빠름", "동작 전체 맥락 반영, 예측 흔들림 감소"],
    ["웹캠 적용", "순간 자세 변화에 민감", "실제 코칭 결과로 사용하기 적합"],
], 12)
add_table(s, 1.15, 4.45, 10.9, 1.2, ["Sample-Supervised ST-TR Holdout", "Exercise", "Phase", "Error"], [
    ["Accuracy", pct(ss_hold["sample_exercise_acc"]), pct(ss_hold["phase_acc"]), pct(ss_hold["sample_error_acc"])],
    ["Macro F1", pct(ss_hold["sample_exercise_macro_f1"]), pct(ss_hold["phase_macro_f1"]), pct(ss_hold["sample_error_macro_f1"])],
], 12)
slide_records.append(("11. Sample-Level 판단", ["window-level과 sample-level 비교"]))

# 12
s = blank_slide()
add_title(s, "보조 모델 정의와 역할", "전체 운동 보정 + 프레스 계열 세부 보정을 분리하여 실시간 안정성 향상", "Ⅲ")
add_table(s, 0.55, 1.35, 12.25, 3.25, ["모델", "정의", "대상", "검증 성능"], [
    ["Sample Exercise Head", "ST-TR window logits/history 기반 운동 종류 보정", "전체 9개 운동", f"Holdout Acc {pct(se_hold['accuracy'])}"],
    ["Sample Error Head", "ST-TR error logits/history 기반 오류 유형 보정", "Error 21-class", f"Val Acc {pct(err_val['accuracy'])}"],
    ["Press Specialist", "프레스 계열 특징 기반 3-class 보조 모델", "숄더/푸쉬/저크", f"Val Acc {pct(press_val['accuracy'])}"],
    ["Push-Jerk Sample Head", "푸쉬/저크 이진 sample-level 보정 모델", "푸쉬 vs 저크", f"Holdout Acc {pct(pj_hold['accuracy'])}"],
    ["Push-Jerk Specialist", "무릎 재굽힘/손목 상승 타이밍 기반 이진 보조 모델", "푸쉬 vs 저크", f"Val Acc {pct(pj_spec_val['accuracy'])}"],
], 9.2)
add_box(s, 0.8, 4.95, 11.8, 1.05, "스쿼트/데드리프트가 빠진 것이 아니라 Sample Exercise Head가 전체 9개 운동을 보정한다. 프레스만 별도 Specialist를 둔 이유는 숄더/푸쉬/저크의 동작 유사도가 높기 때문이다.", 13, False, DARK, LIGHT, LINE)
slide_records.append(("12. 보조 모델", ["각 보조 모델 정의와 성능", "프레스 specialist 이유"]))

# 13
s = blank_slide()
add_title(s, "최종 시스템 흐름", "학습 모델과 웹캠 후처리를 결합한 실시간 AI 코치", "Ⅲ")
add_flow(s, 0.65, 1.45, ["Webcam", "MediaPipe Pose", "26 Joint Mapping", "64-frame Buffer", "ST-TR", "Sample Heads", "Rule Guard", "Feedback UI"], [BLUE, BLUE, TEAL, TEAL, NAVY, NAVY, AMBER, BLUE], 1.42, 0.62, 0.12)
add_table(s, 0.8, 2.7, 5.9, 2.6, ["단계", "역할"], [
    ["Pose Tracking", "웹캠 영상에서 관절 좌표 추출 및 스켈레톤 오버레이"],
    ["Buffering", "64프레임 누적 후 모델 입력 생성"],
    ["Inference", "Exercise, Phase, Error 예측"],
    ["Correction", "sample-level head와 운동별 가능 오류 필터 적용"],
    ["Feedback", "오류 유형을 교정 메시지로 매핑"],
], 10.2)
add_placeholder(s, 7.1, 2.7, 5.0, 2.6, "실제 웹캠 UI 캡처 삽입", "오른쪽 metric panel + 왼쪽 skeleton overlay")
slide_records.append(("13. 최종 시스템 흐름", ["웹캠부터 피드백까지 파이프라인"]))

# 14
s = blank_slide()
add_title(s, "실험 설정", "AI Hub 공식 Training/Validation split을 유지하고 Validation 내부를 calibration/holdout으로 나눔", "Ⅳ")
add_table(s, 0.8, 1.45, 11.8, 2.8, ["항목", "설정"], [
    ["공식 split", "Training 3,240 samples / Validation 405 samples"],
    ["Window 생성", "window_size=64, stride=16"],
    ["학습 제어", "early stopping, dropout, weight decay, label smoothing, EMA/AMP 적용"],
    ["Calibration", "Validation 중 모델 선택·early stopping에 사용"],
    ["Holdout", "모델 선택에는 사용하지 않고 최종 확인용으로 사용"],
], 11)
add_bullets(s, 0.95, 4.75, 11.2, 1.1, [
    "직접 sample 중복은 없지만 AI Hub 공식 split 특성상 actor-level overlap은 존재하므로, 발표에서는 validation-holdout 기준이라고 명확히 표기함",
    "웹캠 시연은 학습 데이터가 아닌 실제 카메라 입력으로 동작 확인",
], 13.5)
slide_records.append(("14. 실험 설정", ["split, calibration, holdout 정의"]))

# 15
s = blank_slide()
add_title(s, "최종 성능 요약", "최종 발표에는 범위가 아닌 정확한 holdout 수치를 사용", "Ⅳ")
add_table(s, 1.1, 1.6, 11.0, 3.0, ["예측 항목", "Accuracy", "Macro F1", "평가 기준"], [
    ["Exercise Class", pct(ss_hold["sample_exercise_acc"]), pct(ss_hold["sample_exercise_macro_f1"]), "Sample-Supervised ST-TR Holdout"],
    ["Phase Class", pct(ss_hold["phase_acc"]), pct(ss_hold["phase_macro_f1"]), "Sample-Supervised ST-TR Holdout"],
    ["Error Type", pct(ss_hold["sample_error_acc"]), pct(ss_hold["sample_error_macro_f1"]), "Sample-Supervised ST-TR Holdout"],
    ["Push Press vs Jerk Press", pct(pj_hold["accuracy"]), pct(pj_hold["macro_f1"]), "Push-Jerk Sample Head Holdout"],
], 11.5)
add_box(s, 1.1, 5.05, 11.0, 0.75, "발표 멘트: 최종 시스템은 window 하나를 맞히는 것이 아니라, 한 번의 운동 반복 전체를 보고 코칭하는 sample-level 성능을 기준으로 평가했다.", 13.5, False, DARK, LIGHT, LINE)
slide_records.append(("15. 최종 성능 요약", ["정확한 최종 성능표"]))

# 16
s = blank_slide()
add_title(s, "운동 종류별 성능", "스쿼트/데드리프트 계열도 Sample Exercise Head에서 전체 9종으로 보정", "Ⅳ")
rows = [[c["exercise"], f"{c['correct']}/{c['total']}", pct(c["accuracy"])] for c in se_hold["per_class"]]
add_table(s, 0.75, 1.35, 12.0, 4.5, ["운동 종류", "정답/전체", "Holdout Accuracy"], rows, 10.4)
add_box(s, 0.85, 6.05, 11.7, 0.55, f"Sample Exercise Head 전체 Holdout Accuracy: {pct(se_hold['accuracy'])}, Macro F1: {pct(se_hold['macro_f1'])}", 13, True, NAVY, LIGHT, LINE)
slide_records.append(("16. 운동 종류별 성능", ["전체 9개 운동 per-class 성능"]))

# 17
s = blank_slide()
add_title(s, "프레스 계열 세부 구분", "푸쉬프레스와 저크프레스의 유사성을 별도 보조 모델로 보완", "Ⅳ")
add_table(s, 0.8, 1.45, 5.8, 2.6, ["모델", "Accuracy", "Macro F1"], [
    ["Press Specialist 3-class", pct(press_val["accuracy"]), pct(press_val["macro_f1"])],
    ["Push-Jerk Specialist", pct(pj_spec_val["accuracy"]), pct(pj_spec_val["macro_f1"])],
    ["Push-Jerk Sample Head", pct(pj_hold["accuracy"]), pct(pj_hold["macro_f1"])],
], 11.5)
add_table(s, 7.0, 1.45, 5.35, 2.6, ["구분", "정답/전체", "Accuracy"], [
    [c["exercise"], f"{c['correct']}/{c['total']}", pct(c["accuracy"])] for c in pj_hold["per_class"]
], 11.5)
add_bullets(s, 0.95, 4.55, 11.3, 1.1, [
    "숄더프레스는 팔만 밀고, 푸쉬프레스는 무릎 반동을 사용하며, 저크프레스는 다시 무릎을 굽혀 받는 패턴이 핵심 차이임",
    "따라서 손목 상승 타이밍, 고관절/무릎 재굽힘, 팔꿈치 각도 변화 특징을 별도로 사용함",
], 13.5)
slide_records.append(("17. 프레스 세부 구분", ["Press Specialist와 Push-Jerk 성능"]))

# 18
s = blank_slide()
add_title(s, "실시간 웹캠 AI 코치 구현", "브라우저에서 사용자의 동작을 보고 예측 결과와 교정 피드백을 출력", "Ⅴ")
add_placeholder(s, 0.75, 1.35, 7.0, 4.8, "여기에 실제 웹캠 시연 영상 삽입", "준비 자세 → 운동 수행 → 오류/정상 피드백 변화")
add_table(s, 8.0, 1.35, 4.6, 2.6, ["UI 영역", "내용"], [
    ["좌측", "웹캠 영상 + 관절 포인트/연결선"],
    ["우측 상단", "Exercise / Phase / Error confidence"],
    ["우측 하단", "코치 피드백 메시지"],
    ["하단", "모델 로딩 상태"],
], 10.8)
add_box(s, 8.0, 4.35, 4.6, 1.65, "삽입 위치 추천: 이 슬라이드에서 영상 자동재생 또는 클릭 재생을 넣고, 바로 다음에 라이브 데모로 넘어가면 자연스럽다.", 12.5, False, DARK, LIGHT, LINE)
slide_records.append(("18. 웹캠 구현", ["실제 웹캠 영상 삽입 위치"]))

# 19
s = blank_slide()
add_title(s, "결론", "제안서의 ST-TR 기반 AI 코치 아이디어를 실제 동작 가능한 시스템으로 구현", "Ⅵ")
add_bullets(s, 0.9, 1.55, 11.7, 3.0, [
    f"Sample-Supervised ST-TR 기준 Exercise {pct(ss_hold['sample_exercise_acc'])}, Phase {pct(ss_hold['phase_acc'])}, Error {pct(ss_hold['sample_error_acc'])} 달성",
    "프레임 단위 예측의 흔들림을 sample-level 판단으로 줄여 실제 코칭에 맞는 결과로 개선",
    "프레스 계열처럼 서로 유사한 동작은 Specialist Head를 추가해 세부 구분 안정화",
    "웹캠 기반 스켈레톤 오버레이와 코칭 메시지까지 연결하여 발표 시연 가능한 형태로 완성",
], 15.5)
add_box(s, 0.95, 5.35, 11.4, 0.8, "핵심 메시지: 단순 분류 모델이 아니라, 운동 종류·동작 구간·오류 유형을 함께 판단하는 실시간 자세 교정 AI 코치 시스템이다.", 14.5, True, NAVY, LIGHT, LINE)
slide_records.append(("19. 결론", ["핵심 성과 요약"]))

# 20
s = blank_slide()
add_title(s, "How to Apply", "실제 사용 절차와 확장 가능성", "Ⅵ")
add_table(s, 0.75, 1.35, 6.0, 3.2, ["사용 단계", "내용"], [
    ["1. 카메라 시작", "전신이 보이도록 위치 조정"],
    ["2. 준비 자세", "2~3초 가만히 서서 초기 프레임 안정화"],
    ["3. 운동 수행", "64프레임 누적 후 예측 및 코칭 시작"],
    ["4. 피드백 확인", "운동 종류, 구간, 오류 유형, 교정 메시지 확인"],
    ["5. 반복", "복귀 자세로 돌아오면 다음 반복 준비"],
], 10.8)
add_table(s, 7.1, 1.35, 5.45, 3.2, ["확장 방향", "설명"], [
    ["운동 종목 확대", "AI Hub 요가/필라테스/재활 데이터 추가"],
    ["웹 서비스화", "브라우저 기반 코치 UI 고도화"],
    ["모바일 경량화", "모델 압축 및 온디바이스 추론"],
    ["피드백 고도화", "관절별 Attention/오류 근거 시각화"],
], 10.8)
add_box(s, 0.9, 5.2, 11.5, 0.8, "삽입 추천: 마지막에는 실제 라이브 데모 QR 또는 데모 영상 링크, 모델 구조 Figure, 최종 성능표를 부록으로 이어 붙이면 좋다.", 13, False, MID, LIGHT, LINE)
slide_records.append(("20. How to Apply", ["사용 절차와 확장 방향"]))

prs.save(OUT)

lines = ["# AI Coach 최종 발표자료 슬라이드별 내용\n\n"]
for title, bullets in slide_records:
    lines.append(f"## {title}\n")
    for bullet in bullets:
        lines.append(f"- {bullet}\n")
    lines.append("\n")

lines.append("## 정확한 최종 성능\n")
lines.append(f"- Exercise Class: Accuracy {pct(ss_hold['sample_exercise_acc'])}, Macro F1 {pct(ss_hold['sample_exercise_macro_f1'])}\n")
lines.append(f"- Phase Class: Accuracy {pct(ss_hold['phase_acc'])}, Macro F1 {pct(ss_hold['phase_macro_f1'])}\n")
lines.append(f"- Error Type: Accuracy {pct(ss_hold['sample_error_acc'])}, Macro F1 {pct(ss_hold['sample_error_macro_f1'])}\n")
lines.append(f"- Push Press vs Jerk Press: Accuracy {pct(pj_hold['accuracy'])}, Macro F1 {pct(pj_hold['macro_f1'])}\n\n")
lines.append("## 영상/그림 삽입 위치\n")
lines.append("- Slide 5: AI Hub 데이터 예시 또는 대상 동작 이미지\n")
lines.append("- Slide 7: 전처리 흐름도 또는 64-window 시각화\n")
lines.append("- Slide 8 또는 9: 최종 모델 Figure\n")
lines.append("- Slide 13: 최종 시스템 파이프라인 Figure\n")
lines.append("- Slide 18: 실제 웹캠 시연 영상 또는 캡처\n")
MD.write_text("".join(lines), encoding="utf-8")

print(OUT)
print(MD)
