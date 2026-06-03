from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
)


OUT = Path(__file__).with_name("딥러닝_제안서_발표대본_10분.pdf")

FONT_REG = "MalgunGothic"
FONT_BOLD = "MalgunGothicBold"
pdfmetrics.registerFont(TTFont(FONT_REG, r"C:\Windows\Fonts\malgun.ttf"))
pdfmetrics.registerFont(TTFont(FONT_BOLD, r"C:\Windows\Fonts\malgunbd.ttf"))


styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="KTitle",
        fontName=FONT_BOLD,
        fontSize=18,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1F2A44"),
        spaceAfter=8,
    )
)
styles.add(
    ParagraphStyle(
        name="KSubTitle",
        fontName=FONT_REG,
        fontSize=10.5,
        leading=15,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#4E5A6A"),
        spaceAfter=12,
    )
)
styles.add(
    ParagraphStyle(
        name="SlideTitle",
        fontName=FONT_BOLD,
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1F2A44"),
        spaceBefore=7,
        spaceAfter=4,
    )
)
styles.add(
    ParagraphStyle(
        name="Meta",
        fontName=FONT_BOLD,
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#2F5F9E"),
        spaceAfter=3,
    )
)
styles.add(
    ParagraphStyle(
        name="Body",
        fontName=FONT_REG,
        fontSize=10.2,
        leading=16,
        textColor=colors.HexColor("#20242B"),
        alignment=TA_LEFT,
        spaceAfter=7,
    )
)
styles.add(
    ParagraphStyle(
        name="Tip",
        fontName=FONT_REG,
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#555F6F"),
        leftIndent=4,
        rightIndent=4,
    )
)


slides = [
    {
        "no": 1,
        "title": "표지",
        "time": "0:00-0:20",
        "point": "프로젝트 주제와 목표 소개",
        "script": (
            "안녕하십니까. 저희는 2026 딥러닝 프로젝트로 "
            "모션 기반 실시간 운동 자세 교정 AI 코치를 제안합니다. "
            "이 프로젝트는 3D 관절 좌표 데이터를 기반으로 사용자의 운동 자세를 분석하고, "
            "운동 종류와 동작 구간, 그리고 자세 오류 유형을 동시에 판단하는 AI 코치 시스템을 목표로 합니다."
        ),
    },
    {
        "no": 2,
        "title": "목차",
        "time": "0:20-0:35",
        "point": "발표 흐름 안내",
        "script": (
            "발표는 네 부분으로 진행하겠습니다. 먼저 연구 배경을 설명하고, "
            "사용할 데이터셋을 소개하겠습니다. 이후 전처리와 ST-TR 기반 방법론을 설명한 뒤, "
            "마지막으로 기대효과와 향후 확장 방향을 말씀드리겠습니다."
        ),
    },
    {
        "no": 3,
        "title": "연구 배경 전환",
        "time": "0:35-0:38",
        "point": "섹션 전환",
        "script": "먼저 연구 배경입니다.",
    },
    {
        "no": 4,
        "title": "연구 배경",
        "time": "0:38-1:18",
        "point": "홈트레이닝 증가, 자세 오류와 부상 위험",
        "script": (
            "최근 홈트레이닝과 개인 운동 환경이 확대되면서 전문 트레이너 없이 운동하는 사용자가 늘고 있습니다. "
            "하지만 잘못된 자세로 운동을 반복하면 부상 위험이 커집니다. 특히 크로스핏은 여러 관절이 동시에 움직이는 복합 동작이 많아, "
            "작은 자세 오류도 허리나 무릎 부상으로 이어질 수 있습니다. "
            "따라서 자세를 실시간으로 분석하고 교정 피드백을 제공하는 AI 코치가 필요합니다."
        ),
    },
    {
        "no": 5,
        "title": "데이터 전환",
        "time": "1:18-1:21",
        "point": "데이터 섹션 전환",
        "script": "다음은 본 프로젝트에서 사용하는 데이터입니다.",
    },
    {
        "no": 6,
        "title": "출처 및 확보",
        "time": "1:21-2:01",
        "point": "AI Hub 크로스핏 데이터와 입력 구성",
        "script": (
            "사용 데이터는 AI Hub의 크로스핏 동작 데이터입니다. 이 데이터는 2022년에 구축되고 2024년 1월에 갱신된 데이터로, "
            "공식 승인 절차를 통해 확보했습니다. 핵심 입력은 3D 키포인트 CSV이며, 36개 관절의 x, y, z 좌표가 프레임 단위로 저장되어 있습니다. "
            "즉 한 프레임은 총 108개 피처를 가집니다. "
            "또한 어노테이션 JSON에는 운동 종류, 오류 유형, 동작 시작과 종료 프레임, 시연자 정보가 포함되어 있습니다."
        ),
    },
    {
        "no": 7,
        "title": "대상 동작",
        "time": "2:01-2:31",
        "point": "9가지 크로스핏 동작",
        "script": (
            "분석 대상은 크로스핏의 핵심 9가지 동작입니다. 스쿼트 계열은 에어 스쿼트, 프런트 스쿼트, 오버헤드 스쿼트로 구성됩니다. "
            "프레스 계열은 숄더 프레스, 푸쉬 프레스, 저크 프레스이며, 데드리프트 계열은 데드리프트와 스모 데드리프트 하이 풀입니다. "
            "마지막으로 클린 계열의 메디신볼 클린이 포함됩니다. 각 동작에는 정상 자세와 다양한 오류 유형이 함께 포함되어 있습니다."
        ),
    },
    {
        "no": 8,
        "title": "데이터 구성",
        "time": "2:31-3:06",
        "point": "입력 데이터와 라벨 데이터",
        "script": (
            "입력 데이터는 36개 관절의 3차원 좌표로 구성되며, 각 행은 하나의 프레임을 의미합니다. "
            "라벨 데이터에서는 motion_category3를 운동 종류 분류 라벨로 사용하고, motion_category4를 정상 또는 오류 유형 라벨로 사용합니다. "
            "start_frame과 end_frame 정보는 동작 구간을 준비, 수행, 복귀 단계로 나누는 데 사용합니다. "
            "이 구조를 통해 하나의 입력 시퀀스로 세 가지 분류 문제를 동시에 학습할 수 있습니다."
        ),
    },
    {
        "no": 9,
        "title": "방법론 전환",
        "time": "3:06-3:09",
        "point": "방법론 섹션 전환",
        "script": "이제 방법론을 설명하겠습니다.",
    },
    {
        "no": 10,
        "title": "전처리 1",
        "time": "3:09-3:49",
        "point": "골반 중심 정규화와 관절각도",
        "script": (
            "첫 번째 전처리는 골반 중심 좌표 정규화입니다. 매 프레임마다 Hip 좌표를 원점으로 설정하고, "
            "나머지 관절을 골반 기준 상대 좌표로 변환합니다. 이렇게 하면 사람의 위치 차이를 줄이고, 자세 자체를 비교할 수 있습니다. "
            "두 번째는 관절 간 각도 계산입니다. 예를 들어 엉덩이, 무릎, 발목 세 관절을 이용해 무릎 각도를 계산하고, "
            "어깨, 엉덩이, 무릎을 이용해 허리 각도를 계산합니다. 이를 통해 좌표만으로는 부족한 생체역학적 정보를 추가합니다."
        ),
    },
    {
        "no": 11,
        "title": "전처리 2",
        "time": "3:49-4:19",
        "point": "슬라이딩 윈도우와 라벨 인코딩",
        "script": (
            "다음으로 연속된 T 프레임을 하나의 입력 시퀀스로 묶습니다. "
            "슬라이딩 윈도우 방식을 사용하면 하나의 긴 동작 영상에서 여러 학습 샘플을 만들 수 있습니다. "
            "라벨은 운동 종류 9개 클래스, 오류 유형 N개 클래스, 동작 구간 3개 클래스로 정수 인코딩합니다. "
            "이 과정을 통해 모델은 한 프레임이 아니라 동작의 시간적 흐름을 함께 학습할 수 있습니다."
        ),
    },
    {
        "no": 12,
        "title": "모델 구조",
        "time": "4:19-5:29",
        "point": "모델 아키텍처 흐름",
        "script": (
            "이 슬라이드에서는 모델 아키텍처를 중심으로 설명하겠습니다. "
            "입력은 T개 프레임으로 구성된 3D 스켈레톤 시퀀스이며, 각 프레임은 36개 관절과 x, y, z 좌표를 가집니다. "
            "먼저 Linear Projection을 통해 좌표 값을 모델이 처리할 수 있는 고차원 토큰으로 변환합니다. "
            "여기에 관절 순서를 나타내는 Joint Positional Encoding과 프레임 순서를 나타내는 Temporal Positional Encoding을 더합니다. "
            "이후 토큰은 ST-TR Encoder로 전달됩니다. Encoder 안에서는 Spatial Self-Attention, Temporal Self-Attention, Feed-Forward Network가 하나의 Transformer Block을 구성하고, 이 블록이 N번 반복됩니다. "
            "마지막으로 추출된 특징 벡터가 Multi-Task Head로 전달되어 운동 종류, 동작 구간, 오류 유형을 동시에 예측합니다."
        ),
    },
    {
        "no": 13,
        "title": "ST-TR",
        "time": "5:29-6:14",
        "point": "Spatial Attention과 Temporal Attention",
        "script": (
            "아키텍처 내부를 조금 더 보면, Spatial Self-Attention은 한 프레임 안에서 모든 관절 쌍의 관계를 동시에 학습합니다. "
            "예를 들어 데드리프트 자세를 판단할 때 손목과 발목, 엉덩이와 어깨처럼 서로 떨어진 관절도 함께 참조할 수 있습니다. "
            "그 다음 Temporal Self-Attention은 프레임 간 변화 패턴을 학습합니다. "
            "모델은 모든 프레임을 동시에 참고하여 현재 동작이 하강 중인지, 상승 중인지, 또는 복귀 중인지 파악할 수 있습니다. "
            "또한 Transformer 구조이기 때문에 LSTM보다 병렬 처리에 유리합니다."
        ),
    },
    {
        "no": 14,
        "title": "Attention Map",
        "time": "6:14-6:49",
        "point": "해석 가능성과 비교",
        "script": (
            "ST-TR의 장점은 Attention Map을 통해 해석 가능성을 확보할 수 있다는 점입니다. "
            "모델이 어떤 관절이나 시간 프레임에 높은 가중치를 두었는지 확인하면, 단순히 오류라고 판단하는 것을 넘어 "
            "왜 오류인지 설명할 수 있습니다. 비교 표에서 보듯이 LSTM은 관절 간 관계 표현이 약하고, ST-GCN은 인접 관절 중심으로 학습합니다. "
            "반면 ST-TR은 모든 관절 쌍과 장기 시계열 관계를 함께 볼 수 있습니다."
        ),
    },
    {
        "no": 15,
        "title": "Multi-Task Learning",
        "time": "6:49-7:29",
        "point": "세 가지 Task를 동시에 학습하는 이유",
        "script": (
            "본 프로젝트는 하나의 ST-TR 백본에서 세 가지 Task를 동시에 학습합니다. "
            "첫 번째는 9가지 운동 종류 분류, 두 번째는 준비, 수행, 복귀 단계 분류, 세 번째는 정상 또는 오류 유형 분류입니다. "
            "운동 종류를 알면 해당 운동에서 자주 발생하는 오류 패턴을 더 잘 판단할 수 있고, "
            "동작 구간을 알면 하강 중인지 상승 중인지에 따라 다른 자세 기준을 적용할 수 있습니다. "
            "따라서 세 모델을 따로 만드는 것보다 공유 백본에서 함께 학습하는 방식이 더 효율적입니다."
        ),
    },
    {
        "no": 16,
        "title": "출력 및 피드백",
        "time": "7:29-8:09",
        "point": "모델 출력과 교정 메시지",
        "script": (
            "모델의 최종 출력은 운동 종류, 동작 구간, 정상 또는 오류 유형입니다. "
            "예를 들어 모델이 가슴 및 고관절 오류를 예측하면, 해당 오류 유형에 맞춰 고관절을 충분히 접고 가슴을 펴라는 교정 메시지를 매핑할 수 있습니다. "
            "또한 Spatial Attention Map을 이용해 문제 관절이 LHip, RHip, Neck처럼 어디에 집중되어 있는지 보여줄 수 있습니다. "
            "마지막으로 스켈레톤 시각화를 통해 정상 자세와 오류 자세를 색상으로 비교하여 사용자에게 직관적인 피드백을 제공합니다."
        ),
    },
    {
        "no": 17,
        "title": "기대효과 전환",
        "time": "8:09-8:12",
        "point": "기대효과 섹션 전환",
        "script": "마지막으로 기대효과입니다.",
    },
    {
        "no": 18,
        "title": "기대효과",
        "time": "8:12-8:37",
        "point": "기술적, 실용적 기대효과",
        "script": (
            "기술적으로는 하나의 모델이 운동 분류, 구간 분류, 오류 판별을 동시에 처리하므로 효율적이고 상호 보완적인 학습이 가능합니다. "
            "Attention Map을 통해 어떤 관절이 문제인지 시각적으로 설명할 수 있다는 점도 장점입니다. "
            "실용적으로는 전문 트레이너 없이도 자세 교정 피드백을 받을 수 있어 운동 접근성이 높아지고, "
            "잘못된 자세를 조기에 감지해 부상 위험을 줄일 수 있습니다."
        ),
    },
    {
        "no": 19,
        "title": "향후 확장 방향",
        "time": "8:37-8:52",
        "point": "지원 운동 확대와 서비스화",
        "script": (
            "향후에는 AI Hub의 요가, 필라테스 등 다른 운동 데이터를 추가해 지원 동작을 확대할 수 있습니다. "
            "또한 모델을 경량화하면 모바일 앱이나 웹 서비스로 배포할 수 있으며, "
            "재활 운동이나 물리치료 자세 모니터링 시스템으로도 확장할 수 있습니다."
        ),
    },
    {
        "no": 20,
        "title": "마무리",
        "time": "8:52-9:00",
        "point": "감사 인사",
        "script": (
            "이상으로 모션 기반 실시간 운동 자세 교정 AI 코치 제안 발표를 마치겠습니다. "
            "경청해 주셔서 감사합니다."
        ),
    },
]


def make_summary_table():
    data = [["구간", "내용", "권장 시간"]]
    groups = [
        ("도입", "표지, 목차", "약 35초"),
        ("연구 배경", "문제 정의와 필요성", "약 43초"),
        ("데이터", "데이터 출처, 대상 동작, 라벨 구조", "약 1분 45초"),
        ("방법론", "전처리, 모델 아키텍처, ST-TR, Multi-Task, 피드백", "약 5분"),
        ("기대효과", "기대효과, 확장 방향, 마무리", "약 50초"),
    ]
    for row in groups:
        data.append(list(row))
    table = Table(data, colWidths=[28 * mm, 100 * mm, 35 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), FONT_REG),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7EEF8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1F2A44")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C4D3")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("LEADING", (0, 0), (-1, -1), 12),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFD")]),
            ]
        )
    )
    return table


def build_pdf():
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=14 * mm,
        title="딥러닝 제안서 발표대본 10분",
        author="Codex",
    )
    story = []
    story.append(Paragraph("딥러닝 제안서 발표 대본", styles["KTitle"]))
    story.append(Paragraph("모션 기반 실시간 운동 자세 교정 AI 코치 | 10분 이내 발표용", styles["KSubTitle"]))
    story.append(make_summary_table())
    story.append(Spacer(1, 7 * mm))
    story.append(
        Paragraph(
            "읽는 속도 팁: 전환 슬라이드는 빠르게 넘기고, Slide 12의 모델 아키텍처 설명은 반드시 포함함. 데이터·전처리·모델·피드백 슬라이드를 또렷하게 설명하면 전체 약 9분 내외로 녹화 가능함.",
            styles["Tip"],
        )
    )
    story.append(PageBreak())

    for item in slides:
        story.append(Paragraph(f"Slide {item['no']:02d}. {item['title']}", styles["SlideTitle"]))
        story.append(Paragraph(f"예상 시간: {item['time']}  |  핵심: {item['point']}", styles["Meta"]))
        story.append(Paragraph(item["script"], styles["Body"]))
        if item["no"] in {8, 16}:
            story.append(
                Paragraph(
                    "녹화 팁: 이 슬라이드는 표나 흐름도가 있으므로 마우스로 핵심 위치를 짚으며 천천히 말하면 전달력이 좋아짐.",
                    styles["Tip"],
                )
            )
        if item["no"] == 12:
            story.append(
                Paragraph(
                    "필수 포함: Input → Linear Projection → Positional Encoding → ST-TR Encoder × N → Multi-Task Head 흐름을 화면에서 순서대로 짚으며 설명함.",
                    styles["Tip"],
                )
            )
        if item["no"] in {10, 13, 15}:
            story.append(
                Paragraph(
                    "속도 팁: 개념 설명이 많은 구간이므로 문장 사이를 짧게 쉬어가며 읽는 것을 권장함.",
                    styles["Tip"],
                )
            )
        story.append(Spacer(1, 3.5 * mm))

    doc.build(story)


if __name__ == "__main__":
    build_pdf()
    print(OUT)
