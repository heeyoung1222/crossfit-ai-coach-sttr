from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pose_geometry import PoseGeometry, summarize_pose_geometry


ANGLE_INDEX = {
    "L_Knee": 0,
    "R_Knee": 1,
    "L_Elbow": 2,
    "R_Elbow": 3,
    "L_Hip": 4,
    "R_Hip": 5,
    "L_Shoulder": 6,
    "R_Shoulder": 7,
    "L_Ankle": 8,
    "R_Ankle": 9,
}


ERROR_COACHING = {
    "정상": "자세가 안정적입니다. 리듬을 유지하세요.",
    "가슴기울임오류": "가슴을 더 들어 올리고 상체를 정면으로 유지하세요.",
    "가슴및고관절오류": "가슴과 고관절을 함께 끌어올려 중심이 무너지지 않게 하세요.",
    "고관절및무릎신전부재오류": "고관절과 무릎을 끝까지 펴며 동작을 마무리하세요.",
    "고관절신장오류": "고관절을 더 길게 쓰며 일어나세요.",
    "고관절신전부재오류": "고관절을 끝까지 펴서 힙 드라이브를 완성하세요.",
    "고관절쏠림오류": "고관절이 한쪽으로 쏠리지 않도록 중심을 유지하세요.",
    "고관절오류": "골반을 중립으로 유지하고 고관절 중심으로 움직이세요.",
    "고관절이동오류": "고관절이 앞뒤로 흔들리지 않게 중심선을 유지하세요.",
    "발뒤꿈치오류": "발뒤꿈치를 바닥에 붙이고 체중을 안정적으로 분산하세요.",
    "어깨오류": "어깨 높이를 맞추고 견갑을 안정적으로 고정하세요.",
    "엉덩이하방오류": "엉덩이가 너무 빨리 떨어지지 않도록 하체와 상체를 함께 쓰세요.",
    "오버헤드팔중심오류": "팔이 머리 위 정렬을 유지하도록 수직으로 밀어 올리세요.",
    "팔꿈치및어깨비활성화오류": "팔꿈치와 어깨를 동시에 단단하게 고정하세요.",
    "팔꿈치비활성화오류": "팔꿈치를 더 적극적으로 펴서 힘을 전달하세요.",
    "팔꿈치오류": "팔꿈치 방향과 높이를 안정적으로 유지하세요.",
    "팔꿈치하방오류": "팔꿈치가 아래로 처지지 않도록 조금 더 들어 올리세요.",
    "팔동작오류": "팔 동작 경로를 일정하게 유지하세요.",
    "팔움직임오류": "좌우 팔의 움직임이 같은 리듬으로 가도록 맞추세요.",
    "팔자세오류": "손목-팔꿈치-어깨 정렬을 다시 맞추세요.",
    "풀동작오류": "당기는 동작에서 상체와 팔의 연결을 더 자연스럽게 만드세요.",
}


NORMAL_ERROR_LABELS = {"정상", "-", "Rule only", "Model not loaded"}
INACTIVE_PHASE_LABELS = {"준비", "복귀", "Preparation", "Recovery"}


@dataclass(frozen=True)
class PoseMeasurements:
    left_knee: float
    right_knee: float
    left_elbow: float
    right_elbow: float
    left_hip: float
    right_hip: float
    left_shoulder: float
    right_shoulder: float
    knee_angle_gap: float
    elbow_angle_gap: float
    wrist_overhead: bool


def _angle_deg(angles: np.ndarray, name: str) -> float:
    idx = ANGLE_INDEX[name]
    if angles.shape[1] <= idx:
        return 0.0
    recent = angles[-min(len(angles), 8) :, idx]
    return float(np.nanmedian(recent) * 180.0)


def _joint(norm_coords: np.ndarray, joint_names: list[str], name: str) -> np.ndarray:
    return norm_coords[-1, joint_names.index(name)]


def measure_pose(norm_coords: np.ndarray, angles: np.ndarray, joint_names: list[str]) -> PoseMeasurements:
    left_knee = _angle_deg(angles, "L_Knee")
    right_knee = _angle_deg(angles, "R_Knee")
    left_elbow = _angle_deg(angles, "L_Elbow")
    right_elbow = _angle_deg(angles, "R_Elbow")
    left_hip = _angle_deg(angles, "L_Hip")
    right_hip = _angle_deg(angles, "R_Hip")
    left_shoulder = _angle_deg(angles, "L_Shoulder")
    right_shoulder = _angle_deg(angles, "R_Shoulder")

    l_shoulder = _joint(norm_coords, joint_names, "LShoulder")
    r_shoulder = _joint(norm_coords, joint_names, "RShoulder")
    l_wrist = _joint(norm_coords, joint_names, "LWrist")
    r_wrist = _joint(norm_coords, joint_names, "RWrist")

    shoulder_y = float((l_shoulder[1] + r_shoulder[1]) / 2.0)
    wrist_y = float((l_wrist[1] + r_wrist[1]) / 2.0)
    wrist_overhead = wrist_y < shoulder_y - 0.12

    return PoseMeasurements(
        left_knee=left_knee,
        right_knee=right_knee,
        left_elbow=left_elbow,
        right_elbow=right_elbow,
        left_hip=left_hip,
        right_hip=right_hip,
        left_shoulder=left_shoulder,
        right_shoulder=right_shoulder,
        knee_angle_gap=abs(left_knee - right_knee),
        elbow_angle_gap=abs(left_elbow - right_elbow),
        wrist_overhead=wrist_overhead,
    )


def _exercise_group(exercise: str) -> str:
    if "스쿼트" in exercise:
        return "squat"
    if "데드리프트" in exercise or "하이풀" in exercise or "클린" in exercise:
        return "hinge"
    if "프레스" in exercise or "저크" in exercise:
        return "press"
    return "general"


def geometry_feedback(geometry: PoseGeometry) -> list[str]:
    messages: list[str] = []
    if geometry.camera_view == "side":
        messages.append("측면 시점 기준으로 고관절 각도와 몸통 기울기를 중점 분석 중입니다.")
    elif geometry.camera_view == "rear":
        messages.append("후면 시점 기준으로 좌우 균형과 중심 이동을 중점 분석 중입니다.")
    elif geometry.camera_view == "front":
        messages.append("정면 시점 기준으로 무릎과 골반의 좌우 정렬을 확인 중입니다.")
    return messages


def rule_feedback(
    measurements: PoseMeasurements,
    geometry: PoseGeometry,
    exercise: str,
    phase: str,
) -> list[str]:
    group = _exercise_group(exercise)
    feedback: list[str] = []
    active_phase = phase not in INACTIVE_PHASE_LABELS and phase not in {"-", "Rule only"}
    frontal_view = geometry.camera_view in {"front", "rear", "unknown"}

    if frontal_view and geometry.shoulder_level_gap > 0.18:
        feedback.append("어깨 높이 차이가 큽니다. 좌우 어깨를 수평에 가깝게 맞추세요.")
    if frontal_view and (geometry.hip_level_gap > 0.16 or geometry.hip_center_offset > 0.24):
        feedback.append("골반 중심이 흔들립니다. 발 중앙 위에 골반을 유지하세요.")
    if frontal_view and geometry.knee_to_ankle_ratio < 0.72:
        feedback.append("무릎이 안쪽으로 모입니다. 무릎을 발끝 방향으로 벌려주세요.")
    if frontal_view and measurements.knee_angle_gap > 24:
        feedback.append("좌우 무릎 굽힘이 다릅니다. 양쪽 무릎 각도를 비슷하게 맞추세요.")

    knee_mean = (measurements.left_knee + measurements.right_knee) / 2.0
    hip_mean = (measurements.left_hip + measurements.right_hip) / 2.0
    elbow_mean = (measurements.left_elbow + measurements.right_elbow) / 2.0

    if active_phase and group == "squat":
        if knee_mean > 145:
            feedback.append("스쿼트 깊이가 부족합니다. 엉덩이를 조금 더 낮춰보세요.")
        if geometry.torso_tilt_deg > 38:
            feedback.append("상체가 너무 숙여졌습니다. 가슴을 더 들어 올리세요.")
        if geometry.stance_width_ratio < 0.72:
            feedback.append("발 간격이 좁습니다. 골반 너비 정도로 발을 벌려보세요.")

    if active_phase and group == "hinge":
        if hip_mean < 42:
            feedback.append("고관절을 충분히 접지 못했습니다. 엉덩이를 뒤로 보내며 힌지를 만드세요.")
        if geometry.torso_tilt_deg > 58:
            feedback.append("몸통이 과하게 숙여집니다. 허리를 길게 유지한 채 당기세요.")
        if knee_mean < 58:
            feedback.append("무릎이 과하게 굽혀졌습니다. 엉덩이 중심의 힌지 동작을 유지하세요.")

    if active_phase and group == "press":
        if elbow_mean < 145:
            feedback.append("팔꿈치가 끝까지 펴지지 않았습니다. 팔을 수직으로 밀어 올리세요.")
        if not measurements.wrist_overhead or min(geometry.left_wrist_height_ratio, geometry.right_wrist_height_ratio) < 0.72:
            feedback.append("팔이 충분히 머리 위로 올라가지 않았습니다. 손목을 귀 옆까지 올리세요.")
        if frontal_view and measurements.elbow_angle_gap > 22:
            feedback.append("좌우 팔의 높이 차이가 큽니다. 양팔을 같은 속도로 밀어 주세요.")

    return feedback


def model_feedback(prediction: dict[str, Any]) -> list[str]:
    error = str(prediction.get("error", "-"))
    confidence = float(prediction.get("error_conf", 0.0) or 0.0)
    if error in {"-", "Rule only", "Model not loaded"}:
        return []
    if error == "정상":
        return [ERROR_COACHING[error]]
    if confidence < 0.18:
        return []
    return [ERROR_COACHING.get(error, f"{error}: 자세를 다시 확인하세요.")]


def detailed_coach_feedback(
    norm_coords: np.ndarray,
    angles: np.ndarray,
    joint_names: list[str],
    prediction: dict[str, Any],
    max_messages: int = 3,
) -> list[str]:
    if angles.size == 0 or norm_coords.size == 0:
        return ["전신이 화면 안에 보이도록 위치를 조정하세요."]

    exercise = str(prediction.get("exercise", "-"))
    phase = str(prediction.get("phase", "-"))
    measurements = measure_pose(norm_coords, angles, joint_names)
    geometry = summarize_pose_geometry(norm_coords, joint_names)

    messages: list[str] = []
    confidence = float(prediction.get("error_conf", 0.0) or 0.0)
    if confidence < 0.25 and str(prediction.get("error", "-")) not in NORMAL_ERROR_LABELS:
        messages.append("모델 신뢰도가 낮습니다. 동작을 천천히 다시 수행해 주세요.")

    for message in model_feedback(prediction) + rule_feedback(measurements, geometry, exercise, phase):
        if message not in messages:
            messages.append(message)

    if len(messages) < max_messages:
        for message in geometry_feedback(geometry):
            if message not in messages:
                messages.append(message)

    if not messages:
        messages.append("좋은 자세입니다. 현재 리듬을 유지하세요.")
    return messages[:max_messages]


def short_feedback_line(messages: list[str]) -> str:
    return " / ".join(messages[:2]) if messages else "좋은 자세입니다."


def build_tts_message(
    prediction: dict[str, Any],
    messages: list[str],
    geometry: PoseGeometry | None = None,
) -> str:
    phase = str(prediction.get("phase", "-"))
    if phase in INACTIVE_PHASE_LABELS or prediction.get("motion_active") is False:
        return ""

    exercise = str(prediction.get("exercise", "")).strip()
    error = str(prediction.get("error", "")).strip()
    main_message = messages[0].strip() if messages else ""
    if not exercise or not main_message:
        return ""

    if error in NORMAL_ERROR_LABELS:
        view_hint = ""
        if geometry is not None and geometry.camera_view in {"side", "rear"}:
            view_hint = f"{geometry.camera_view_label} 시점 기준으로 "
        return f"{exercise} 동작입니다. {view_hint}자세가 안정적입니다."
    return f"{exercise} 동작입니다. {main_message}"
