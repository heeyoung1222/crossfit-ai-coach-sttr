from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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
    "정상": "좋은 자세임. 현재 리듬 유지",
    "가슴기울임오류": "가슴을 더 세우고 시선은 정면",
    "가슴및고관절오류": "가슴을 세우고 고관절을 먼저 접기",
    "고관절및무릎신전부재오류": "일어날 때 고관절과 무릎을 끝까지 펴기",
    "고관절신장오류": "허리를 꺾지 말고 골반을 중립으로 유지",
    "고관절신전부재오류": "마지막 지점에서 엉덩이를 완전히 펴기",
    "고관절쏠림오류": "골반이 한쪽으로 밀리지 않게 중앙 유지",
    "고관절오류": "엉덩이를 뒤로 빼며 고관절 중심으로 움직이기",
    "고관절이동오류": "골반이 앞뒤로 흔들리지 않게 복부 고정",
    "발뒤꿈치오류": "발뒤꿈치를 바닥에 붙이고 발 전체로 밀기",
    "어깨오류": "어깨 높이를 맞추고 견갑을 안정화",
    "엉덩이하방오류": "엉덩이가 과하게 떨어지지 않게 깊이 조절",
    "오버헤드팔중심오류": "팔을 귀 옆 수직선에 맞추기",
    "팔꿈치및어깨비활성화오류": "팔꿈치와 어깨를 동시에 단단히 고정",
    "팔꿈치비활성화오류": "팔꿈치를 끝까지 펴고 흔들림 줄이기",
    "팔꿈치오류": "팔꿈치 방향을 일정하게 유지",
    "팔꿈치하방오류": "팔꿈치가 아래로 떨어지지 않게 올리기",
    "팔동작오류": "팔 경로를 몸 중심선 가까이 유지",
    "팔움직임오류": "팔을 흔들지 말고 같은 경로로 움직이기",
    "팔자세오류": "손목-팔꿈치-어깨 정렬 맞추기",
    "풀동작오류": "당기는 동작에서 팔보다 하체 힘을 먼저 사용",
}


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
    shoulder_level_gap: float
    hip_level_gap: float
    knee_angle_gap: float
    elbow_angle_gap: float
    hip_center_offset: float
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
    l_hip = _joint(norm_coords, joint_names, "LHip")
    r_hip = _joint(norm_coords, joint_names, "RHip")
    l_ankle = _joint(norm_coords, joint_names, "LAnkle")
    r_ankle = _joint(norm_coords, joint_names, "RAnkle")
    l_wrist = _joint(norm_coords, joint_names, "LWrist")
    r_wrist = _joint(norm_coords, joint_names, "RWrist")

    shoulder_level_gap = abs(float(l_shoulder[1] - r_shoulder[1]))
    hip_level_gap = abs(float(l_hip[1] - r_hip[1]))
    ankle_center_x = float((l_ankle[0] + r_ankle[0]) / 2.0)
    hip_center_x = float((l_hip[0] + r_hip[0]) / 2.0)
    hip_center_offset = abs(hip_center_x - ankle_center_x)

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
        shoulder_level_gap=shoulder_level_gap,
        hip_level_gap=hip_level_gap,
        knee_angle_gap=abs(left_knee - right_knee),
        elbow_angle_gap=abs(left_elbow - right_elbow),
        hip_center_offset=hip_center_offset,
        wrist_overhead=wrist_overhead,
    )


def _exercise_group(exercise: str) -> str:
    if "스쿼트" in exercise:
        return "squat"
    if "데드리프트" in exercise or "클린" in exercise:
        return "hinge"
    if "프레스" in exercise or "저크" in exercise:
        return "press"
    return "general"


def rule_feedback(measurements: PoseMeasurements, exercise: str, phase: str) -> list[str]:
    group = _exercise_group(exercise)
    feedback: list[str] = []
    active_phase = phase in {"수행", "복귀", "Rule only", "-"}

    if measurements.shoulder_level_gap > 0.22:
        feedback.append("어깨 높이 차이 큼. 양쪽 어깨 수평 유지")
    if measurements.hip_level_gap > 0.22 or measurements.hip_center_offset > 0.35:
        feedback.append("골반이 한쪽으로 쏠림. 양발 중앙에 골반 유지")
    if measurements.knee_angle_gap > 24:
        feedback.append("좌우 무릎 굽힘 차이 큼. 양쪽 무릎 각도 맞추기")

    knee_mean = (measurements.left_knee + measurements.right_knee) / 2.0
    hip_mean = (measurements.left_hip + measurements.right_hip) / 2.0
    elbow_mean = (measurements.left_elbow + measurements.right_elbow) / 2.0

    if active_phase and group == "squat":
        if knee_mean > 145:
            feedback.append("스쿼트 깊이 부족. 엉덩이를 조금 더 낮추기")
        if knee_mean < 45:
            feedback.append("너무 깊게 주저앉음. 무릎과 허리 긴장 유지")
        if hip_mean < 55:
            feedback.append("상체가 무너짐. 가슴을 세우고 복부 고정")

    if active_phase and group == "hinge":
        if hip_mean < 55:
            feedback.append("고관절이 과하게 접힘. 허리 중립 유지")
        if knee_mean < 70:
            feedback.append("무릎을 너무 많이 굽힘. 힙힌지 중심으로 이동")
        if hip_mean > 155 and "복귀" not in phase:
            feedback.append("고관절 사용 부족. 엉덩이를 뒤로 보내기")

    if active_phase and group == "press":
        if elbow_mean < 145:
            feedback.append("팔꿈치가 덜 펴짐. 머리 위에서 팔꿈치 잠그기")
        if not measurements.wrist_overhead:
            feedback.append("손이 충분히 올라가지 않음. 손목을 어깨 위로")
        if measurements.elbow_angle_gap > 22:
            feedback.append("좌우 팔 펴짐 차이 큼. 양팔을 같이 밀기")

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
    return [ERROR_COACHING.get(error, f"{error}: 자세 재확인")]


def detailed_coach_feedback(
    norm_coords: np.ndarray,
    angles: np.ndarray,
    joint_names: list[str],
    prediction: dict[str, Any],
    max_messages: int = 3,
) -> list[str]:
    if angles.size == 0 or norm_coords.size == 0:
        return ["관절 인식 중. 전신이 화면에 보이게 서기"]

    exercise = str(prediction.get("exercise", "-"))
    phase = str(prediction.get("phase", "-"))
    measurements = measure_pose(norm_coords, angles, joint_names)

    messages: list[str] = []
    confidence = float(prediction.get("error_conf", 0.0) or 0.0)
    if confidence < 0.25 and str(prediction.get("error", "-")) not in {"정상", "-", "Rule only", "Model not loaded"}:
        messages.append("모델 확신도 낮음. 자세를 천천히 반복하며 재확인")

    for message in model_feedback(prediction) + rule_feedback(measurements, exercise, phase):
        if message not in messages:
            messages.append(message)

    if not messages:
        messages.append("좋은 자세임. 현재 속도와 정렬 유지")
    return messages[:max_messages]


def short_feedback_line(messages: list[str]) -> str:
    return " / ".join(messages[:2]) if messages else "좋은 자세임"
