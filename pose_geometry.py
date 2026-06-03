from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np


VIEW_FRONT = "front"
VIEW_SIDE = "side"
VIEW_REAR = "rear"
VIEW_UNKNOWN = "unknown"

VIEW_LABELS = {
    VIEW_FRONT: "정면",
    VIEW_SIDE: "측면",
    VIEW_REAR: "후면",
    VIEW_UNKNOWN: "미확인",
}

FACE_JOINTS = ("Nose", "LEye", "REye", "LEar", "REar")


@dataclass(frozen=True)
class PoseGeometry:
    camera_view: str
    camera_view_label: str
    shoulder_width_ratio: float
    hip_width_ratio: float
    stance_width_ratio: float
    knee_to_ankle_ratio: float
    torso_tilt_deg: float
    torso_height_ratio: float
    hip_center_offset: float
    shoulder_level_gap: float
    hip_level_gap: float
    symmetry_score: float
    frontal_openness: float
    left_wrist_height_ratio: float
    right_wrist_height_ratio: float

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _safe_norm(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector))


def _joint_frame(coords: np.ndarray, joint_names: list[str], name: str, frames: int = 8) -> np.ndarray:
    index = joint_names.index(name)
    recent = coords[-min(len(coords), frames) :, index, :]
    return np.nanmedian(recent, axis=0)


def _distance(coords: np.ndarray, joint_names: list[str], left: str, right: str, frames: int = 8) -> float:
    return _safe_norm(_joint_frame(coords, joint_names, left, frames) - _joint_frame(coords, joint_names, right, frames))


def _mean_face_visibility(visibility_map: Mapping[str, float] | None) -> float | None:
    if not visibility_map:
        return None
    values = [float(visibility_map[name]) for name in FACE_JOINTS if name in visibility_map]
    if not values:
        return None
    return float(sum(values) / len(values))


def _estimate_camera_view(
    frontal_openness: float,
    face_visibility: float | None,
) -> str:
    if frontal_openness < 0.72:
        return VIEW_SIDE
    if face_visibility is None:
        return VIEW_FRONT
    if face_visibility <= 0.18:
        return VIEW_REAR
    if face_visibility >= 0.42:
        return VIEW_FRONT
    return VIEW_UNKNOWN


def summarize_pose_geometry(
    norm_coords: np.ndarray,
    joint_names: list[str],
    visibility_map: Mapping[str, float] | None = None,
) -> PoseGeometry:
    if norm_coords.ndim != 3 or norm_coords.shape[1] != len(joint_names):
        raise ValueError("norm_coords must have shape [frames, joints, dims].")

    neck = _joint_frame(norm_coords, joint_names, "Neck")
    hip = _joint_frame(norm_coords, joint_names, "Hip")
    l_shoulder = _joint_frame(norm_coords, joint_names, "LShoulder")
    r_shoulder = _joint_frame(norm_coords, joint_names, "RShoulder")
    l_hip = _joint_frame(norm_coords, joint_names, "LHip")
    r_hip = _joint_frame(norm_coords, joint_names, "RHip")
    l_knee = _joint_frame(norm_coords, joint_names, "LKnee")
    r_knee = _joint_frame(norm_coords, joint_names, "RKnee")
    l_ankle = _joint_frame(norm_coords, joint_names, "LAnkle")
    r_ankle = _joint_frame(norm_coords, joint_names, "RAnkle")
    l_wrist = _joint_frame(norm_coords, joint_names, "LWrist")
    r_wrist = _joint_frame(norm_coords, joint_names, "RWrist")

    torso_height = max(_safe_norm(neck - hip), 1e-6)
    shoulder_width = _safe_norm(l_shoulder - r_shoulder)
    hip_width = _safe_norm(l_hip - r_hip)
    ankle_width = max(_safe_norm(l_ankle - r_ankle), 1e-6)
    knee_width = _safe_norm(l_knee - r_knee)

    torso_vec = neck[:2] - hip[:2]
    vertical = np.asarray([0.0, -1.0], dtype=np.float32)
    denom = max(_safe_norm(torso_vec) * _safe_norm(vertical), 1e-6)
    cos = float(np.clip(np.dot(torso_vec, vertical) / denom, -1.0, 1.0))
    torso_tilt_deg = float(np.degrees(np.arccos(cos)))

    shoulder_center_y = float((l_shoulder[1] + r_shoulder[1]) / 2.0)
    hip_center_y = float((l_hip[1] + r_hip[1]) / 2.0)
    ankle_center_x = float((l_ankle[0] + r_ankle[0]) / 2.0)
    hip_center_x = float((l_hip[0] + r_hip[0]) / 2.0)

    frontal_openness = float(((shoulder_width / torso_height) + (hip_width / torso_height)) / 2.0)
    face_visibility = _mean_face_visibility(visibility_map)
    camera_view = _estimate_camera_view(frontal_openness, face_visibility)

    symmetry_components = np.asarray(
        [
            abs(float(l_shoulder[1] - r_shoulder[1])),
            abs(float(l_hip[1] - r_hip[1])),
            abs(float(l_knee[1] - r_knee[1])),
        ],
        dtype=np.float32,
    )
    symmetry_score = float(np.clip(1.0 - np.mean(symmetry_components) / 0.18, 0.0, 1.0))

    return PoseGeometry(
        camera_view=camera_view,
        camera_view_label=VIEW_LABELS[camera_view],
        shoulder_width_ratio=float(shoulder_width / torso_height),
        hip_width_ratio=float(hip_width / torso_height),
        stance_width_ratio=float(ankle_width / max(hip_width, 1e-6)),
        knee_to_ankle_ratio=float(knee_width / ankle_width),
        torso_tilt_deg=torso_tilt_deg,
        torso_height_ratio=float(abs(shoulder_center_y - hip_center_y) / torso_height),
        hip_center_offset=abs(hip_center_x - ankle_center_x),
        shoulder_level_gap=abs(float(l_shoulder[1] - r_shoulder[1])),
        hip_level_gap=abs(float(l_hip[1] - r_hip[1])),
        symmetry_score=symmetry_score,
        frontal_openness=frontal_openness,
        left_wrist_height_ratio=float((hip[1] - l_wrist[1]) / torso_height),
        right_wrist_height_ratio=float((hip[1] - r_wrist[1]) / torso_height),
    )
