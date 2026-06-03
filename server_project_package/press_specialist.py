from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn


PRESS_CLASSES = ("숄더프레스", "푸쉬프레스", "저크프레스")
PRESS_FEATURE_VERSION = "press_specialist_v1"
PUSH_JERK_CLASSES = ("푸쉬프레스", "저크프레스")
PUSH_JERK_FEATURE_VERSION = "push_jerk_specialist_v1"
AIHUB_JOINT_NAMES = (
    "Nose",
    "LEye",
    "REye",
    "LEar",
    "REar",
    "LShoulder",
    "RShoulder",
    "LElbow",
    "RElbow",
    "LWrist",
    "RWrist",
    "LHip",
    "RHip",
    "LKnee",
    "RKnee",
    "LAnkle",
    "RAnkle",
    "Head",
    "Neck",
    "Hip",
    "LBigToe",
    "RBigToe",
    "LSmallToe",
    "RSmallToe",
    "LHeel",
    "RHeel",
)


class PressSpecialistHead(nn.Module):
    """Lightweight press-only classifier for shoulder/push/jerk press."""

    def __init__(self, input_dim: int, hidden_dim: int = 96, num_classes: int = 3, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _idx(joint_names: Sequence[str], name: str) -> int:
    return list(joint_names).index(name)


def _safe(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.zeros((1,), dtype=np.float32)
    return arr


def _stats(values: np.ndarray) -> np.ndarray:
    arr = _safe(values)
    return np.asarray(
        [
            float(arr.mean()),
            float(arr.std()),
            float(arr.min()),
            float(arr.max()),
            float(np.percentile(arr, 10)),
            float(np.percentile(arr, 25)),
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 75)),
            float(np.percentile(arr, 90)),
            float(arr.max() - arr.min()),
            float(arr[0]),
            float(arr[-1]),
            float(arr[-1] - arr[0]),
        ],
        dtype=np.float32,
    )


def _split_stats(values: np.ndarray) -> np.ndarray:
    arr = _safe(values)
    chunks = np.array_split(arr, 3)
    parts: list[float] = []
    for chunk in chunks:
        chunk = _safe(chunk)
        parts.extend(
            [
                float(chunk.mean()),
                float(chunk.min()),
                float(chunk.max()),
                float(chunk.max() - chunk.min()),
            ]
        )
    return np.asarray(parts, dtype=np.float32)


def _split_stats_n(values: np.ndarray, n_splits: int) -> np.ndarray:
    arr = _safe(values)
    chunks = np.array_split(arr, n_splits)
    parts: list[float] = []
    for chunk in chunks:
        chunk = _safe(chunk)
        parts.extend(
            [
                float(chunk.mean()),
                float(chunk.std()),
                float(chunk.min()),
                float(chunk.max()),
                float(chunk.max() - chunk.min()),
            ]
        )
    return np.asarray(parts, dtype=np.float32)


def _joint(coords: np.ndarray, joint_names: Sequence[str], name: str) -> np.ndarray:
    return coords[:, _idx(joint_names, name), :]


def _center(coords: np.ndarray, joint_names: Sequence[str], left: str, right: str) -> np.ndarray:
    return (_joint(coords, joint_names, left) + _joint(coords, joint_names, right)) / 2.0


def _angle_series(angles: np.ndarray, index: int) -> np.ndarray:
    if angles.shape[1] <= index:
        return np.zeros((angles.shape[0],), dtype=np.float32)
    return angles[:, index].astype(np.float32)


def _arg_ratio(values: np.ndarray, mode: str) -> float:
    arr = _safe(values)
    if arr.size <= 1:
        return 0.0
    pos = int(np.argmin(arr) if mode == "min" else np.argmax(arr))
    return float(pos / max(arr.size - 1, 1))


def extract_press_features(
    coords: np.ndarray,
    angles: np.ndarray,
    joint_names: Sequence[str],
) -> np.ndarray:
    """Extract press-specific motion features from one normalized window.

    The features focus on the subtle difference between push press and jerk:
    lower-body dip depth, re-bend after the press, wrist rise timing, elbow
    extension, and upper/lower body motion coupling.
    """

    coords = np.asarray(coords, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32)
    if coords.ndim != 3:
        raise ValueError(f"coords must be [T, J, 3], got {coords.shape}")
    if angles.ndim != 2:
        raise ValueError(f"angles must be [T, A], got {angles.shape}")

    left_wrist = _joint(coords, joint_names, "LWrist")
    right_wrist = _joint(coords, joint_names, "RWrist")
    wrist = (left_wrist + right_wrist) / 2.0
    elbow = _center(coords, joint_names, "LElbow", "RElbow")
    shoulder = _center(coords, joint_names, "LShoulder", "RShoulder")
    hip = _center(coords, joint_names, "LHip", "RHip")
    knee = _center(coords, joint_names, "LKnee", "RKnee")
    ankle = _center(coords, joint_names, "LAnkle", "RAnkle")

    knee_angle = (_angle_series(angles, 0) + _angle_series(angles, 1)) / 2.0
    elbow_angle = (_angle_series(angles, 2) + _angle_series(angles, 3)) / 2.0
    hip_angle = (_angle_series(angles, 4) + _angle_series(angles, 5)) / 2.0
    shoulder_angle = (_angle_series(angles, 6) + _angle_series(angles, 7)) / 2.0

    wrist_shoulder = wrist - shoulder
    hip_knee = hip - knee
    knee_ankle = knee - ankle
    hip_ankle = hip - ankle

    wrist_speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
    hip_speed = np.linalg.norm(np.diff(hip, axis=0), axis=1)
    knee_speed = np.linalg.norm(np.diff(knee, axis=0), axis=1)
    elbow_speed = np.linalg.norm(np.diff(elbow, axis=0), axis=1)
    lower_speed = np.linalg.norm(np.diff(np.stack([hip, knee, ankle], axis=1), axis=0), axis=2).mean(axis=1)
    upper_speed = np.linalg.norm(np.diff(np.stack([wrist, elbow, shoulder], axis=1), axis=0), axis=2).mean(axis=1)

    wrist_y = wrist[:, 1]
    shoulder_y = shoulder[:, 1]
    hip_y = hip[:, 1]
    knee_y = knee[:, 1]
    wrist_rel_y = wrist_y - shoulder_y
    hip_rel_y = hip_y - shoulder_y
    knee_rel_y = knee_y - hip_y

    wrist_high_min_pos = _arg_ratio(wrist_rel_y, "min")
    wrist_high_max_pos = _arg_ratio(wrist_rel_y, "max")
    knee_flex_pos = _arg_ratio(knee_angle, "min")
    hip_flex_pos = _arg_ratio(hip_angle, "min")
    elbow_extension_pos = _arg_ratio(elbow_angle, "max")

    high_frame = int(np.argmin(_safe(wrist_rel_y)))
    high_frame = min(max(high_frame, 0), len(knee_angle) - 1)
    pre_slice = slice(0, max(high_frame + 1, 1))
    post_slice = slice(high_frame, None)
    pre_knee = _safe(knee_angle[pre_slice])
    post_knee = _safe(knee_angle[post_slice])
    pre_hip = _safe(hip_angle[pre_slice])
    post_hip = _safe(hip_angle[post_slice])

    temporal_features = np.asarray(
        [
            wrist_high_min_pos,
            wrist_high_max_pos,
            knee_flex_pos,
            hip_flex_pos,
            elbow_extension_pos,
            wrist_high_min_pos - knee_flex_pos,
            elbow_extension_pos - knee_flex_pos,
            float(pre_knee.min()),
            float(pre_knee.max()),
            float(post_knee.min()),
            float(post_knee.max()),
            float(post_knee.max() - post_knee.min()),
            float(pre_hip.min()),
            float(post_hip.min()),
            float(post_hip.max() - post_hip.min()),
            float(np.percentile(_safe(lower_speed), 90) / max(np.percentile(_safe(upper_speed), 90), 1e-6)),
            float(np.percentile(_safe(hip_speed), 90) / max(np.percentile(_safe(wrist_speed), 90), 1e-6)),
        ],
        dtype=np.float32,
    )

    feature_blocks = [
        _stats(knee_angle),
        _stats(elbow_angle),
        _stats(hip_angle),
        _stats(shoulder_angle),
        _stats(wrist_rel_y),
        _stats(hip_rel_y),
        _stats(knee_rel_y),
        _stats(wrist_speed),
        _stats(hip_speed),
        _stats(knee_speed),
        _stats(elbow_speed),
        _stats(lower_speed),
        _stats(upper_speed),
        _stats(np.linalg.norm(wrist_shoulder, axis=1)),
        _stats(np.linalg.norm(hip_knee, axis=1)),
        _stats(np.linalg.norm(knee_ankle, axis=1)),
        _stats(np.linalg.norm(hip_ankle, axis=1)),
        _split_stats(knee_angle),
        _split_stats(elbow_angle),
        _split_stats(hip_angle),
        _split_stats(wrist_rel_y),
        _split_stats(hip_rel_y),
        temporal_features,
    ]
    feature = np.concatenate(feature_blocks).astype(np.float32)
    feature[~np.isfinite(feature)] = 0.0
    return feature


def extract_push_jerk_features(
    coords: np.ndarray,
    angles: np.ndarray,
    joint_names: Sequence[str],
) -> np.ndarray:
    """Extract extra timing features for push press vs jerk press.

    Push press and jerk press both use a dip-drive and overhead arm extension.
    The extra signal for jerk press is the receiving/re-dip pattern around the
    moment the wrists rise overhead, so this feature vector adds before/after
    wrist-peak lower-body statistics to the base press representation.
    """

    base = extract_press_features(coords, angles, joint_names)
    coords = np.asarray(coords, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32)

    left_wrist = _joint(coords, joint_names, "LWrist")
    right_wrist = _joint(coords, joint_names, "RWrist")
    left_knee = _joint(coords, joint_names, "LKnee")
    right_knee = _joint(coords, joint_names, "RKnee")
    left_ankle = _joint(coords, joint_names, "LAnkle")
    right_ankle = _joint(coords, joint_names, "RAnkle")
    wrist = (left_wrist + right_wrist) / 2.0
    shoulder = _center(coords, joint_names, "LShoulder", "RShoulder")
    hip = _center(coords, joint_names, "LHip", "RHip")
    knee = (left_knee + right_knee) / 2.0
    ankle = (left_ankle + right_ankle) / 2.0

    knee_angle = (_angle_series(angles, 0) + _angle_series(angles, 1)) / 2.0
    elbow_angle = (_angle_series(angles, 2) + _angle_series(angles, 3)) / 2.0
    hip_angle = (_angle_series(angles, 4) + _angle_series(angles, 5)) / 2.0
    wrist_rel_y = wrist[:, 1] - shoulder[:, 1]
    hip_rel_y = hip[:, 1] - shoulder[:, 1]
    knee_rel_y = knee[:, 1] - hip[:, 1]

    lower_center = np.stack([hip, knee, ankle], axis=1)
    lower_speed = np.linalg.norm(np.diff(lower_center, axis=0), axis=2).mean(axis=1)
    wrist_speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
    knee_speed = np.linalg.norm(np.diff(knee, axis=0), axis=1)
    ankle_distance = np.linalg.norm(left_ankle[:, :2] - right_ankle[:, :2], axis=1)
    knee_asym_y = left_knee[:, 1] - right_knee[:, 1]
    wrist_asym_y = left_wrist[:, 1] - right_wrist[:, 1]

    t = len(knee_angle)
    wrist_peak = int(np.argmin(_safe(wrist_rel_y)))
    elbow_lock = int(np.argmax(_safe(elbow_angle)))
    wrist_peak = min(max(wrist_peak, 0), t - 1)
    elbow_lock = min(max(elbow_lock, 0), t - 1)
    mid = max(1, int(round(t * 0.50)))
    late = max(1, int(round(t * 0.65)))

    before_peak = slice(0, max(wrist_peak + 1, 1))
    after_peak = slice(wrist_peak, None)
    after_mid = slice(mid, None)
    after_late = slice(late, None)
    around_lock_start = max(0, elbow_lock - 6)
    around_lock_end = min(t, elbow_lock + 10)
    around_lock = slice(around_lock_start, around_lock_end)

    pre_knee = _safe(knee_angle[before_peak])
    post_knee = _safe(knee_angle[after_peak])
    late_knee = _safe(knee_angle[after_late])
    pre_hip = _safe(hip_angle[before_peak])
    post_hip = _safe(hip_angle[after_peak])
    late_hip = _safe(hip_angle[after_late])
    lock_knee = _safe(knee_angle[around_lock])
    lock_hip = _safe(hip_angle[around_lock])
    post_lower_speed = _safe(lower_speed[max(wrist_peak - 1, 0) :])
    late_lower_speed = _safe(lower_speed[max(late - 1, 0) :])
    post_wrist_speed = _safe(wrist_speed[max(wrist_peak - 1, 0) :])

    timing_features = np.asarray(
        [
            float(wrist_peak / max(t - 1, 1)),
            float(elbow_lock / max(t - 1, 1)),
            float((elbow_lock - wrist_peak) / max(t - 1, 1)),
            float(pre_knee.min()),
            float(post_knee.min()),
            float(late_knee.min()),
            float(lock_knee.min()),
            float(pre_knee.max() - pre_knee.min()),
            float(post_knee.max() - post_knee.min()),
            float(late_knee.max() - late_knee.min()),
            float(lock_knee.max() - lock_knee.min()),
            float(post_knee.min() - pre_knee.min()),
            float(late_knee.min() - pre_knee.min()),
            float(knee_angle[-1] - post_knee.min()),
            float(knee_angle[wrist_peak] - post_knee.min()),
            float(knee_angle[elbow_lock] - lock_knee.min()),
            float(pre_hip.min()),
            float(post_hip.min()),
            float(late_hip.min()),
            float(post_hip.min() - pre_hip.min()),
            float(hip_angle[-1] - post_hip.min()),
            float(np.percentile(post_lower_speed, 90)),
            float(np.percentile(late_lower_speed, 90)),
            float(np.percentile(post_wrist_speed, 90)),
            float(np.percentile(post_lower_speed, 90) / max(np.percentile(post_wrist_speed, 90), 1e-6)),
            float(np.percentile(_safe(knee_speed[max(wrist_peak - 1, 0) :]), 90)),
            float(wrist_rel_y[wrist_peak]),
            float(wrist_rel_y[-1] - wrist_rel_y[wrist_peak]),
            float(hip_rel_y[-1] - hip_rel_y[wrist_peak]),
            float(knee_rel_y[-1] - knee_rel_y[wrist_peak]),
        ],
        dtype=np.float32,
    )

    feature_blocks = [
        base,
        timing_features,
        _split_stats_n(knee_angle, 4),
        _split_stats_n(hip_angle, 4),
        _split_stats_n(elbow_angle, 4),
        _split_stats_n(wrist_rel_y, 4),
        _split_stats_n(hip_rel_y, 4),
        _split_stats_n(knee_rel_y, 4),
        _stats(ankle_distance),
        _stats(knee_asym_y),
        _stats(wrist_asym_y),
    ]
    feature = np.concatenate(feature_blocks).astype(np.float32)
    feature[~np.isfinite(feature)] = 0.0
    return feature
