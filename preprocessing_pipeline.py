from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PHASE_CLASS_TO_IDX = {
    "준비": 0,
    "수행": 1,
    "복귀": 2,
}

EXERCISE_ORDER = [
    "에어스쿼트",
    "프런트스쿼트",
    "오버헤드스쿼트",
    "숄더프레스",
    "푸쉬프레스",
    "저크프레스",
    "데드리프트",
    "스모데드리프트하이풀",
    "메디신볼클린",
]

ANGLE_TRIPLETS = [
    ("L_Knee", "LHip", "LKnee", "LAnkle"),
    ("R_Knee", "RHip", "RKnee", "RAnkle"),
    ("L_Elbow", "LShoulder", "LElbow", "LWrist"),
    ("R_Elbow", "RShoulder", "RElbow", "RWrist"),
    ("L_Hip", "LShoulder", "LHip", "LKnee"),
    ("R_Hip", "RShoulder", "RHip", "RKnee"),
    ("L_Shoulder", "LElbow", "LShoulder", "LHip"),
    ("R_Shoulder", "RElbow", "RShoulder", "RHip"),
    ("L_Ankle", "LKnee", "LAnkle", "LBigToe"),
    ("R_Ankle", "RKnee", "RAnkle", "RBigToe"),
]

DISTANCE_FEATURE_SPECS = [
    ("Shoulder_Width", "LShoulder", "RShoulder"),
    ("Hip_Width", "LHip", "RHip"),
    ("Knee_Width", "LKnee", "RKnee"),
    ("Ankle_Width", "LAnkle", "RAnkle"),
    ("Wrist_Width", "LWrist", "RWrist"),
    ("Left_Wrist_Shoulder", "LWrist", "LShoulder"),
    ("Right_Wrist_Shoulder", "RWrist", "RShoulder"),
    ("Left_Hip_Knee", "LHip", "LKnee"),
    ("Right_Hip_Knee", "RHip", "RKnee"),
]


@dataclass(frozen=True)
class PreprocessConfig:
    window_size: int = 64
    stride: int = 16
    phase_strategy: str = "majority"
    normalize_center_joint: str = "Hip"
    scale_reference: str = "median_neck_hip_distance"
    include_last_window: bool = True
    angle_unit: str = "radian_div_pi"


def read_annotation(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_joint_names(columns: list[str]) -> list[str]:
    joints: list[str] = []
    column_set = set(columns)
    for col in columns:
        if not col.endswith("_x"):
            continue
        joint = col[:-2]
        if f"{joint}_y" not in column_set or f"{joint}_z" not in column_set:
            raise ValueError(f"Missing y/z column for joint: {joint}")
        joints.append(joint)
    if not joints:
        raise ValueError("No coordinate joint columns found.")
    return joints


def parse_frame_id(value: str) -> int:
    text = str(value).strip()
    stem = Path(text.replace("\\", "/")).stem
    for candidate in (stem, text):
        match = re.search(r"\d+", candidate)
        if match:
            return int(match.group(0))
    raise ValueError(f"Could not parse frame id from {value!r}")


def load_skeleton_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    joint_names = infer_joint_names(list(df.columns))

    filename_col = "image_filename" if "image_filename" in df.columns else df.columns[0]
    frame_ids = df[filename_col].astype(str).map(parse_frame_id).to_numpy(np.int64)
    coord_cols: list[str] = []
    for joint in joint_names:
        coord_cols.extend([f"{joint}_x", f"{joint}_y", f"{joint}_z"])

    coords_df = df[coord_cols].apply(pd.to_numeric, errors="coerce")
    coords_df = coords_df.ffill().bfill().fillna(0.0)
    coords = coords_df.to_numpy(np.float32).reshape(len(df), len(joint_names), 3)
    return frame_ids, coords, joint_names


def normalize_coordinates(
    coords: np.ndarray,
    joint_names: list[str],
    config: PreprocessConfig = PreprocessConfig(),
) -> tuple[np.ndarray, float]:
    if config.normalize_center_joint in joint_names:
        center = coords[:, joint_names.index(config.normalize_center_joint) : joint_names.index(config.normalize_center_joint) + 1, :]
    elif "LHip" in joint_names and "RHip" in joint_names:
        center = (
            coords[:, joint_names.index("LHip") : joint_names.index("LHip") + 1, :]
            + coords[:, joint_names.index("RHip") : joint_names.index("RHip") + 1, :]
        ) / 2.0
    else:
        center = coords.mean(axis=1, keepdims=True)

    normalized = coords - center
    scale = estimate_body_scale(coords, joint_names)
    normalized = normalized / scale
    return normalized.astype(np.float32), float(scale)


def estimate_body_scale(coords: np.ndarray, joint_names: list[str]) -> float:
    candidates: list[np.ndarray] = []
    if "Neck" in joint_names and "Hip" in joint_names:
        candidates.append(np.linalg.norm(coords[:, joint_names.index("Neck")] - coords[:, joint_names.index("Hip")], axis=1))
    if "LShoulder" in joint_names and "RShoulder" in joint_names:
        candidates.append(np.linalg.norm(coords[:, joint_names.index("LShoulder")] - coords[:, joint_names.index("RShoulder")], axis=1))
    if "LHip" in joint_names and "RHip" in joint_names:
        candidates.append(np.linalg.norm(coords[:, joint_names.index("LHip")] - coords[:, joint_names.index("RHip")], axis=1))

    valid_arrays = [c[np.isfinite(c) & (c > 1e-6)] for c in candidates if c.size > 0]
    valid_arrays = [c for c in valid_arrays if c.size > 0]
    if not valid_arrays:
        return 1.0
    values = np.concatenate(valid_arrays)
    scale = float(np.median(values))
    return max(scale, 1e-6)


def compute_angle_features(coords: np.ndarray, joint_names: list[str]) -> tuple[np.ndarray, list[str]]:
    joint_to_idx = {name: i for i, name in enumerate(joint_names)}
    angle_values: list[np.ndarray] = []
    angle_names: list[str] = []

    for angle_name, a, b, c in ANGLE_TRIPLETS:
        if a not in joint_to_idx or b not in joint_to_idx or c not in joint_to_idx:
            continue
        p1 = coords[:, joint_to_idx[a], :]
        p2 = coords[:, joint_to_idx[b], :]
        p3 = coords[:, joint_to_idx[c], :]
        angle = angle_between(p1 - p2, p3 - p2)
        angle_values.append((angle / np.pi).astype(np.float32))
        angle_names.append(angle_name)

    if not angle_values:
        return np.zeros((coords.shape[0], 0), dtype=np.float32), []
    return np.stack(angle_values, axis=1).astype(np.float32), angle_names


def compute_distance_ratio_features(coords: np.ndarray, joint_names: list[str]) -> tuple[np.ndarray, list[str]]:
    joint_to_idx = {name: i for i, name in enumerate(joint_names)}
    torso_ref = None
    if "Neck" in joint_to_idx and "Hip" in joint_to_idx:
        torso_ref = np.linalg.norm(coords[:, joint_to_idx["Neck"], :] - coords[:, joint_to_idx["Hip"], :], axis=1)
    elif "LShoulder" in joint_to_idx and "RShoulder" in joint_to_idx:
        torso_ref = np.linalg.norm(
            coords[:, joint_to_idx["LShoulder"], :] - coords[:, joint_to_idx["RShoulder"], :],
            axis=1,
        )
    else:
        torso_ref = np.ones((coords.shape[0],), dtype=np.float32)
    torso_ref = np.maximum(torso_ref.astype(np.float32), 1e-6)

    features: list[np.ndarray] = []
    names: list[str] = []
    for feature_name, a, b in DISTANCE_FEATURE_SPECS:
        if a not in joint_to_idx or b not in joint_to_idx:
            continue
        distance = np.linalg.norm(coords[:, joint_to_idx[a], :] - coords[:, joint_to_idx[b], :], axis=1)
        features.append((distance / torso_ref).astype(np.float32))
        names.append(feature_name)

    if "LHip" in joint_to_idx and "RHip" in joint_to_idx and "LAnkle" in joint_to_idx and "RAnkle" in joint_to_idx:
        hip_center = (coords[:, joint_to_idx["LHip"], :] + coords[:, joint_to_idx["RHip"], :]) / 2.0
        ankle_center = (coords[:, joint_to_idx["LAnkle"], :] + coords[:, joint_to_idx["RAnkle"], :]) / 2.0
        hip_center_offset = np.abs(hip_center[:, 0] - ankle_center[:, 0]) / torso_ref
        features.append(hip_center_offset.astype(np.float32))
        names.append("Hip_Center_Offset")

    if not features:
        return np.zeros((coords.shape[0], 0), dtype=np.float32), []
    return np.stack(features, axis=1).astype(np.float32), names


def angle_between(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    denom = np.maximum(denom, 1e-8)
    cos = np.sum(v1 * v2, axis=1) / denom
    cos = np.clip(cos, -1.0, 1.0)
    return np.arccos(cos)


def make_phase_labels(frame_ids: np.ndarray, start_frame: int, end_frame: int) -> np.ndarray:
    labels = np.full(frame_ids.shape, PHASE_CLASS_TO_IDX["준비"], dtype=np.int64)
    labels[(frame_ids >= start_frame) & (frame_ids <= end_frame)] = PHASE_CLASS_TO_IDX["수행"]
    labels[frame_ids > end_frame] = PHASE_CLASS_TO_IDX["복귀"]
    return labels


def make_window_starts(num_frames: int, window_size: int, stride: int, include_last: bool = True) -> list[int]:
    if num_frames < window_size:
        return [0]
    starts = list(range(0, num_frames - window_size + 1, stride))
    last_start = num_frames - window_size
    if include_last and starts[-1] != last_start:
        starts.append(last_start)
    return starts


def window_phase_label(phase_window: np.ndarray, strategy: str = "majority") -> int:
    if strategy == "center":
        return int(phase_window[len(phase_window) // 2])
    if strategy != "majority":
        raise ValueError(f"Unknown phase strategy: {strategy}")
    counts = np.bincount(phase_window.astype(np.int64), minlength=len(PHASE_CLASS_TO_IDX))
    return int(np.argmax(counts))


def preprocess_sample(
    csv_path: Path,
    annotation_json_path: Path,
    exercise_idx: int,
    error_idx: int,
    config: PreprocessConfig = PreprocessConfig(),
) -> dict[str, Any]:
    frame_ids, coords, joint_names = load_skeleton_csv(csv_path)
    norm_coords, body_scale = normalize_coordinates(coords, joint_names, config)
    angle_features, angle_names = compute_angle_features(norm_coords, joint_names)
    distance_features, distance_feature_names = compute_distance_ratio_features(norm_coords, joint_names)

    data = read_annotation(annotation_json_path)
    ann = data["annotations"][0]
    phase_per_frame = make_phase_labels(frame_ids, int(ann["start_frame"]), int(ann["end_frame"]))

    starts = make_window_starts(len(frame_ids), config.window_size, config.stride, config.include_last_window)
    x_windows: list[np.ndarray] = []
    angle_windows: list[np.ndarray] = []
    phase_windows: list[np.ndarray] = []
    phase_labels: list[int] = []

    for start in starts:
        end = start + config.window_size
        if end <= len(frame_ids):
            x_win = norm_coords[start:end]
            angle_win = angle_features[start:end]
            phase_win = phase_per_frame[start:end]
        else:
            pad = end - len(frame_ids)
            x_win = np.concatenate([norm_coords[start:], np.repeat(norm_coords[-1:], pad, axis=0)], axis=0)
            angle_win = np.concatenate([angle_features[start:], np.repeat(angle_features[-1:], pad, axis=0)], axis=0)
            phase_win = np.concatenate([phase_per_frame[start:], np.repeat(phase_per_frame[-1:], pad, axis=0)], axis=0)

        x_windows.append(x_win.astype(np.float32))
        angle_windows.append(angle_win.astype(np.float32))
        phase_windows.append(phase_win.astype(np.int64))
        phase_labels.append(window_phase_label(phase_win, config.phase_strategy))

    n = len(x_windows)
    return {
        "x": np.stack(x_windows, axis=0).astype(np.float32),
        "angles": np.stack(angle_windows, axis=0).astype(np.float32),
        "distance_features": np.stack(
            [
                distance_features[start : start + config.window_size]
                if start + config.window_size <= len(frame_ids)
                else np.concatenate(
                    [
                        distance_features[start:],
                        np.repeat(distance_features[-1:], start + config.window_size - len(frame_ids), axis=0),
                    ],
                    axis=0,
                )
                for start in starts
            ],
            axis=0,
        ).astype(np.float32),
        "exercise_label": np.full((n,), exercise_idx, dtype=np.int64),
        "phase_label": np.asarray(phase_labels, dtype=np.int64),
        "phase_sequence": np.stack(phase_windows, axis=0).astype(np.int64),
        "error_label": np.full((n,), error_idx, dtype=np.int64),
        "window_starts": np.asarray(starts, dtype=np.int64),
        "joint_names": np.asarray(joint_names),
        "angle_names": np.asarray(angle_names),
        "distance_feature_names": np.asarray(distance_feature_names),
        "body_scale": np.asarray(body_scale, dtype=np.float32),
    }
