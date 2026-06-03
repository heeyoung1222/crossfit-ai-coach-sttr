from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.request import urlretrieve

import cv2


POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSE_MODEL_PATH = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "codex_pose_runtime" / "pose_landmarker_lite.task"


@dataclass
class PoseRuntime:
    kind: str
    detector: Any
    drawing_utils: Any | None = None
    pose_connections: Any | None = None
    image_module: Any | None = None
    image_format: Any | None = None

    def process(self, rgb_frame):
        if self.kind == "solutions":
            return self.detector.process(rgb_frame)

        mp_image = self.image_module(image_format=self.image_format, data=rgb_frame)
        result = self.detector.detect(mp_image)
        if not result.pose_landmarks:
            return SimpleNamespace(pose_landmarks=None, pose_world_landmarks=None)

        pose_landmarks = [_to_landmark_list(result.pose_landmarks[0])]
        pose_world_landmarks = None
        if getattr(result, "pose_world_landmarks", None):
            pose_world_landmarks = [_to_landmark_list(result.pose_world_landmarks[0])]
        return SimpleNamespace(
            pose_landmarks=pose_landmarks[0],
            pose_world_landmarks=pose_world_landmarks[0] if pose_world_landmarks else None,
        )

    def draw_landmarks(self, frame, result) -> None:
        if not result.pose_landmarks:
            return
        if self.kind == "solutions" and self.drawing_utils is not None and self.pose_connections is not None:
            self.drawing_utils.draw_landmarks(frame, result.pose_landmarks, self.pose_connections)
            return

        points = result.pose_landmarks.landmark
        edges = self.pose_connections or []
        h, w = frame.shape[:2]
        for edge in edges:
            if isinstance(edge, tuple) or isinstance(edge, list):
                start, end = edge
            else:
                start = int(getattr(edge, "start", getattr(edge, "begin", 0)))
                end = int(getattr(edge, "end", getattr(edge, "finish", 0)))
            a = points[start]
            b = points[end]
            ax, ay = int(a.x * w), int(a.y * h)
            bx, by = int(b.x * w), int(b.y * h)
            cv2.line(frame, (ax, ay), (bx, by), (47, 111, 189), 2, cv2.LINE_AA)
        for lm in points:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 5, (15, 159, 143), 1, cv2.LINE_AA)

    def close(self) -> None:
        close = getattr(self.detector, "close", None)
        if callable(close):
            close()


def _to_landmark_list(items):
    return SimpleNamespace(
        landmark=[
            SimpleNamespace(
                x=float(item.x),
                y=float(item.y),
                z=float(item.z),
                visibility=float(getattr(item, "visibility", 1.0)),
            )
            for item in items
        ]
    )


def ensure_pose_task_model(model_path: Path = POSE_MODEL_PATH) -> Path:
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(POSE_MODEL_URL, model_path)
    return model_path


def create_pose_runtime(min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5) -> PoseRuntime:
    import mediapipe as mp

    if hasattr(mp, "solutions"):
        pose_module = mp.solutions.pose
        drawing_utils = mp.solutions.drawing_utils
        detector = pose_module.Pose(
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        return PoseRuntime(
            kind="solutions",
            detector=detector,
            drawing_utils=drawing_utils,
            pose_connections=pose_module.POSE_CONNECTIONS,
        )

    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    model_path = ensure_pose_task_model()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_presence_confidence=min_tracking_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    return PoseRuntime(
        kind="tasks",
        detector=detector,
        pose_connections=list(vision.PoseLandmarksConnections.POSE_LANDMARKS),
        image_module=mp.Image,
        image_format=mp.ImageFormat.SRGB,
    )
