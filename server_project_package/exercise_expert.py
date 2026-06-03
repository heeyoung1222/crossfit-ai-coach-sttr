from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import nn


TARGET_EXERCISE_CLASSES = (
    "프런트스쿼트",
    "오버헤드스쿼트",
    "숄더프레스",
    "푸쉬프레스",
    "저크프레스",
    "스모데드리프트하이풀",
)


class SampleExerciseHead(nn.Module):
    """Sample/history-level exercise classifier from ST-TR logits."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.35) -> None:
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


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def _stats(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(
        [
            arr.mean(axis=0),
            arr.std(axis=0),
            arr.max(axis=0),
            arr.min(axis=0),
        ]
    ).astype(np.float32)


def _safe_2d(values: np.ndarray, width: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.size == 0:
        return np.zeros((1, width), dtype=np.float32)
    return arr


def _margin_features(prob: np.ndarray) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float32)
    sorted_prob = np.sort(prob, axis=1)
    top1 = sorted_prob[:, -1]
    top2 = sorted_prob[:, -2] if sorted_prob.shape[1] > 1 else np.zeros_like(top1)
    margin = top1 - top2
    return np.asarray(
        [
            float(top1.mean()),
            float(top1.max()),
            float(top1.std()),
            float(margin.mean()),
            float(margin.max()),
            float(margin.std()),
        ],
        dtype=np.float32,
    )


def _feature_from_window_arrays(
    exercise_logits: np.ndarray,
    phase_logits: np.ndarray,
    error_logits: np.ndarray,
    exec_idx: int,
) -> np.ndarray:
    exercise_logits = _safe_2d(exercise_logits, 9)
    phase_logits = _safe_2d(phase_logits, 3)
    error_logits = _safe_2d(error_logits, 21)

    exercise_prob = softmax_np(exercise_logits)
    phase_prob = softmax_np(phase_logits)
    error_prob = softmax_np(error_logits)
    phase_pred = phase_logits.argmax(axis=1)
    exec_mask = phase_pred == exec_idx
    exec_exercise_logits = exercise_logits[exec_mask] if exec_mask.any() else exercise_logits
    exec_exercise_prob = exercise_prob[exec_mask] if exec_mask.any() else exercise_prob

    exec_prob = phase_prob[:, exec_idx]
    stats = np.asarray(
        [
            exercise_logits.shape[0] / 32.0,
            float(exec_mask.mean()),
            float(exec_prob.mean()),
            float(exec_prob.max()),
            float(exec_prob.std()),
            float(exercise_prob.argmax(axis=1).mean() / max(exercise_prob.shape[1] - 1, 1)),
        ],
        dtype=np.float32,
    )

    feature = np.concatenate(
        [
            _stats(exercise_logits),
            _stats(exercise_prob),
            _stats(exec_exercise_logits),
            _stats(exec_exercise_prob),
            _stats(phase_prob),
            _stats(error_prob),
            _margin_features(exercise_prob),
            _margin_features(exec_exercise_prob),
            stats,
        ]
    ).astype(np.float32)
    feature[~np.isfinite(feature)] = 0.0
    return feature


def build_sample_exercise_features(
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    sample_ids: np.ndarray,
    exec_idx: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, sample_id in enumerate(sample_ids):
        grouped[str(sample_id)].append(idx)

    features: list[np.ndarray] = []
    y_true: list[int] = []
    ordered_ids = sorted(grouped)
    for sample_id in ordered_ids:
        idx = np.asarray(grouped[sample_id], dtype=np.int64)
        features.append(
            _feature_from_window_arrays(
                logits["exercise"][idx],
                logits["phase"][idx],
                logits["error"][idx],
                exec_idx,
            )
        )
        y_true.append(int(targets["exercise"][idx[0]]))
    return np.vstack(features).astype(np.float32), np.asarray(y_true, dtype=np.int64), ordered_ids


def build_live_sample_exercise_feature(history: list[dict[str, Any]], exec_idx: int) -> np.ndarray | None:
    valid = [
        item
        for item in history
        if isinstance(item.get("exercise_logits"), list)
        and isinstance(item.get("phase_logits"), list)
        and isinstance(item.get("error_logits"), list)
    ]
    if len(valid) < 3:
        return None
    exercise_logits = np.asarray([item["exercise_logits"] for item in valid], dtype=np.float32)
    phase_logits = np.asarray([item["phase_logits"] for item in valid], dtype=np.float32)
    error_logits = np.asarray([item["error_logits"] for item in valid], dtype=np.float32)
    return _feature_from_window_arrays(exercise_logits, phase_logits, error_logits, exec_idx)


def per_class_counts(
    preds: np.ndarray,
    targets: np.ndarray,
    class_names: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(class_names):
        mask = targets == idx
        total = int(mask.sum())
        correct = int(((preds == idx) & mask).sum())
        rows.append(
            {
                "class_index": idx,
                "exercise": name,
                "correct": correct,
                "total": total,
                "accuracy": float(correct / total) if total else 0.0,
            }
        )
    return rows


def target_mean_accuracy(per_class: list[dict[str, Any]], target_names: tuple[str, ...] = TARGET_EXERCISE_CLASSES) -> float:
    values = [float(row["accuracy"]) for row in per_class if row["exercise"] in target_names and int(row["total"]) > 0]
    return float(np.mean(values)) if values else 0.0
