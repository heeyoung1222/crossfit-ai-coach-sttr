from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from coach_feedback import build_tts_message, detailed_coach_feedback, short_feedback_line
from models import (
    STTRExerciseConditionedMultiTaskModel,
    STTRGroupAuxMultiTaskModel,
    STTRHierarchicalMultiTaskModel,
    STTRMultiTaskModel,
    TemporalTransformerBaseline,
)
from pose_geometry import summarize_pose_geometry
from pose_runtime import create_pose_runtime
from preprocessing_pipeline import (
    PreprocessConfig,
    compute_angle_features,
    compute_distance_ratio_features,
    normalize_coordinates,
)


PROJECT_ROOT = Path(__file__).resolve().parent
LABEL_MAPS_PATH = PROJECT_ROOT / "preprocessing" / "label_maps.json"
DEFAULT_ENSEMBLE_REPORT_PATH = PROJECT_ROOT / "runs" / "ensemble_analysis" / "ensemble_report.json"
DEFAULT_CALIBRATED_ENSEMBLE_REPORT_PATH = (
    PROJECT_ROOT / "runs" / "calibrated_ensemble_analysis" / "calibrated_ensemble_report.json"
)
DEFAULT_TASK_HYBRID_REPORT_PATH = PROJECT_ROOT / "runs" / "task_hybrid_analysis" / "task_hybrid_report.json"
DEFAULT_SAMPLE_ERROR_HEAD_PATH = PROJECT_ROOT / "runs" / "sample_error_head" / "best_model.pt"


def load_torch_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load Linux-saved checkpoints on Windows without PosixPath unpickle errors."""
    if os.name != "nt":
        return torch.load(path, map_location=map_location, weights_only=False)

    original_posix_path = pathlib.PosixPath
    try:
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[assignment]
        return torch.load(path, map_location=map_location, weights_only=False)
    finally:
        pathlib.PosixPath = original_posix_path  # type: ignore[assignment]


AIHUB_JOINT_NAMES = [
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
]


class PredictionSmoother:
    def __init__(self, maxlen: int = 12) -> None:
        self.history: deque[dict[str, Any]] = deque(maxlen=maxlen)

    @staticmethod
    def is_execution_phase(prediction: dict[str, Any]) -> bool:
        phase = str(prediction.get("phase", ""))
        return "수행" in phase or "Execution" in phase

    @staticmethod
    def probability_error_vote(candidates: list[dict[str, Any]]) -> tuple[str, float] | None:
        valid = [
            item
            for item in candidates
            if isinstance(item.get("error_probs"), list) and isinstance(item.get("error_classes"), list)
        ]
        if not valid:
            return None
        probs = np.asarray([item["error_probs"] for item in valid], dtype=np.float64)
        weights = np.asarray(
            [
                max(float(item.get("phase_conf", 0.0)), 1e-3)
                * max(float(item.get("error_conf", 0.0)), 1e-3)
                for item in valid
            ],
            dtype=np.float64,
        )
        weights = weights / max(float(weights.sum()), 1e-12)
        mean_probs = (probs * weights[:, None]).sum(axis=0)
        error_idx = int(mean_probs.argmax())
        error_classes = valid[-1]["error_classes"]
        if error_idx >= len(error_classes):
            return None
        return str(error_classes[error_idx]), float(mean_probs[error_idx])

    def update(self, prediction: dict[str, Any]) -> dict[str, Any]:
        self.history.append(prediction)
        if len(self.history) < 3:
            return prediction

        smoothed = dict(prediction)
        for label_key, conf_key in [("exercise", "exercise_conf"), ("phase", "phase_conf")]:
            candidates = list(self.history)
            labels = [str(item[label_key]) for item in candidates]
            label = Counter(labels).most_common(1)[0][0]
            confs = [float(item[conf_key]) for item in candidates if str(item[label_key]) == label]
            smoothed[label_key] = label
            smoothed[conf_key] = float(sum(confs) / max(len(confs), 1))

        execution_candidates = [item for item in self.history if self.is_execution_phase(item)]
        error_candidates = execution_candidates if execution_candidates else list(self.history)
        probability_vote = self.probability_error_vote(error_candidates)
        if probability_vote is not None:
            smoothed["error"], smoothed["error_conf"] = probability_vote
        else:
            error_labels = [str(item["error"]) for item in error_candidates]
            error_label = Counter(error_labels).most_common(1)[0][0]
            error_confs = [float(item["error_conf"]) for item in error_candidates if str(item["error"]) == error_label]
            smoothed["error"] = error_label
            smoothed["error_conf"] = float(sum(error_confs) / max(len(error_confs), 1))
        return smoothed


class WindowsTTSSpeaker:
    def __init__(self, enabled: bool = False, cooldown_seconds: float = 3.0) -> None:
        self.enabled = enabled and os.name == "nt"
        self.cooldown_seconds = cooldown_seconds
        self.last_key = ""
        self.last_spoken_at = 0.0
        self.process: subprocess.Popen | None = None

    def speak(self, text: str, key: str | None = None) -> None:
        if not self.enabled:
            return
        text = text.strip()
        if not text:
            return
        if self.process is not None and self.process.poll() is None:
            return
        now = time.time()
        speak_key = key or text
        if speak_key == self.last_key and now - self.last_spoken_at < self.cooldown_seconds:
            return
        self.last_key = speak_key
        self.last_spoken_at = now
        escaped = text.replace("'", "''")
        command = (
            "Add-Type -AssemblyName System.Speech; "
            "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$speaker.Rate = 0; "
            f"$speaker.Speak('{escaped}')"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", command],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )


class SampleErrorHeadRuntime(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LiveSampleErrorHead:
    def __init__(self, checkpoint_path: Path, label_maps: dict[str, Any], device: torch.device) -> None:
        checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
        input_dim = int(checkpoint["input_dim"])
        hidden_dim = int(checkpoint.get("hidden_dim", 96))
        num_classes = int(checkpoint["num_error_classes"])
        self.model = SampleErrorHeadRuntime(input_dim, hidden_dim, num_classes, dropout=0.0).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.device = device
        self.label_maps = label_maps
        self.feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
        self.feature_std = np.maximum(self.feature_std, 1e-6)
        self.exec_idx = int(checkpoint.get("phase_execution_index", 1))
        self.min_history = 6
        self.checkpoint_path = checkpoint_path

    @staticmethod
    def softmax(values: np.ndarray) -> np.ndarray:
        shifted = values - values.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)

    @staticmethod
    def array_from_history(history: list[dict[str, Any]], key: str) -> np.ndarray:
        return np.asarray([item[key] for item in history if isinstance(item.get(key), list)], dtype=np.float32)

    def build_feature(self, history: list[dict[str, Any]]) -> np.ndarray | None:
        valid = [
            item
            for item in history
            if isinstance(item.get("error_logits"), list)
            and isinstance(item.get("phase_logits"), list)
            and isinstance(item.get("exercise_logits"), list)
        ]
        if len(valid) < self.min_history:
            return None

        error_logits = self.array_from_history(valid, "error_logits")
        phase_logits = self.array_from_history(valid, "phase_logits")
        exercise_logits = self.array_from_history(valid, "exercise_logits")
        if error_logits.size == 0 or phase_logits.size == 0 or exercise_logits.size == 0:
            return None

        error_prob = self.softmax(error_logits)
        phase_prob = self.softmax(phase_logits)
        exercise_prob = self.softmax(exercise_logits)
        phase_pred = phase_logits.argmax(axis=1)
        exec_mask = phase_pred == self.exec_idx
        local_exec = exec_mask if exec_mask.any() else np.ones_like(exec_mask, dtype=bool)
        exec_error_logits = error_logits[local_exec]
        exec_error_prob = error_prob[local_exec]
        exec_phase_prob = phase_prob[:, self.exec_idx]
        error_sorted = np.sort(error_prob, axis=1)
        error_margin = error_sorted[:, -1] - error_sorted[:, -2]
        stats = np.asarray(
            [
                len(valid) / 32.0,
                float(exec_mask.mean()),
                float(exec_phase_prob.mean()),
                float(exec_phase_prob.max()),
                float(exec_phase_prob.std()),
                float(error_prob.max(axis=1).mean()),
                float(error_margin.mean()),
                float(error_margin.max()),
            ],
            dtype=np.float32,
        )
        feature = np.concatenate(
            [
                error_logits.mean(axis=0),
                error_logits.std(axis=0),
                error_logits.max(axis=0),
                error_prob.mean(axis=0),
                exec_error_logits.mean(axis=0),
                exec_error_logits.std(axis=0),
                exec_error_logits.max(axis=0),
                exec_error_prob.mean(axis=0),
                phase_prob.mean(axis=0),
                phase_prob.max(axis=0),
                exercise_prob.mean(axis=0),
                exercise_prob.max(axis=0),
                stats,
            ]
        ).astype(np.float32)
        return feature

    def refine(self, prediction: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        feature = self.build_feature(history)
        if feature is None:
            return prediction
        feature = ((feature[None, :] - self.feature_mean) / self.feature_std).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(feature).to(self.device))
            probs = torch.softmax(logits, dim=1)[0]
        error_idx = int(probs.argmax().detach().cpu())
        refined = dict(prediction)
        refined["error"] = idx_to_label(self.label_maps, "idx_to_error_class", error_idx)
        refined["error_conf"] = float(probs[error_idx].detach().cpu())
        refined["error_source"] = "sample_error_head"
        return refined


def load_live_sample_error_head(
    checkpoint_path: Path | None,
    label_maps: dict[str, Any],
    device: torch.device,
    disabled: bool = False,
) -> LiveSampleErrorHead | None:
    if disabled or checkpoint_path is None or not checkpoint_path.exists():
        return None
    return LiveSampleErrorHead(checkpoint_path, label_maps, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time webcam AI coach for CrossFit pose.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--ensemble-report", type=Path, default=None)
    parser.add_argument("--task-hybrid-report", type=Path, default=None)
    parser.add_argument("--sample-error-head", type=Path, default=DEFAULT_SAMPLE_ERROR_HEAD_PATH)
    parser.add_argument("--no-sample-error-head", action="store_true")
    parser.add_argument(
        "--model-kind",
        choices=["auto", "sttr", "hierarchical", "exercise_conditioned", "group_aux", "baseline"],
        default="auto",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--angle-dim", type=int, default=10)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--no-flip", action="store_true")
    parser.add_argument("--use-world-landmarks", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="Run a no-camera pipeline smoke test.")
    parser.add_argument("--record-path", type=Path, default=None, help="Optional output video path.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional recording/runtime limit.")
    parser.add_argument("--tts", action="store_true", help="Speak coaching feedback with Windows TTS.")
    parser.add_argument("--tts-cooldown", type=float, default=3.0, help="Minimum seconds between repeated spoken feedback.")
    return parser.parse_args()


def load_label_maps(path: Path = LABEL_MAPS_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Label maps not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def idx_to_label(label_maps: dict[str, Any], key: str, idx: int) -> str:
    return str(label_maps[key].get(str(idx), f"class-{idx}"))


def select_checkpoint(checkpoint: Path | None) -> Path | None:
    if checkpoint is not None:
        return checkpoint
    candidates = [
        PROJECT_ROOT / "runs" / "selected" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_trainer_grade" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_group_aux" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_error_tuned_v2" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_error_improved" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_exercise_conditioned" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_smoke" / "best_model.pt",
        PROJECT_ROOT / "runs" / "baseline" / "best_model.pt",
        PROJECT_ROOT / "runs" / "baseline_smoke" / "best_model.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def infer_model_kind(checkpoint: dict[str, Any], requested: str) -> str:
    if requested != "auto":
        return requested
    if checkpoint.get("model_name") == "STTRExerciseConditionedMultiTaskModel":
        return "exercise_conditioned"
    if checkpoint.get("model_name") == "STTRGroupAuxMultiTaskModel":
        return "group_aux"
    if checkpoint.get("model_name") == "STTRHierarchicalMultiTaskModel":
        return "hierarchical"
    if checkpoint.get("model_name") == "STTRMultiTaskModel":
        return "sttr"
    state = checkpoint.get("model_state_dict", {})
    if any(key.startswith("error_by_exercise_heads.") for key in state):
        return "exercise_conditioned"
    if any(key.startswith("error_group_head.") for key in state):
        return "group_aux"
    if any(key.startswith("error_binary_head.") for key in state):
        return "hierarchical"
    if any(key.startswith("joint_projection.") for key in state):
        return "sttr"
    return "baseline"


class WeightedLogitEnsemble(torch.nn.Module):
    def __init__(
        self,
        models: list[torch.nn.Module],
        weights: list[float] | None = None,
        weights_by_key: dict[str, list[float]] | None = None,
        error_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        weights = weights or [1.0 / len(models)] * len(models)
        total = sum(weights)
        if total <= 0:
            raise ValueError("Ensemble weights must sum to a positive value.")
        self.weights = [float(weight) / total for weight in weights]
        self.weights_by_key = weights_by_key or {}
        if error_bias is None:
            self.register_buffer("error_bias", torch.zeros(0), persistent=False)
        else:
            self.register_buffer("error_bias", error_bias.float(), persistent=False)

    def forward(self, x: torch.Tensor, angles: torch.Tensor) -> dict[str, torch.Tensor]:
        combined: dict[str, torch.Tensor] = {}
        model_outputs = [model(x, angles) for model in self.models]
        for key in ["exercise", "phase", "error"]:
            weights = self.weights_by_key.get(key, self.weights)
            total = sum(weights)
            weights = [float(weight) / total for weight in weights]
            for outputs, weight in zip(model_outputs, weights):
                value = outputs[key] * weight
                combined[key] = value if key not in combined else combined[key] + value
            if key == "error" and self.error_bias.numel() > 0:
                combined[key] = combined[key] + self.error_bias.to(combined[key].device).unsqueeze(0)
        return combined


class TaskHybridModel(torch.nn.Module):
    def __init__(
        self,
        source_models: dict[str, torch.nn.Module],
        selected_tasks: dict[str, str],
    ) -> None:
        super().__init__()
        self.source_models = torch.nn.ModuleDict(source_models)
        self.selected_tasks = selected_tasks

    def forward(self, x: torch.Tensor, angles: torch.Tensor) -> dict[str, torch.Tensor]:
        cached: dict[str, dict[str, torch.Tensor]] = {}
        outputs: dict[str, torch.Tensor] = {}
        for task, source_name in self.selected_tasks.items():
            if source_name not in cached:
                cached[source_name] = self.source_models[source_name](x, angles)
            outputs[task] = cached[source_name][task]
        return outputs


def build_model_from_checkpoint(
    checkpoint: dict[str, Any],
    resolved_kind: str,
    label_maps: dict[str, Any],
) -> torch.nn.Module:
    num_exercise_classes = len(label_maps["exercise_class_to_idx"])
    num_phase_classes = len(label_maps["phase_class_to_idx"])
    num_error_classes = len(label_maps["error_class_to_idx"])

    if resolved_kind == "group_aux":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": 10,
            "hidden_dim": 160,
            "num_layers": 4,
            "num_heads": 4,
            "dropout": 0.3,
            "max_frames": 64,
            "num_exercise_classes": num_exercise_classes,
            "num_phase_classes": num_phase_classes,
            "num_error_classes": num_error_classes,
            "num_error_groups": 8,
        }
        model = STTRGroupAuxMultiTaskModel(**model_config)
    elif resolved_kind == "exercise_conditioned":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": 10,
            "hidden_dim": 160,
            "num_layers": 4,
            "num_heads": 4,
            "dropout": 0.33,
            "max_frames": 64,
            "num_exercise_classes": num_exercise_classes,
            "num_phase_classes": num_phase_classes,
            "num_error_classes": num_error_classes,
        }
        model = STTRExerciseConditionedMultiTaskModel(**model_config)
    elif resolved_kind == "hierarchical":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": 10,
            "hidden_dim": 160,
            "num_layers": 4,
            "num_heads": 4,
            "dropout": 0.3,
            "max_frames": 64,
            "num_exercise_classes": num_exercise_classes,
            "num_phase_classes": num_phase_classes,
            "num_error_classes": num_error_classes,
        }
        model = STTRHierarchicalMultiTaskModel(**model_config)
    elif resolved_kind == "sttr":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": 10,
            "hidden_dim": 128,
            "num_layers": 3,
            "num_heads": 4,
            "dropout": 0.1,
            "max_frames": 64,
            "num_exercise_classes": num_exercise_classes,
            "num_phase_classes": num_phase_classes,
            "num_error_classes": num_error_classes,
        }
        model = STTRMultiTaskModel(**model_config)
    else:
        config = checkpoint.get("config", {})
        model = TemporalTransformerBaseline(
            hidden_dim=int(config.get("hidden_dim", 128)),
            num_layers=int(config.get("layers", 2)),
            num_heads=int(config.get("heads", 4)),
            dropout=float(config.get("dropout", 0.1)),
            max_frames=int(config.get("window_size", 64)),
            num_exercise_classes=num_exercise_classes,
            num_phase_classes=num_phase_classes,
            num_error_classes=num_error_classes,
        )

    return model


def load_single_model(
    checkpoint_path: Path,
    model_kind: str,
    label_maps: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, Path, str]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = load_torch_checkpoint(checkpoint_path, map_location="cpu")
    resolved_kind = infer_model_kind(checkpoint, model_kind)
    model = build_model_from_checkpoint(checkpoint, resolved_kind, label_maps)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint_path, resolved_kind


def load_ensemble_model(
    ensemble_report_path: Path,
    label_maps: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, Path, str]:
    report = json.loads(ensemble_report_path.read_text(encoding="utf-8"))
    best = report["best"]
    checkpoint_paths = [Path(best["checkpoint_1"]), Path(best["checkpoint_2"])]
    if "task_weights" in best:
        weights_by_key = {
            key: [float(best["task_weights"][key]), float(best["complement_weights"][key])]
            for key in ["exercise", "phase", "error"]
        }
        weights = [1.0, 1.0]
        error_bias = torch.tensor(best.get("error_bias", []), dtype=torch.float32)
    else:
        weights_by_key = None
        weights = [float(best["trainer_grade_weight"]), float(best["group_aux_weight"])]
        error_bias = None
    models = []
    for checkpoint_path in checkpoint_paths:
        model, _, _ = load_single_model(checkpoint_path, "auto", label_maps, device)
        models.append(model)
    ensemble = WeightedLogitEnsemble(models, weights, weights_by_key, error_bias).to(device)
    ensemble.eval()
    return ensemble, ensemble_report_path, "ensemble"


def load_task_hybrid_model(
    task_hybrid_report_path: Path,
    label_maps: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, Path, str]:
    report = json.loads(task_hybrid_report_path.read_text(encoding="utf-8"))
    selected_tasks = {
        task: report["selected_tasks"][task]["source"]
        for task in ["exercise", "phase", "error"]
    }
    needed_sources = sorted(set(selected_tasks.values()))
    source_models: dict[str, torch.nn.Module] = {}
    for source_name in needed_sources:
        source = report["sources"][source_name]
        if source["type"] == "checkpoint":
            model, _, _ = load_single_model(Path(source["checkpoint"]), "auto", label_maps, device)
        elif source["type"] == "ensemble_report":
            model, _, _ = load_ensemble_model(Path(source["report"]), label_maps, device)
        else:
            raise ValueError(f"Unknown task hybrid source type: {source['type']}")
        source_models[source_name] = model
    hybrid = TaskHybridModel(source_models, selected_tasks).to(device)
    hybrid.eval()
    return hybrid, task_hybrid_report_path, "task_hybrid"


def load_model(
    checkpoint_path: Path | None,
    model_kind: str,
    label_maps: dict[str, Any],
    device: torch.device,
    ensemble_report_path: Path | None = None,
    task_hybrid_report_path: Path | None = None,
) -> tuple[torch.nn.Module | None, Path | None, str | None]:
    if task_hybrid_report_path is not None and task_hybrid_report_path.exists():
        return load_task_hybrid_model(task_hybrid_report_path, label_maps, device)
    if ensemble_report_path is not None and ensemble_report_path.exists():
        return load_ensemble_model(ensemble_report_path, label_maps, device)

    checkpoint_path = select_checkpoint(checkpoint_path)
    if checkpoint_path is None:
        return None, None, None
    return load_single_model(checkpoint_path, model_kind, label_maps, device)


def prepare_window(
    coords_window: np.ndarray,
    window_size: int,
    angle_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    config = PreprocessConfig(window_size=window_size)
    norm_coords, _ = normalize_coordinates(coords_window.astype(np.float32), AIHUB_JOINT_NAMES, config)
    angles, _ = compute_angle_features(norm_coords, AIHUB_JOINT_NAMES)
    distance_features, _ = compute_distance_ratio_features(norm_coords, AIHUB_JOINT_NAMES)
    aux_features = np.concatenate([angles, distance_features], axis=1).astype(np.float32)
    if aux_features.shape[1] < angle_dim:
        pad = np.zeros((aux_features.shape[0], angle_dim - aux_features.shape[1]), dtype=np.float32)
        aux_features = np.concatenate([aux_features, pad], axis=1)
    elif aux_features.shape[1] > angle_dim:
        aux_features = aux_features[:, :angle_dim]
    x = norm_coords[None].astype(np.float32)
    a = aux_features[None].astype(np.float32)
    return x, a, norm_coords, aux_features


def predict(
    model: torch.nn.Module | None,
    x: np.ndarray,
    angles: np.ndarray,
    label_maps: dict[str, Any],
    device: torch.device,
) -> dict[str, str | float]:
    if model is None:
        return {
            "exercise": "Model not loaded",
            "exercise_conf": 0.0,
            "phase": "Rule only",
            "phase_conf": 0.0,
            "error": "Rule only",
            "error_conf": 0.0,
        }

    with torch.no_grad():
        x_tensor = torch.from_numpy(x).to(device)
        angle_tensor = torch.from_numpy(angles).to(device)
        outputs = model(x_tensor, angle_tensor)

    exercise_prob = torch.softmax(outputs["exercise"], dim=1)[0]
    phase_prob = torch.softmax(outputs["phase"], dim=1)[0]
    error_prob = torch.softmax(outputs["error"], dim=1)[0]
    exercise_idx = int(exercise_prob.argmax().cpu())
    phase_idx = int(phase_prob.argmax().cpu())
    error_idx = int(error_prob.argmax().cpu())
    exercise_logits = outputs["exercise"][0].detach().cpu().numpy().astype(float)
    phase_logits = outputs["phase"][0].detach().cpu().numpy().astype(float)
    error_logits = outputs["error"][0].detach().cpu().numpy().astype(float)
    error_classes = [
        idx_to_label(label_maps, "idx_to_error_class", idx)
        for idx in range(int(error_prob.numel()))
    ]
    return {
        "exercise": idx_to_label(label_maps, "idx_to_exercise_class", exercise_idx),
        "exercise_conf": float(exercise_prob[exercise_idx].cpu()),
        "exercise_idx": exercise_idx,
        "exercise_logits": exercise_logits.tolist(),
        "exercise_probs": exercise_prob.detach().cpu().numpy().astype(float).tolist(),
        "phase": idx_to_label(label_maps, "idx_to_phase_class", phase_idx),
        "phase_conf": float(phase_prob[phase_idx].cpu()),
        "phase_idx": phase_idx,
        "phase_logits": phase_logits.tolist(),
        "phase_probs": phase_prob.detach().cpu().numpy().astype(float).tolist(),
        "error": idx_to_label(label_maps, "idx_to_error_class", error_idx),
        "error_conf": float(error_prob[error_idx].cpu()),
        "error_idx": error_idx,
        "error_logits": error_logits.tolist(),
        "error_probs": error_prob.detach().cpu().numpy().astype(float).tolist(),
        "error_classes": error_classes,
    }


def rule_based_feedback(norm_coords: np.ndarray, angles: np.ndarray) -> str:
    if angles.size == 0:
        return "Pose tracking"
    messages = detailed_coach_feedback(
        norm_coords,
        angles,
        AIHUB_JOINT_NAMES,
        {"exercise": "-", "phase": "-", "error": "Rule only", "error_conf": 0.0},
    )
    return short_feedback_line(messages)


def mediapipe_to_aihub_coords(results: Any, use_world_landmarks: bool) -> tuple[np.ndarray, float]:
    landmark_list = results.pose_world_landmarks if use_world_landmarks else results.pose_landmarks
    if landmark_list is None:
        raise ValueError("No pose landmarks found.")
    landmarks = landmark_list.landmark

    def point(index: int) -> np.ndarray:
        lm = landmarks[index]
        return np.asarray([lm.x, lm.y, lm.z], dtype=np.float32)

    def visibility(index: int) -> float:
        return float(getattr(landmarks[index], "visibility", 1.0))

    coords_by_name = {
        "Nose": point(0),
        "LEye": point(2),
        "REye": point(5),
        "LEar": point(7),
        "REar": point(8),
        "LShoulder": point(11),
        "RShoulder": point(12),
        "LElbow": point(13),
        "RElbow": point(14),
        "LWrist": point(15),
        "RWrist": point(16),
        "LHip": point(23),
        "RHip": point(24),
        "LKnee": point(25),
        "RKnee": point(26),
        "LAnkle": point(27),
        "RAnkle": point(28),
        "LHeel": point(29),
        "RHeel": point(30),
        "LBigToe": point(31),
        "RBigToe": point(32),
        "LSmallToe": point(31),
        "RSmallToe": point(32),
    }
    coords_by_name["Head"] = (coords_by_name["Nose"] + coords_by_name["LEye"] + coords_by_name["REye"]) / 3.0
    coords_by_name["Neck"] = (coords_by_name["LShoulder"] + coords_by_name["RShoulder"]) / 2.0
    coords_by_name["Hip"] = (coords_by_name["LHip"] + coords_by_name["RHip"]) / 2.0

    coords = np.stack([coords_by_name[name] for name in AIHUB_JOINT_NAMES], axis=0).astype(np.float32)
    core_visibility = np.mean(
        [
            visibility(11),
            visibility(12),
            visibility(23),
            visibility(24),
            visibility(25),
            visibility(26),
        ]
    )
    return coords, float(core_visibility)


def draw_text(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw, ImageFont

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        font_path = Path("C:/Windows/Fonts/malgun.ttf")
        font = ImageFont.truetype(str(font_path), 24) if font_path.exists() else ImageFont.load_default()
        small_font = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
        box_height = 36 + len(lines) * 31
        draw.rectangle((16, 16, 860, min(16 + box_height, frame.shape[0] - 12)), fill=(15, 23, 36))
        for i, line in enumerate(lines):
            draw.text((30, 28 + i * 31), line, fill=(235, 242, 255), font=font if i == 0 else small_font)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except Exception:
        box_height = 36 + len(lines) * 32
        cv2.rectangle(frame, (16, 16), (860, min(16 + box_height, frame.shape[0] - 12)), (15, 23, 36), thickness=-1)
        for i, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (30, 48 + i * 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (235, 242, 255),
                2,
                cv2.LINE_AA,
            )
        return frame


def run_synthetic(args: argparse.Namespace) -> None:
    label_maps = load_label_maps()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    checkpoint_path = None
    model_kind = None
    if not args.no_model:
        model, checkpoint_path, model_kind = load_model(
            args.checkpoint,
            args.model_kind,
            label_maps,
            device,
            getattr(args, "ensemble_report", None),
            getattr(args, "task_hybrid_report", None),
        )
        if model is not None and hasattr(model, "angle_dim"):
            args.angle_dim = int(getattr(model, "angle_dim"))
        if model is not None and hasattr(model, "angle_dim"):
            args.angle_dim = int(getattr(model, "angle_dim"))
    sample_error_head = load_live_sample_error_head(
        getattr(args, "sample_error_head", DEFAULT_SAMPLE_ERROR_HEAD_PATH),
        label_maps,
        device,
        getattr(args, "no_sample_error_head", False),
    )
    if sample_error_head is not None:
        model_kind = f"{model_kind}+sample_error_head"

    rng = np.random.default_rng(42)
    coords = rng.normal(0, 0.1, size=(args.window_size, len(AIHUB_JOINT_NAMES), 3)).astype(np.float32)
    coords[:, AIHUB_JOINT_NAMES.index("Hip"), :] = 0.0
    x, angles, norm_coords, angle_features = prepare_window(coords, args.window_size, args.angle_dim)
    pred = predict(model, x, angles, label_maps, device)
    feedback_messages = detailed_coach_feedback(norm_coords, angle_features, AIHUB_JOINT_NAMES, pred)
    print(
        json.dumps(
            {
                "device": str(device),
                "checkpoint": str(checkpoint_path) if checkpoint_path else None,
                "model_kind": model_kind,
                "x_shape": list(x.shape),
                "angles_shape": list(angles.shape),
                "prediction": pred,
                "feedback": feedback_messages,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def run_webcam(args: argparse.Namespace) -> None:
    label_maps = load_label_maps()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    checkpoint_path = None
    model_kind = None
    if not args.no_model:
        model, checkpoint_path, model_kind = load_model(
            args.checkpoint,
            args.model_kind,
            label_maps,
            device,
            getattr(args, "ensemble_report", None),
            getattr(args, "task_hybrid_report", None),
        )
    sample_error_head = load_live_sample_error_head(
        getattr(args, "sample_error_head", DEFAULT_SAMPLE_ERROR_HEAD_PATH),
        label_maps,
        device,
        getattr(args, "no_sample_error_head", False),
    )
    if sample_error_head is not None:
        model_kind = f"{model_kind}+sample_error_head"

    pose_runtime = create_pose_runtime(
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    buffer: deque[np.ndarray] = deque(maxlen=args.window_size)
    smoother = PredictionSmoother(maxlen=24)
    speaker = WindowsTTSSpeaker(enabled=args.tts, cooldown_seconds=args.tts_cooldown)
    prediction: dict[str, str | float] = {
        "exercise": "Collecting frames",
        "exercise_conf": 0.0,
        "phase": "-",
        "phase_conf": 0.0,
        "error": "-",
        "error_conf": 0.0,
        "camera_view": "-",
    }
    feedback_messages = ["전신이 화면에 보이게 서기"]

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {args.camera}")

    writer = None
    start_time = time.time()
    record_path = getattr(args, "record_path", None)
    if record_path is not None:
        record_path = Path(record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 1 else 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(record_path), fourcc, fps, (args.width, args.height))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose_runtime.process(rgb)
            if results.pose_landmarks:
                pose_runtime.draw_landmarks(frame, results)
                coords, visibility = mediapipe_to_aihub_coords(results, args.use_world_landmarks)
                if visibility >= 0.35:
                    buffer.append(coords)

                if len(buffer) == args.window_size:
                    coords_window = np.stack(list(buffer), axis=0)
                    x, angles, norm_coords, angle_features = prepare_window(
                        coords_window,
                        args.window_size,
                        args.angle_dim,
                    )
                    raw_prediction = predict(model, x, angles, label_maps, device)
                    prediction = smoother.update(raw_prediction)
                    if sample_error_head is not None:
                        prediction = sample_error_head.refine(prediction, list(smoother.history))
                    geometry = summarize_pose_geometry(norm_coords, AIHUB_JOINT_NAMES)
                    prediction["camera_view"] = geometry.camera_view_label
                    feedback_messages = detailed_coach_feedback(
                        norm_coords,
                        angle_features,
                        AIHUB_JOINT_NAMES,
                        prediction,
                    )
                    speaker.speak(
                        build_tts_message(prediction, feedback_messages, geometry),
                        key=f"{prediction.get('exercise','')}|{prediction.get('error','')}|{feedback_messages[0] if feedback_messages else ''}",
                    )
                else:
                    feedback_messages = [f"프레임 수집 중 {len(buffer)}/{args.window_size}"]
            else:
                feedback_messages = ["전신이 화면에 보이게 서기"]

            model_text = f"Model: {model_kind or 'rule'}"
            if checkpoint_path is not None and "smoke" in str(checkpoint_path):
                model_text += " smoke"
            lines = [
                "CrossFit AI Coach",
                f"Exercise: {prediction['exercise']} ({prediction['exercise_conf']:.2f})",
                f"Phase: {prediction['phase']} ({prediction['phase_conf']:.2f})",
                f"Error: {prediction['error']} ({prediction['error_conf']:.2f})",
                f"View: {prediction.get('camera_view', '-')}",
                f"Coach 1: {feedback_messages[0] if len(feedback_messages) > 0 else '-'}",
                f"Coach 2: {feedback_messages[1] if len(feedback_messages) > 1 else '-'}",
                f"Coach 3: {feedback_messages[2] if len(feedback_messages) > 2 else '-'}",
                model_text,
            ]
            frame = draw_text(frame, lines)
            if writer is not None:
                if frame.shape[1] != args.width or frame.shape[0] != args.height:
                    write_frame = cv2.resize(frame, (args.width, args.height))
                else:
                    write_frame = frame
                writer.write(write_frame)
            cv2.imshow("CrossFit AI Coach", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            max_seconds = getattr(args, "max_seconds", None)
            if max_seconds is not None and time.time() - start_time >= max_seconds:
                break
    finally:
        pose_runtime.close()

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if args.synthetic:
        run_synthetic(args)
    else:
        run_webcam(args)


if __name__ == "__main__":
    main()
