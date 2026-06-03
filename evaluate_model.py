from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from crossfit_dataset import create_data_loaders
from models import (
    STTRExerciseConditionedMultiTaskModel,
    STTRGroupAuxMultiTaskModel,
    STTRHierarchicalMultiTaskModel,
    STTRMultiTaskModel,
    TemporalTransformerBaseline,
)
from preprocessing_pipeline import PreprocessConfig
from train_baseline import run_epoch


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained CrossFit multi-task model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model-kind",
        choices=["auto", "sttr", "hierarchical", "exercise_conditioned", "group_aux", "baseline"],
        default="auto",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-max-samples", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def infer_model_kind(checkpoint: dict, requested: str) -> str:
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


def build_model(model_kind: str, checkpoint: dict, loader) -> nn.Module:
    if model_kind == "group_aux":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": loader.dataset.feature_dim,
            "hidden_dim": 160,
            "num_layers": 4,
            "num_heads": 4,
            "dropout": 0.3,
            "max_frames": 64,
            "num_exercise_classes": loader.dataset.num_exercise_classes,
            "num_phase_classes": loader.dataset.num_phase_classes,
            "num_error_classes": loader.dataset.num_error_classes,
            "num_error_groups": 8,
        }
        return STTRGroupAuxMultiTaskModel(**model_config)

    if model_kind == "exercise_conditioned":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": loader.dataset.feature_dim,
            "hidden_dim": 160,
            "num_layers": 4,
            "num_heads": 4,
            "dropout": 0.33,
            "max_frames": 64,
            "num_exercise_classes": loader.dataset.num_exercise_classes,
            "num_phase_classes": loader.dataset.num_phase_classes,
            "num_error_classes": loader.dataset.num_error_classes,
        }
        return STTRExerciseConditionedMultiTaskModel(**model_config)

    if model_kind == "hierarchical":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": loader.dataset.feature_dim,
            "hidden_dim": 160,
            "num_layers": 4,
            "num_heads": 4,
            "dropout": 0.3,
            "max_frames": 64,
            "num_exercise_classes": loader.dataset.num_exercise_classes,
            "num_phase_classes": loader.dataset.num_phase_classes,
            "num_error_classes": loader.dataset.num_error_classes,
        }
        return STTRHierarchicalMultiTaskModel(**model_config)

    if model_kind == "sttr":
        model_config = checkpoint.get("model_config") or {
            "num_joints": 26,
            "coord_dim": 3,
            "angle_dim": loader.dataset.feature_dim,
            "hidden_dim": 128,
            "num_layers": 3,
            "num_heads": 4,
            "dropout": 0.1,
            "max_frames": 64,
            "num_exercise_classes": loader.dataset.num_exercise_classes,
            "num_phase_classes": loader.dataset.num_phase_classes,
            "num_error_classes": loader.dataset.num_error_classes,
        }
        return STTRMultiTaskModel(**model_config)

    model_config = checkpoint.get("model_config")
    if model_config is not None:
        return TemporalTransformerBaseline(**model_config)
    config = checkpoint.get("config", {})
    return TemporalTransformerBaseline(
        angle_dim=loader.dataset.feature_dim,
        hidden_dim=int(config.get("hidden_dim", 128)),
        num_layers=int(config.get("layers", 2)),
        num_heads=int(config.get("heads", 4)),
        dropout=float(config.get("dropout", 0.1)),
        max_frames=int(config.get("window_size", 64)),
        num_exercise_classes=loader.dataset.num_exercise_classes,
        num_phase_classes=loader.dataset.num_phase_classes,
        num_error_classes=loader.dataset.num_error_classes,
    )


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PreprocessConfig(window_size=args.window_size, stride=args.stride)
    _, val_loader = create_data_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        config=config,
        train_max_samples=1,
        val_max_samples=args.val_max_samples,
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_kind = infer_model_kind(checkpoint, args.model_kind)
    model = build_model(model_kind, checkpoint, val_loader)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    metrics = run_epoch(
        model,
        val_loader,
        criterion,
        device,
        optimizer=None,
        max_batches=args.max_val_batches,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "model_kind": model_kind,
        "device": str(device),
        "metrics": metrics,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
