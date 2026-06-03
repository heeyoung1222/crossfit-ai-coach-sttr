from __future__ import annotations

import csv
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from crossfit_dataset import CrossFitWindowDataset
from experiment_config import PROJECT_ROOT, default_data_root
from models import STTRGroupAuxMultiTaskModel
from preprocessing_pipeline import PreprocessConfig
from train_baseline import accuracy, macro_f1_from_logits
from train_from_code import build_preprocessing, check_dataloader_once, write_json
from train_trainer_grade_from_code import (
    FocalCrossEntropyLoss,
    ModelEMA,
    append_log,
    augment_coordinates,
    binary_accuracy,
    class_weights_from_manifest,
    error_binary_target,
    move_batch,
    set_seed,
)


ERROR_GROUP_NAMES = [
    "normal",
    "trunk_hip",
    "foot",
    "shoulder",
    "overhead_arm",
    "elbow_shoulder",
    "arm_motion",
    "pull",
]


@dataclass(frozen=True)
class GroupAuxConfig:
    data_root: Path = default_data_root()
    output_dir: Path = PROJECT_ROOT / "runs" / "sttr_group_aux"

    seed: int = 42
    epochs: int = 60
    batch_size: int = 12
    lr: float = 1.4e-4
    weight_decay: float = 8e-4
    hidden_dim: int = 160
    layers: int = 4
    heads: int = 4
    dropout: float = 0.30
    window_size: int = 64
    stride: int = 16
    num_workers: int = 2

    exercise_loss_weight: float = 1.0
    phase_loss_weight: float = 0.7
    error_binary_loss_weight: float = 0.65
    error_group_loss_weight: float = 0.45
    error_loss_weight: float = 1.15
    label_smoothing: float = 0.04
    focal_gamma: float = 1.35
    coordinate_noise_std: float = 0.003

    ema_decay: float = 0.995
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 1e-4

    run_preprocess: bool = False
    run_dataloader_check: bool = True


CONFIG = GroupAuxConfig()


def error_type_to_group(error_type: str) -> str:
    if error_type == "정상":
        return "normal"
    if "풀동작" in error_type:
        return "pull"
    if "발뒤꿈치" in error_type:
        return "foot"
    if "오버헤드" in error_type:
        return "overhead_arm"
    if "팔꿈치" in error_type:
        return "elbow_shoulder"
    if error_type in {"팔동작오류", "팔움직임오류", "팔자세오류"}:
        return "arm_motion"
    if "어깨" in error_type:
        return "shoulder"
    return "trunk_hip"


def build_error_group_lookup(dataset: CrossFitWindowDataset) -> tuple[torch.Tensor, dict[str, Any]]:
    idx_to_error = dataset.label_maps["idx_to_error_class"]
    group_to_idx = {name: idx for idx, name in enumerate(ERROR_GROUP_NAMES)}
    lookup = np.zeros((dataset.num_error_classes,), dtype=np.int64)
    detail: dict[str, Any] = {"group_to_idx": group_to_idx, "error_to_group": {}}
    for idx in range(dataset.num_error_classes):
        error_type = str(idx_to_error[str(idx)])
        group = error_type_to_group(error_type)
        lookup[idx] = group_to_idx[group]
        detail["error_to_group"][error_type] = group
    return torch.tensor(lookup, dtype=torch.long), detail


def error_group_target(error_label: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    return lookup.to(error_label.device)[error_label]


def class_weights_from_labels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(labels.cpu(), minlength=num_classes).float().clamp_min(1.0)
    weights = torch.sqrt(counts.sum() / counts)
    weights = weights / weights.mean()
    return weights.clamp(0.6, 2.0)


def create_loaders(config: GroupAuxConfig) -> tuple[DataLoader, DataLoader, CrossFitWindowDataset]:
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)
    train_dataset = CrossFitWindowDataset(split="Training", config=preprocess_config)
    val_dataset = CrossFitWindowDataset(split="Validation", config=preprocess_config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader, train_dataset


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    criteria: dict[str, nn.Module],
    config: GroupAuxConfig,
    error_group_lookup: torch.Tensor,
) -> torch.Tensor:
    exercise_loss = criteria["exercise"](outputs["exercise"], batch["exercise_label"])
    phase_loss = criteria["phase"](outputs["phase"], batch["phase_label"])
    error_binary_loss = criteria["error_binary"](outputs["error_binary"], error_binary_target(batch["error_label"]))
    error_group_loss = criteria["error_group"](
        outputs["error_group"],
        error_group_target(batch["error_label"], error_group_lookup),
    )
    error_loss = criteria["error"](outputs["error"], batch["error_label"])
    return (
        config.exercise_loss_weight * exercise_loss
        + config.phase_loss_weight * phase_loss
        + config.error_binary_loss_weight * error_binary_loss
        + config.error_group_loss_weight * error_group_loss
        + config.error_loss_weight * error_loss
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criteria: dict[str, nn.Module],
    device: torch.device,
    config: GroupAuxConfig,
    error_group_lookup: torch.Tensor,
    optimizer: torch.optim.Optimizer | None = None,
    ema: ModelEMA | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {
        "loss": 0.0,
        "exercise_acc": 0.0,
        "phase_acc": 0.0,
        "error_binary_acc": 0.0,
        "error_group_acc": 0.0,
        "error_acc": 0.0,
        "error_macro_f1": 0.0,
    }
    batches = 0

    for batch in loader:
        batch = move_batch(batch, device)
        x = augment_coordinates(batch["x"], config.coordinate_noise_std) if is_train else batch["x"]
        group_target = error_group_target(batch["error_label"], error_group_lookup)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            outputs = model(x, batch["angles"])
            loss = compute_loss(outputs, batch, criteria, config, error_group_lookup)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if ema is not None:
                    ema.update(model)

        totals["loss"] += float(loss.detach().cpu())
        totals["exercise_acc"] += accuracy(outputs["exercise"], batch["exercise_label"])
        totals["phase_acc"] += accuracy(outputs["phase"], batch["phase_label"])
        totals["error_binary_acc"] += binary_accuracy(outputs["error_binary"], error_binary_target(batch["error_label"]))
        totals["error_group_acc"] += accuracy(outputs["error_group"], group_target)
        totals["error_acc"] += accuracy(outputs["error"], batch["error_label"])
        totals["error_macro_f1"] += macro_f1_from_logits(
            outputs["error"],
            batch["error_label"],
            loader.dataset.num_error_classes,
        )
        batches += 1

    return {key: value / max(batches, 1) for key, value in totals.items()} | {"batches": float(batches)}


def validation_score(train_metrics: dict[str, float], val_metrics: dict[str, float]) -> float:
    error_gap = max(train_metrics["error_acc"] - val_metrics["error_acc"], 0.0)
    error_f1_gap = max(train_metrics["error_macro_f1"] - val_metrics["error_macro_f1"], 0.0)
    exercise_gap = max(train_metrics["exercise_acc"] - val_metrics["exercise_acc"], 0.0)
    loss_gap = max(val_metrics["loss"] - train_metrics["loss"], 0.0)
    return (
        0.22 * val_metrics["exercise_acc"]
        + 0.10 * val_metrics["phase_acc"]
        + 0.10 * val_metrics["error_binary_acc"]
        + 0.06 * val_metrics["error_group_acc"]
        + 0.30 * val_metrics["error_acc"]
        + 0.22 * val_metrics["error_macro_f1"]
        - 0.12 * error_gap
        - 0.08 * error_f1_gap
        - 0.05 * exercise_gap
        - 0.01 * loss_gap
    )


def save_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    rows: list[dict[str, Any]] = []
    for record in history:
        row = {"epoch": record["epoch"], "score": record["score"], "lr": record["lr"]}
        row.update({f"train_{key}": value for key, value in record["train"].items()})
        row.update({f"val_{key}": value for key, value in record["val"].items()})
        rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_group_aux(config: GroupAuxConfig = CONFIG) -> dict[str, Any]:
    set_seed(config.seed)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    if config.run_preprocess:
        build_preprocessing(config)  # type: ignore[arg-type]
    if config.run_dataloader_check:
        check_dataloader_once(config)  # type: ignore[arg-type]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, train_dataset = create_loaders(config)
    error_group_lookup, error_group_detail = build_error_group_lookup(train_dataset)
    group_weights = class_weights_from_labels(error_group_lookup, len(ERROR_GROUP_NAMES)).to(device)

    exercise_weights = class_weights_from_manifest(train_dataset, "motion_category3", "exercise_class_to_idx").to(device)
    error_weights = class_weights_from_manifest(train_dataset, "motion_category4", "error_class_to_idx").to(device)
    criteria: dict[str, nn.Module] = {
        "exercise": nn.CrossEntropyLoss(weight=exercise_weights, label_smoothing=config.label_smoothing),
        "phase": nn.CrossEntropyLoss(label_smoothing=config.label_smoothing),
        "error_binary": FocalCrossEntropyLoss(gamma=1.0, label_smoothing=config.label_smoothing),
        "error_group": nn.CrossEntropyLoss(weight=group_weights, label_smoothing=config.label_smoothing),
        "error": FocalCrossEntropyLoss(weight=error_weights, gamma=config.focal_gamma, label_smoothing=config.label_smoothing),
    }

    model_config = {
        "num_joints": 26,
        "coord_dim": 3,
        "angle_dim": 10,
        "hidden_dim": config.hidden_dim,
        "num_layers": config.layers,
        "num_heads": config.heads,
        "dropout": config.dropout,
        "max_frames": config.window_size,
        "num_exercise_classes": train_loader.dataset.num_exercise_classes,
        "num_phase_classes": train_loader.dataset.num_phase_classes,
        "num_error_classes": train_loader.dataset.num_error_classes,
        "num_error_groups": len(ERROR_GROUP_NAMES),
    }
    model = STTRGroupAuxMultiTaskModel(**model_config).to(device)
    ema = ModelEMA(model, decay=config.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    append_log(log_path, f"device={device}")
    append_log(log_path, f"train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)}")
    append_log(log_path, f"classes=exercise:{train_loader.dataset.num_exercise_classes}, phase:{train_loader.dataset.num_phase_classes}, error:{train_loader.dataset.num_error_classes}, error_group:{len(ERROR_GROUP_NAMES)}")
    append_log(log_path, f"model=STTRGroupAuxMultiTaskModel hidden={config.hidden_dim} layers={config.layers} dropout={config.dropout}")
    append_log(log_path, f"regularization=weight_decay:{config.weight_decay}, label_smoothing:{config.label_smoothing}, ema:{config.ema_decay}, early_stopping_patience:{config.early_stopping_patience}")

    write_json(output_dir / "train_config.json", asdict(config))
    write_json(output_dir / "model_config.json", model_config)
    write_json(output_dir / "error_group_map.json", error_group_detail)
    write_json(output_dir / "class_weights.json", {
        "exercise": exercise_weights.detach().cpu().tolist(),
        "error_group": group_weights.detach().cpu().tolist(),
        "error": error_weights.detach().cpu().tolist(),
    })

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_record: dict[str, Any] | None = None
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criteria, device, config, error_group_lookup, optimizer, ema)
        ema.apply_to(model)
        val_metrics = run_epoch(model, val_loader, criteria, device, config, error_group_lookup, optimizer=None)
        checkpoint_state = deepcopy(model.state_dict())
        ema.restore(model)

        score = validation_score(train_metrics, val_metrics)
        scheduler.step(score)
        lr = float(optimizer.param_groups[0]["lr"])

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "score": score,
            "lr": lr,
        }
        history.append(record)
        write_json(output_dir / "history.json", history)
        save_history_csv(output_dir / "history.csv", history)

        message = (
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_ex={val_metrics['exercise_acc']:.3f} "
            f"val_phase={val_metrics['phase_acc']:.3f} "
            f"val_err_bin={val_metrics['error_binary_acc']:.3f} "
            f"val_err_group={val_metrics['error_group_acc']:.3f} "
            f"val_error={val_metrics['error_acc']:.3f} "
            f"val_error_f1={val_metrics['error_macro_f1']:.3f} "
            f"score={score:.4f} lr={lr:.6f}"
        )
        append_log(log_path, message)

        checkpoint = {
            "model_name": "STTRGroupAuxMultiTaskModel",
            "model_state_dict": checkpoint_state,
            "model_config": model_config,
            "train_config": asdict(config),
            "val_metrics": val_metrics,
            "epoch": epoch,
            "score": score,
            "error_group_map": error_group_detail,
        }
        torch.save(checkpoint, output_dir / "last_model.pt")

        if score > best_score + config.early_stopping_min_delta:
            best_score = score
            best_record = record
            stale_epochs = 0
            torch.save(checkpoint, output_dir / "best_model.pt")
        else:
            stale_epochs += 1

        if stale_epochs >= config.early_stopping_patience:
            append_log(log_path, f"early_stopping=true stopped_epoch={epoch}")
            break

    summary = {
        "output_dir": str(output_dir),
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "improvements": [
            "stable trainer-grade encoder",
            "auxiliary error group head",
            "normal/error binary head",
            "focal loss",
            "EMA",
            "gap-penalized validation score",
            "early stopping",
        ],
    }
    write_json(output_dir / "train_summary.json", summary)
    append_log(log_path, "training_finished=true")
    return summary


def main() -> None:
    summary = train_group_aux(CONFIG)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
