from __future__ import annotations

import csv
import json
import random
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
from models import STTRHierarchicalMultiTaskModel
from preprocessing_pipeline import PreprocessConfig
from train_baseline import accuracy, macro_f1_from_logits
from train_from_code import build_preprocessing, check_dataloader_once, write_json


@dataclass(frozen=True)
class TrainerGradeConfig:
    data_root: Path = default_data_root()
    output_dir: Path = PROJECT_ROOT / "runs" / "sttr_trainer_grade"

    seed: int = 42
    epochs: int = 50
    batch_size: int = 12
    lr: float = 1.5e-4
    weight_decay: float = 8e-4
    hidden_dim: int = 160
    layers: int = 4
    heads: int = 4
    dropout: float = 0.30
    window_size: int = 64
    stride: int = 16
    num_workers: int = 2

    exercise_loss_weight: float = 1.0
    phase_loss_weight: float = 0.8
    error_binary_loss_weight: float = 0.7
    error_loss_weight: float = 1.2
    label_smoothing: float = 0.04
    focal_gamma: float = 1.5
    coordinate_noise_std: float = 0.003

    ema_decay: float = 0.995
    early_stopping_patience: int = 7
    early_stopping_min_delta: float = 1e-4

    run_preprocess: bool = False
    run_dataloader_check: bool = True


# VS Code에서 이 파일을 실행하면 일반화 성능을 더 강하게 고려한 모델을 학습함.
CONFIG = TrainerGradeConfig()


class FocalCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits,
            target,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce).clamp(min=1e-6, max=1.0)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in self.shadow:
                    continue
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def apply_to(self, model: nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].data)

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name].data)
        self.backup = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def append_log(log_path: Path, message: str) -> None:
    print(message, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def class_weights_from_manifest(dataset: CrossFitWindowDataset, column: str, map_name: str) -> torch.Tensor:
    class_to_idx = dataset.label_maps[map_name]
    counts = np.zeros((len(class_to_idx),), dtype=np.float64)
    for _, row in dataset.manifest.iterrows():
        counts[class_to_idx[row[column]]] += 1
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(counts.sum() / counts)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.5, 2.2)
    return torch.tensor(weights, dtype=torch.float32)


def create_loaders(config: TrainerGradeConfig) -> tuple[DataLoader, DataLoader, CrossFitWindowDataset]:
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


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def augment_coordinates(x: torch.Tensor, std: float) -> torch.Tensor:
    if std <= 0:
        return x
    return x + torch.randn_like(x) * std


def error_binary_target(error_label: torch.Tensor) -> torch.Tensor:
    return (error_label != 0).long()


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    criteria: dict[str, nn.Module],
    config: TrainerGradeConfig,
) -> torch.Tensor:
    exercise_loss = criteria["exercise"](outputs["exercise"], batch["exercise_label"])
    phase_loss = criteria["phase"](outputs["phase"], batch["phase_label"])
    error_binary_loss = criteria["error_binary"](outputs["error_binary"], error_binary_target(batch["error_label"]))
    error_loss = criteria["error"](outputs["error"], batch["error_label"])
    return (
        config.exercise_loss_weight * exercise_loss
        + config.phase_loss_weight * phase_loss
        + config.error_binary_loss_weight * error_binary_loss
        + config.error_loss_weight * error_loss
    )


def binary_accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == target).float().mean().detach().cpu())


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criteria: dict[str, nn.Module],
    device: torch.device,
    config: TrainerGradeConfig,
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
        "error_acc": 0.0,
        "error_macro_f1": 0.0,
    }
    batches = 0

    for batch in loader:
        batch = move_batch(batch, device)
        x = augment_coordinates(batch["x"], config.coordinate_noise_std) if is_train else batch["x"]
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            outputs = model(x, batch["angles"])
            loss = compute_loss(outputs, batch, criteria, config)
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
        totals["error_acc"] += accuracy(outputs["error"], batch["error_label"])
        totals["error_macro_f1"] += macro_f1_from_logits(
            outputs["error"], batch["error_label"], loader.dataset.num_error_classes
        )
        batches += 1

    return {key: value / max(batches, 1) for key, value in totals.items()} | {"batches": float(batches)}


def validation_score(train_metrics: dict[str, float], val_metrics: dict[str, float]) -> float:
    error_gap = max(train_metrics["error_acc"] - val_metrics["error_acc"], 0.0)
    exercise_gap = max(train_metrics["exercise_acc"] - val_metrics["exercise_acc"], 0.0)
    return (
        0.25 * val_metrics["exercise_acc"]
        + 0.15 * val_metrics["phase_acc"]
        + 0.20 * val_metrics["error_binary_acc"]
        + 0.25 * val_metrics["error_acc"]
        + 0.15 * val_metrics["error_macro_f1"]
        - 0.18 * error_gap
        - 0.08 * exercise_gap
    )


def save_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    rows: list[dict[str, Any]] = []
    for record in history:
        row = {"epoch": record["epoch"], "score": record["score"], "lr": record["lr"]}
        row.update({f"train_{k}": v for k, v in record["train"].items()})
        row.update({f"val_{k}": v for k, v in record["val"].items()})
        rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_trainer_grade(config: TrainerGradeConfig = CONFIG) -> dict[str, Any]:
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

    exercise_weights = class_weights_from_manifest(train_dataset, "motion_category3", "exercise_class_to_idx").to(device)
    error_weights = class_weights_from_manifest(train_dataset, "motion_category4", "error_class_to_idx").to(device)
    criteria: dict[str, nn.Module] = {
        "exercise": nn.CrossEntropyLoss(weight=exercise_weights, label_smoothing=config.label_smoothing),
        "phase": nn.CrossEntropyLoss(label_smoothing=config.label_smoothing),
        "error_binary": FocalCrossEntropyLoss(gamma=1.0, label_smoothing=config.label_smoothing),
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
    }
    model = STTRHierarchicalMultiTaskModel(**model_config).to(device)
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
    append_log(log_path, f"classes=exercise:{train_loader.dataset.num_exercise_classes}, phase:{train_loader.dataset.num_phase_classes}, error:{train_loader.dataset.num_error_classes}")
    append_log(log_path, f"model=STTRHierarchicalMultiTaskModel hidden={config.hidden_dim} layers={config.layers} dropout={config.dropout}")
    append_log(log_path, f"regularization=weight_decay:{config.weight_decay}, label_smoothing:{config.label_smoothing}, ema:{config.ema_decay}, early_stopping_patience:{config.early_stopping_patience}")

    write_json(output_dir / "train_config.json", asdict(config))
    write_json(output_dir / "model_config.json", model_config)
    write_json(output_dir / "class_weights.json", {
        "exercise": exercise_weights.detach().cpu().tolist(),
        "error": error_weights.detach().cpu().tolist(),
    })

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_record: dict[str, Any] | None = None
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criteria, device, config, optimizer, ema)
        ema.apply_to(model)
        val_metrics = run_epoch(model, val_loader, criteria, device, config, optimizer=None)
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
            f"val_error={val_metrics['error_acc']:.3f} "
            f"val_error_f1={val_metrics['error_macro_f1']:.3f} "
            f"score={score:.4f} lr={lr:.6f}"
        )
        append_log(log_path, message)

        checkpoint = {
            "model_name": "STTRHierarchicalMultiTaskModel",
            "model_state_dict": checkpoint_state,
            "model_config": model_config,
            "train_config": asdict(config),
            "val_metrics": val_metrics,
            "epoch": epoch,
            "score": score,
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
        "overfitting_controls": [
            "hierarchical normal/error head",
            "focal loss",
            "moderate class weights",
            "label smoothing",
            "dropout",
            "weight decay",
            "coordinate noise augmentation",
            "EMA",
            "ReduceLROnPlateau",
            "gap-penalized validation score",
            "early stopping",
        ],
    }
    write_json(output_dir / "train_summary.json", summary)
    append_log(log_path, "training_finished=true")
    return summary


def main() -> None:
    summary = train_trainer_grade(CONFIG)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
