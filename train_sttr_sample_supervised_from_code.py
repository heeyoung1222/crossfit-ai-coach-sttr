from __future__ import annotations

import csv
import json
import os
import random
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from crossfit_dataset import DEFAULT_LABEL_MAPS, DEFAULT_MANIFEST
from experiment_config import PROJECT_ROOT
from models import STTRMultiTaskModel
from preprocessing_pipeline import PreprocessConfig, preprocess_sample
from sample_level_error_utils import classification_metrics, execution_phase_index


@dataclass(frozen=True)
class STTRSampleSupervisedConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "sttr_sample_supervised"

    seed: int = 42
    epochs: int = 45
    sample_batch_size: int = 1
    num_workers: int = 1
    window_size: int = 64
    stride: int = 16
    max_windows_per_sample: int = 12
    holdout_ratio: float = 0.5

    hidden_dim: int = 128
    layers: int = 3
    heads: int = 4
    dropout: float = 0.24
    lr: float = 1.4e-4
    weight_decay: float = 9e-4
    label_smoothing: float = 0.04
    coordinate_noise_std: float = 0.004
    focal_gamma: float = 1.4

    exercise_loss_weight: float = 1.4
    phase_loss_weight: float = 0.8
    error_loss_weight: float = 1.8
    window_aux_loss_weight: float = 0.25

    ema_decay: float = 0.995
    use_amp: bool = True
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 1e-4


CONFIG = STTRSampleSupervisedConfig()


class CrossFitSampleDataset(Dataset):
    """Sample-level dataset that returns every sliding window of one set."""

    def __init__(
        self,
        split: str,
        config: PreprocessConfig,
        sample_indices: list[int] | None = None,
        max_windows_per_sample: int | None = None,
        cache_size: int = 4,
    ) -> None:
        self.config = config
        self.label_maps = json.loads(DEFAULT_LABEL_MAPS.read_text(encoding="utf-8"))
        manifest = pd.read_csv(DEFAULT_MANIFEST, encoding="utf-8-sig")
        manifest = manifest[manifest["split"] == split].reset_index(drop=True)
        if sample_indices is not None:
            manifest = manifest.iloc[sample_indices].reset_index(drop=True)
        if manifest.empty:
            raise ValueError(f"No samples for split={split}")
        self.manifest = manifest
        self.split = split
        self.max_windows_per_sample = max_windows_per_sample
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.cache_size = cache_size

    @property
    def num_exercise_classes(self) -> int:
        return len(self.label_maps["exercise_class_to_idx"])

    @property
    def num_phase_classes(self) -> int:
        return len(self.label_maps["phase_class_to_idx"])

    @property
    def num_error_classes(self) -> int:
        return len(self.label_maps["error_class_to_idx"])

    @property
    def feature_dim(self) -> int:
        sample = self._cache.get(0)
        if sample is None:
            sample = self.__getitem__(0)
        return int(sample["angles"].shape[-1])

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx in self._cache:
            item = self._cache.pop(idx)
            self._cache[idx] = item
            return item

        row = self.manifest.iloc[idx]
        exercise_idx = self.label_maps["exercise_class_to_idx"][row["motion_category3"]]
        error_idx = self.label_maps["error_class_to_idx"][row["motion_category4"]]
        processed = preprocess_sample(
            Path(row["csv_path"]),
            Path(row["annotation_path"]),
            int(exercise_idx),
            int(error_idx),
            self.config,
        )
        if self.max_windows_per_sample is not None and processed["x"].shape[0] > self.max_windows_per_sample:
            keep_idx = np.linspace(
                0,
                processed["x"].shape[0] - 1,
                self.max_windows_per_sample,
                dtype=np.int64,
            )
        else:
            keep_idx = np.arange(processed["x"].shape[0], dtype=np.int64)
        item = {
            "x": torch.from_numpy(processed["x"][keep_idx]).float(),
            "angles": torch.from_numpy(
                np.concatenate(
                    [
                        processed["angles"][keep_idx],
                        processed["distance_features"][keep_idx],
                    ],
                    axis=-1,
                )
            ).float(),
            "distance_features": torch.from_numpy(processed["distance_features"][keep_idx]).float(),
            "phase_label": torch.from_numpy(processed["phase_label"][keep_idx]).long(),
            "exercise_label": torch.tensor(int(exercise_idx), dtype=torch.long),
            "error_label": torch.tensor(int(error_idx), dtype=torch.long),
            "sample_id": str(row["sample_id"]),
        }
        self._cache[idx] = item
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return item


def sample_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    x_parts: list[torch.Tensor] = []
    angle_parts: list[torch.Tensor] = []
    phase_parts: list[torch.Tensor] = []
    sample_index_parts: list[torch.Tensor] = []
    exercise_labels: list[torch.Tensor] = []
    error_labels: list[torch.Tensor] = []
    sample_ids: list[str] = []

    for sample_idx, item in enumerate(items):
        n_windows = int(item["x"].shape[0])
        x_parts.append(item["x"])
        angle_parts.append(item["angles"])
        phase_parts.append(item["phase_label"])
        sample_index_parts.append(torch.full((n_windows,), sample_idx, dtype=torch.long))
        exercise_labels.append(item["exercise_label"])
        error_labels.append(item["error_label"])
        sample_ids.append(str(item["sample_id"]))

    return {
        "x": torch.cat(x_parts, dim=0),
        "angles": torch.cat(angle_parts, dim=0),
        "phase_label": torch.cat(phase_parts, dim=0),
        "sample_index": torch.cat(sample_index_parts, dim=0),
        "exercise_label": torch.stack(exercise_labels),
        "error_label": torch.stack(error_labels),
        "sample_ids": sample_ids,
        "num_samples": len(items),
    }


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 1.4, label_smoothing: float = 0.0) -> None:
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
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}
        self.backup: dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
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


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def append_log(log_path: Path, message: str) -> None:
    print(message, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def stratified_indices(manifest: pd.DataFrame, column: str, holdout_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    calibration: list[int] = []
    holdout: list[int] = []
    for _, group in manifest.groupby(column, sort=True):
        indices = group.index.to_numpy(dtype=np.int64).copy()
        rng.shuffle(indices)
        if len(indices) == 1:
            calibration.extend(indices.tolist())
            continue
        hold_count = max(1, int(round(len(indices) * holdout_ratio)))
        hold_count = min(hold_count, len(indices) - 1)
        holdout.extend(indices[:hold_count].tolist())
        calibration.extend(indices[hold_count:].tolist())
    return sorted(calibration), sorted(holdout)


def sample_class_weights(dataset: CrossFitSampleDataset, column: str, map_name: str) -> torch.Tensor:
    class_to_idx = dataset.label_maps[map_name]
    counts = np.zeros((len(class_to_idx),), dtype=np.float64)
    for _, row in dataset.manifest.iterrows():
        counts[class_to_idx[row[column]]] += 1
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(counts.sum() / counts)
    weights = np.clip(weights / weights.mean(), 0.45, 2.5)
    return torch.tensor(weights, dtype=torch.float32)


def sample_weights(dataset: CrossFitSampleDataset, exercise_weights: torch.Tensor, error_weights: torch.Tensor) -> torch.Tensor:
    ex_map = dataset.label_maps["exercise_class_to_idx"]
    err_map = dataset.label_maps["error_class_to_idx"]
    weights: list[float] = []
    for _, row in dataset.manifest.iterrows():
        ex = ex_map[row["motion_category3"]]
        err = err_map[row["motion_category4"]]
        weights.append(float(0.35 * exercise_weights[ex] + 0.65 * error_weights[err]))
    return torch.tensor(weights, dtype=torch.double)


def make_loaders(config: STTRSampleSupervisedConfig) -> tuple[DataLoader, DataLoader, DataLoader, CrossFitSampleDataset]:
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)
    train_dataset = CrossFitSampleDataset(
        "Training",
        preprocess_config,
        max_windows_per_sample=config.max_windows_per_sample,
    )
    val_full = CrossFitSampleDataset(
        "Validation",
        preprocess_config,
        max_windows_per_sample=config.max_windows_per_sample,
    )
    calibration_idx, holdout_idx = stratified_indices(val_full.manifest, "motion_category4", config.holdout_ratio, config.seed)
    calibration_dataset = CrossFitSampleDataset(
        "Validation",
        preprocess_config,
        sample_indices=calibration_idx,
        max_windows_per_sample=config.max_windows_per_sample,
    )
    holdout_dataset = CrossFitSampleDataset(
        "Validation",
        preprocess_config,
        sample_indices=holdout_idx,
        max_windows_per_sample=config.max_windows_per_sample,
    )

    exercise_weights = sample_class_weights(train_dataset, "motion_category3", "exercise_class_to_idx")
    error_weights = sample_class_weights(train_dataset, "motion_category4", "error_class_to_idx")
    sampler = WeightedRandomSampler(
        weights=sample_weights(train_dataset, exercise_weights, error_weights),
        num_samples=len(train_dataset),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.sample_batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=sample_collate,
        drop_last=False,
    )
    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=config.sample_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=sample_collate,
        drop_last=False,
    )
    holdout_loader = DataLoader(
        holdout_dataset,
        batch_size=config.sample_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=sample_collate,
        drop_last=False,
    )
    return train_loader, calibration_loader, holdout_loader, train_dataset


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def pool_logits(logits: torch.Tensor, phase_logits: torch.Tensor, sample_index: torch.Tensor, num_samples: int, exec_idx: int) -> torch.Tensor:
    logits = logits.float()
    phase_logits = phase_logits.float()
    phase_prob = torch.softmax(phase_logits, dim=1)[:, exec_idx].clamp(min=0.05)
    weighted = logits * phase_prob.unsqueeze(1)
    pooled = logits.new_zeros((num_samples, logits.shape[1]))
    denom = logits.new_zeros((num_samples, 1))
    pooled.index_add_(0, sample_index, weighted)
    denom.index_add_(0, sample_index, phase_prob.unsqueeze(1))
    return pooled / denom.clamp(min=1e-6)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    criteria: dict[str, nn.Module],
    config: STTRSampleSupervisedConfig,
    exec_idx: int,
) -> torch.Tensor:
    sample_index = batch["sample_index"]
    num_samples = int(batch["num_samples"])
    pooled_exercise = pool_logits(outputs["exercise"], outputs["phase"], sample_index, num_samples, exec_idx)
    pooled_error = pool_logits(outputs["error"], outputs["phase"], sample_index, num_samples, exec_idx)
    window_exercise_target = batch["exercise_label"][sample_index]
    window_error_target = batch["error_label"][sample_index]

    exercise_loss = criteria["exercise"](pooled_exercise, batch["exercise_label"])
    phase_loss = criteria["phase"](outputs["phase"], batch["phase_label"])
    error_loss = criteria["error"](pooled_error, batch["error_label"])
    aux_loss = criteria["window_aux_exercise"](outputs["exercise"], window_exercise_target)
    aux_loss = aux_loss + criteria["window_aux_error"](outputs["error"], window_error_target)
    return (
        config.exercise_loss_weight * exercise_loss
        + config.phase_loss_weight * phase_loss
        + config.error_loss_weight * error_loss
        + config.window_aux_loss_weight * aux_loss
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criteria: dict[str, nn.Module],
    device: torch.device,
    config: STTRSampleSupervisedConfig,
    exec_idx: int,
    optimizer: torch.optim.Optimizer | None = None,
    ema: ModelEMA | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    use_amp = bool(config.use_amp and device.type == "cuda")
    model.train(is_train)
    total_loss = 0.0
    batches = 0
    sample_ex_pred: list[np.ndarray] = []
    sample_ex_true: list[np.ndarray] = []
    sample_err_pred: list[np.ndarray] = []
    sample_err_true: list[np.ndarray] = []
    phase_pred: list[np.ndarray] = []
    phase_true: list[np.ndarray] = []
    window_ex_pred: list[np.ndarray] = []
    window_ex_true: list[np.ndarray] = []
    window_err_pred: list[np.ndarray] = []
    window_err_true: list[np.ndarray] = []

    for batch in loader:
        batch = move_batch(batch, device)
        x = batch["x"]
        if is_train and config.coordinate_noise_std > 0:
            x = x + torch.randn_like(x) * config.coordinate_noise_std
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(x, batch["angles"])
                loss = compute_loss(outputs, batch, criteria, config, exec_idx)
            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                if ema is not None:
                    ema.update(model)

        with torch.no_grad():
            sample_index = batch["sample_index"]
            num_samples = int(batch["num_samples"])
            pooled_exercise = pool_logits(outputs["exercise"], outputs["phase"], sample_index, num_samples, exec_idx)
            pooled_error = pool_logits(outputs["error"], outputs["phase"], sample_index, num_samples, exec_idx)
            sample_ex_pred.append(pooled_exercise.argmax(dim=1).detach().cpu().numpy())
            sample_ex_true.append(batch["exercise_label"].detach().cpu().numpy())
            sample_err_pred.append(pooled_error.argmax(dim=1).detach().cpu().numpy())
            sample_err_true.append(batch["error_label"].detach().cpu().numpy())
            phase_pred.append(outputs["phase"].argmax(dim=1).detach().cpu().numpy())
            phase_true.append(batch["phase_label"].detach().cpu().numpy())
            window_ex_pred.append(outputs["exercise"].argmax(dim=1).detach().cpu().numpy())
            window_ex_true.append(batch["exercise_label"][sample_index].detach().cpu().numpy())
            window_err_pred.append(outputs["error"].argmax(dim=1).detach().cpu().numpy())
            window_err_true.append(batch["error_label"][sample_index].detach().cpu().numpy())

        total_loss += float(loss.detach().cpu())
        batches += 1

    sample_ex_pred_arr = np.concatenate(sample_ex_pred)
    sample_ex_true_arr = np.concatenate(sample_ex_true)
    sample_err_pred_arr = np.concatenate(sample_err_pred)
    sample_err_true_arr = np.concatenate(sample_err_true)
    phase_pred_arr = np.concatenate(phase_pred)
    phase_true_arr = np.concatenate(phase_true)
    window_ex_pred_arr = np.concatenate(window_ex_pred)
    window_ex_true_arr = np.concatenate(window_ex_true)
    window_err_pred_arr = np.concatenate(window_err_pred)
    window_err_true_arr = np.concatenate(window_err_true)

    num_ex = loader.dataset.num_exercise_classes
    num_phase = loader.dataset.num_phase_classes
    num_err = loader.dataset.num_error_classes
    sample_ex = classification_metrics(sample_ex_pred_arr, sample_ex_true_arr, num_ex)
    sample_err = classification_metrics(sample_err_pred_arr, sample_err_true_arr, num_err)
    phase = classification_metrics(phase_pred_arr, phase_true_arr, num_phase)
    window_ex = classification_metrics(window_ex_pred_arr, window_ex_true_arr, num_ex)
    window_err = classification_metrics(window_err_pred_arr, window_err_true_arr, num_err)

    return {
        "loss": total_loss / max(batches, 1),
        "sample_exercise_acc": sample_ex["accuracy"],
        "sample_exercise_macro_f1": sample_ex["macro_f1"],
        "sample_error_acc": sample_err["accuracy"],
        "sample_error_macro_f1": sample_err["macro_f1"],
        "window_exercise_acc": window_ex["accuracy"],
        "window_error_acc": window_err["accuracy"],
        "phase_acc": phase["accuracy"],
        "phase_macro_f1": phase["macro_f1"],
        "batches": float(batches),
    }


def validation_score(train_metrics: dict[str, float], val_metrics: dict[str, float]) -> float:
    ex_gap = max(0.0, train_metrics["sample_exercise_acc"] - val_metrics["sample_exercise_acc"])
    err_gap = max(0.0, train_metrics["sample_error_acc"] - val_metrics["sample_error_acc"])
    return (
        0.25 * val_metrics["sample_exercise_acc"]
        + 0.35 * val_metrics["sample_error_acc"]
        + 0.25 * val_metrics["sample_error_macro_f1"]
        + 0.15 * val_metrics["phase_acc"]
        - 0.15 * ex_gap
        - 0.25 * err_gap
    )


def save_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    rows: list[dict[str, Any]] = []
    for record in history:
        row = {"epoch": record["epoch"], "score": record["score"], "lr": record["lr"]}
        row.update({f"train_{key}": value for key, value in record["train"].items()})
        row.update({f"calibration_{key}": value for key, value in record["calibration"].items()})
        row.update({f"holdout_{key}": value for key, value in record["holdout"].items()})
        rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_sttr_sample_supervised(config: STTRSampleSupervisedConfig = CONFIG) -> dict[str, Any]:
    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, calibration_loader, holdout_loader, train_dataset = make_loaders(config)
    exec_idx = execution_phase_index(train_dataset.label_maps)

    exercise_weights = sample_class_weights(train_dataset, "motion_category3", "exercise_class_to_idx").to(device)
    error_weights = sample_class_weights(train_dataset, "motion_category4", "error_class_to_idx").to(device)
    criteria: dict[str, nn.Module] = {
        "exercise": nn.CrossEntropyLoss(weight=exercise_weights, label_smoothing=config.label_smoothing),
        "phase": nn.CrossEntropyLoss(label_smoothing=config.label_smoothing),
        "error": FocalCrossEntropyLoss(weight=error_weights, gamma=config.focal_gamma, label_smoothing=config.label_smoothing),
        "window_aux_exercise": nn.CrossEntropyLoss(weight=exercise_weights, label_smoothing=config.label_smoothing),
        "window_aux_error": FocalCrossEntropyLoss(weight=error_weights, gamma=config.focal_gamma, label_smoothing=config.label_smoothing),
    }

    model_config = {
        "num_joints": 26,
        "coord_dim": 3,
        "angle_dim": train_dataset.feature_dim,
        "hidden_dim": config.hidden_dim,
        "num_layers": config.layers,
        "num_heads": config.heads,
        "dropout": config.dropout,
        "max_frames": config.window_size,
        "num_exercise_classes": train_dataset.num_exercise_classes,
        "num_phase_classes": train_dataset.num_phase_classes,
        "num_error_classes": train_dataset.num_error_classes,
    }
    model = STTRMultiTaskModel(**model_config).to(device)
    ema = ModelEMA(model, config.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(config.use_amp and device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    append_log(log_path, f"device={device}")
    append_log(log_path, f"model=STTRMultiTaskModel sample-supervised hidden={config.hidden_dim} layers={config.layers}")
    append_log(log_path, f"train_samples={len(train_loader.dataset)} calibration_samples={len(calibration_loader.dataset)} holdout_samples={len(holdout_loader.dataset)}")
    append_log(log_path, f"memory=sample_batch_size:{config.sample_batch_size}, max_windows_per_sample:{config.max_windows_per_sample}, amp:{config.use_amp}")
    append_log(log_path, f"regularization=dropout:{config.dropout}, weight_decay:{config.weight_decay}, label_smoothing:{config.label_smoothing}, ema:{config.ema_decay}")
    write_json(config.output_dir / "train_config.json", asdict(config))
    write_json(config.output_dir / "model_config.json", model_config)

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_record: dict[str, Any] | None = None
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criteria, device, config, exec_idx, optimizer, ema, scaler)
        ema.apply_to(model)
        calibration_metrics = run_epoch(model, calibration_loader, criteria, device, config, exec_idx)
        holdout_metrics = run_epoch(model, holdout_loader, criteria, device, config, exec_idx)
        checkpoint_state = deepcopy(model.state_dict())
        ema.restore(model)

        score = validation_score(train_metrics, calibration_metrics)
        scheduler.step(score)
        lr = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "calibration": calibration_metrics,
            "holdout": holdout_metrics,
            "score": score,
            "lr": lr,
        }
        history.append(record)
        write_json(config.output_dir / "history.json", history)
        save_history_csv(config.output_dir / "history.csv", history)
        append_log(
            log_path,
            f"epoch={epoch} "
            f"cal_ex={calibration_metrics['sample_exercise_acc']:.3f} "
            f"cal_err={calibration_metrics['sample_error_acc']:.3f} "
            f"cal_err_f1={calibration_metrics['sample_error_macro_f1']:.3f} "
            f"hold_ex={holdout_metrics['sample_exercise_acc']:.3f} "
            f"hold_err={holdout_metrics['sample_error_acc']:.3f} "
            f"hold_err_f1={holdout_metrics['sample_error_macro_f1']:.3f} "
            f"phase={calibration_metrics['phase_acc']:.3f} score={score:.4f} lr={lr:.6f}",
        )

        checkpoint = {
            "model_name": "STTRMultiTaskModel",
            "model_state_dict": checkpoint_state,
            "model_config": model_config,
            "train_config": asdict(config),
            "epoch": epoch,
            "score": score,
            "calibration_metrics": calibration_metrics,
            "holdout_metrics": holdout_metrics,
        }
        torch.save(checkpoint, config.output_dir / "last_model.pt")

        if score > best_score + config.early_stopping_min_delta:
            best_score = score
            best_record = record
            stale_epochs = 0
            torch.save(checkpoint, config.output_dir / "best_model.pt")
        else:
            stale_epochs += 1

        if stale_epochs >= config.early_stopping_patience:
            append_log(log_path, f"early_stopping=true stopped_epoch={epoch}")
            break

    summary = {
        "output_dir": str(config.output_dir),
        "model_name": "STTRMultiTaskModel",
        "training_style": "sample-supervised ST-TR",
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "overfitting_check": (
            {
                "exercise_gap_train_to_calibration": max(
                    0.0,
                    float(best_record["train"]["sample_exercise_acc"]) - float(best_record["calibration"]["sample_exercise_acc"]),
                ),
                "error_gap_train_to_calibration": max(
                    0.0,
                    float(best_record["train"]["sample_error_acc"]) - float(best_record["calibration"]["sample_error_acc"]),
                ),
                "judgement": (
                    "과적합 징후 작음"
                    if max(
                        0.0,
                        float(best_record["train"]["sample_error_acc"]) - float(best_record["calibration"]["sample_error_acc"]),
                    )
                    < 0.10
                    else "과적합 가능성 점검 필요"
                ),
            }
            if best_record is not None
            else None
        ),
        "note": "Window-level Error Type 90% is structurally difficult; webcam coaching should report sample-level ST-TR metrics.",
    }
    write_json(config.output_dir / "train_summary.json", summary)
    append_log(log_path, "training_finished=true")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    train_sttr_sample_supervised(CONFIG)
