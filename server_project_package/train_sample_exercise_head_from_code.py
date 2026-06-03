from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from exercise_expert import (
    TARGET_EXERCISE_CLASSES,
    SampleExerciseHead,
    build_sample_exercise_features,
    per_class_counts,
    target_mean_accuracy,
)
from experiment_config import PROJECT_ROOT
from sample_level_error_utils import collect_logits_with_meta, create_split_loader, execution_phase_index, classification_metrics


@dataclass(frozen=True)
class SampleExerciseHeadConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "sample_exercise_head"
    proposal_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"

    seed: int = 42
    epochs: int = 180
    batch_size: int = 32
    head_batch_size: int = 128
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16
    holdout_ratio: float = 0.5

    hidden_dim: int = 128
    dropout: float = 0.42
    lr: float = 1.0e-3
    weight_decay: float = 1.8e-3
    label_smoothing: float = 0.05
    feature_noise_std: float = 0.01
    early_stopping_patience: int = 22
    early_stopping_min_delta: float = 1e-4


CONFIG = SampleExerciseHeadConfig()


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


def save_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    rows: list[dict[str, Any]] = []
    for record in history:
        row = {"epoch": record["epoch"], "score": record["score"], "lr": record["lr"]}
        row.update({f"train_{key}": value for key, value in record["train"].items() if key != "per_class"})
        row.update({f"calibration_{key}": value for key, value in record["calibration"].items() if key != "per_class"})
        row.update({f"holdout_{key}": value for key, value in record["holdout"].items() if key != "per_class"})
        rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stratified_split(labels: np.ndarray, holdout_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    calibration: list[int] = []
    holdout: list[int] = []
    for cls in sorted(set(labels.tolist())):
        indices = np.where(labels == cls)[0]
        rng.shuffle(indices)
        if len(indices) == 1:
            calibration.extend(indices.tolist())
            continue
        holdout_count = max(1, int(round(len(indices) * holdout_ratio)))
        holdout_count = min(holdout_count, len(indices) - 1)
        holdout.extend(indices[:holdout_count].tolist())
        calibration.extend(indices[holdout_count:].tolist())
    return np.asarray(sorted(calibration), dtype=np.int64), np.asarray(sorted(holdout), dtype=np.int64)


def class_weights(labels: np.ndarray, num_classes: int, class_names: list[str]) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(counts.sum() / counts)
    weights = weights / weights.mean()
    for idx, name in enumerate(class_names):
        if name in TARGET_EXERCISE_CLASSES:
            weights[idx] *= 1.18
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.45, 2.4)
    return torch.tensor(weights, dtype=torch.float32)


def make_loader(x: np.ndarray, y: np.ndarray, weights: torch.Tensor, batch_size: int) -> DataLoader:
    sample_weights = weights[y].double()
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False)


def evaluate_head(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    criterion: nn.Module,
    class_names: list[str],
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x).float().to(device))
        loss = criterion(logits, torch.from_numpy(y).long().to(device))
        preds = logits.argmax(dim=1).detach().cpu().numpy()
    per_class = per_class_counts(preds, y, class_names)
    return {
        "loss": float(loss.detach().cpu()),
        **classification_metrics(preds, y, len(class_names)),
        "target_mean_accuracy": target_mean_accuracy(per_class),
        "per_class": per_class,
    }


def validation_score(train_metrics: dict[str, Any], calibration_metrics: dict[str, Any]) -> float:
    macro_gap = max(0.0, float(train_metrics["macro_f1"]) - float(calibration_metrics["macro_f1"]))
    target_gap = max(0.0, float(train_metrics["target_mean_accuracy"]) - float(calibration_metrics["target_mean_accuracy"]))
    return (
        0.28 * float(calibration_metrics["accuracy"])
        + 0.32 * float(calibration_metrics["macro_f1"])
        + 0.40 * float(calibration_metrics["target_mean_accuracy"])
        - 0.20 * macro_gap
        - 0.30 * target_gap
    )


def train_sample_exercise_head(config: SampleExerciseHeadConfig = CONFIG) -> dict[str, Any]:
    if not config.proposal_checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {config.proposal_checkpoint}")

    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = create_split_loader("Training", config.batch_size, config.num_workers, config.window_size, config.stride)
    val_loader = create_split_loader("Validation", config.batch_size, config.num_workers, config.window_size, config.stride)
    exec_idx = execution_phase_index(val_loader.dataset.label_maps)
    class_names = [
        str(val_loader.dataset.label_maps["idx_to_exercise_class"][str(idx)])
        for idx in range(val_loader.dataset.num_exercise_classes)
    ]

    append_log(log_path, f"device={device}")
    append_log(log_path, f"proposal_checkpoint={config.proposal_checkpoint}")
    append_log(log_path, f"target_classes={list(TARGET_EXERCISE_CLASSES)}")

    train_logits, train_targets, train_sample_ids, model_kind = collect_logits_with_meta(config.proposal_checkpoint, train_loader, device)
    val_logits, val_targets, val_sample_ids, _ = collect_logits_with_meta(config.proposal_checkpoint, val_loader, device)
    train_x, train_y, train_ids = build_sample_exercise_features(train_logits, train_targets, train_sample_ids, exec_idx)
    val_x, val_y, val_ids = build_sample_exercise_features(val_logits, val_targets, val_sample_ids, exec_idx)
    calibration_idx, holdout_idx = stratified_split(val_y, config.holdout_ratio, config.seed)

    feature_mean = train_x.mean(axis=0, keepdims=True)
    feature_std = np.maximum(train_x.std(axis=0, keepdims=True), 1e-6)
    train_x_norm = ((train_x - feature_mean) / feature_std).astype(np.float32)
    val_x_norm = ((val_x - feature_mean) / feature_std).astype(np.float32)

    append_log(log_path, f"base_model_kind={model_kind}")
    append_log(log_path, f"train_samples={len(train_y)} calibration_samples={len(calibration_idx)} holdout_samples={len(holdout_idx)} feature_dim={train_x.shape[1]}")

    weights = class_weights(train_y, len(class_names), class_names)
    head_loader = make_loader(train_x_norm, train_y, weights, config.head_batch_size)
    model = SampleExerciseHead(
        input_dim=train_x_norm.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=len(class_names),
        dropout=config.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=config.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=6,
        min_lr=2e-5,
    )

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_record: dict[str, Any] | None = None
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch_x, batch_y in head_loader:
            optimizer.zero_grad(set_to_none=True)
            noisy_x = batch_x
            if config.feature_noise_std > 0:
                noisy_x = noisy_x + torch.randn_like(noisy_x) * config.feature_noise_std
            logits = model(noisy_x.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_metrics = evaluate_head(model, train_x_norm, train_y, device, criterion, class_names)
        calibration_metrics = evaluate_head(model, val_x_norm[calibration_idx], val_y[calibration_idx], device, criterion, class_names)
        holdout_metrics = evaluate_head(model, val_x_norm[holdout_idx], val_y[holdout_idx], device, criterion, class_names)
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
            f"cal_acc={calibration_metrics['accuracy']:.4f} "
            f"cal_f1={calibration_metrics['macro_f1']:.4f} "
            f"cal_target={calibration_metrics['target_mean_accuracy']:.4f} "
            f"hold_acc={holdout_metrics['accuracy']:.4f} "
            f"hold_f1={holdout_metrics['macro_f1']:.4f} "
            f"hold_target={holdout_metrics['target_mean_accuracy']:.4f} "
            f"score={score:.4f} lr={lr:.6f}",
        )

        checkpoint = {
            "model_name": "SampleExerciseHead",
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "input_dim": int(train_x_norm.shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_exercise_classes": len(class_names),
            "class_names": class_names,
            "target_class_names": list(TARGET_EXERCISE_CLASSES),
            "feature_mean": feature_mean.astype(np.float32),
            "feature_std": feature_std.astype(np.float32),
            "phase_execution_index": exec_idx,
            "base_checkpoint": str(config.proposal_checkpoint),
            "calibration_sample_ids": [val_ids[i] for i in calibration_idx.tolist()],
            "holdout_sample_ids": [val_ids[i] for i in holdout_idx.tolist()],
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
        "base_model_kind": model_kind,
        "base_checkpoint": str(config.proposal_checkpoint),
        "target_classes": list(TARGET_EXERCISE_CLASSES),
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "split": {
            "train_samples": int(len(train_y)),
            "calibration_samples": int(len(calibration_idx)),
            "holdout_samples": int(len(holdout_idx)),
            "holdout_ratio": config.holdout_ratio,
            "stratified_by": "exercise_class",
        },
        "interpretation": {
            "goal": "약한 운동군을 sample/history-level로 재판정해 웹캠 운동 종류 안정성을 높임",
            "overfitting_control": "calibration으로 early stopping, holdout은 선택에 사용하지 않는 stricter check",
            "caution": "공식 AI Hub split은 actor overlap이 있으므로 완전 actor-disjoint test는 아님",
        },
    }
    write_json(config.output_dir / "train_summary.json", summary)

    lines = [
        "# Sample-Level Exercise Head",
        "",
        f"- Base checkpoint: `{config.proposal_checkpoint}`",
        f"- Target classes: `{', '.join(TARGET_EXERCISE_CLASSES)}`",
        f"- Best score: `{best_score:.4f}`",
    ]
    if best_record is not None:
        lines.extend(
            [
                f"- Best epoch: `{best_record['epoch']}`",
                f"- Calibration accuracy: `{best_record['calibration']['accuracy']:.4f}`",
                f"- Calibration target mean accuracy: `{best_record['calibration']['target_mean_accuracy']:.4f}`",
                f"- Holdout accuracy: `{best_record['holdout']['accuracy']:.4f}`",
                f"- Holdout target mean accuracy: `{best_record['holdout']['target_mean_accuracy']:.4f}`",
            ]
        )
    (config.output_dir / "SAMPLE_EXERCISE_HEAD_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    append_log(log_path, "training_finished=true")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    train_sample_exercise_head(CONFIG)
