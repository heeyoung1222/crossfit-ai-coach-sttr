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

from crossfit_dataset import CrossFitWindowDataset
from experiment_config import PROJECT_ROOT
from press_specialist import (
    AIHUB_JOINT_NAMES,
    PUSH_JERK_CLASSES,
    PUSH_JERK_FEATURE_VERSION,
    PressSpecialistHead,
    extract_push_jerk_features,
)
from preprocessing_pipeline import PreprocessConfig
from sample_level_error_utils import classification_metrics, execution_phase_index


@dataclass(frozen=True)
class PushJerkSpecialistConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "push_jerk_specialist"

    seed: int = 42
    epochs: int = 140
    batch_size: int = 64
    head_batch_size: int = 128
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16

    hidden_dim: int = 80
    dropout: float = 0.42
    lr: float = 7e-4
    weight_decay: float = 1.8e-3
    label_smoothing: float = 0.05
    feature_noise_std: float = 0.015
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4


CONFIG = PushJerkSpecialistConfig()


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
        row.update({f"train_{key}": value for key, value in record["train"].items()})
        row.update({f"val_{key}": value for key, value in record["val"].items()})
        rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(counts.sum() / counts)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.6, 1.8)
    return torch.tensor(weights, dtype=torch.float32)


def collect_pair_features(
    split: str,
    config: PushJerkSpecialistConfig,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    dataset = CrossFitWindowDataset(
        split=split,
        config=PreprocessConfig(window_size=config.window_size, stride=config.stride),
        cache_size=16,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    phase_exec_idx = execution_phase_index(dataset.label_maps)
    pair_to_idx = {name: idx for idx, name in enumerate(PUSH_JERK_CLASSES)}

    features: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []
    skipped_not_execution = 0

    for batch in loader:
        motions = [str(value) for value in batch["motion"]]
        sample_id_batch = [str(value) for value in batch["sample_id"]]
        phase_labels = batch["phase_label"].detach().cpu().numpy()
        x_batch = batch["x"].detach().cpu().numpy()
        angle_batch = batch["angles"].detach().cpu().numpy()

        for item_idx, motion in enumerate(motions):
            if motion not in pair_to_idx:
                continue
            if int(phase_labels[item_idx]) != int(phase_exec_idx):
                skipped_not_execution += 1
                continue
            features.append(extract_push_jerk_features(x_batch[item_idx], angle_batch[item_idx], AIHUB_JOINT_NAMES))
            labels.append(pair_to_idx[motion])
            sample_ids.append(sample_id_batch[item_idx])

    if not features:
        raise RuntimeError(f"No push/jerk execution windows collected for split={split}")

    counts = {name: int(sum(label == idx for label in labels)) for name, idx in pair_to_idx.items()}
    counts["skipped_not_execution_windows"] = int(skipped_not_execution)
    return np.vstack(features).astype(np.float32), np.asarray(labels, dtype=np.int64), sample_ids, counts


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    weights: torch.Tensor,
    batch_size: int,
) -> DataLoader:
    sample_weights = weights[y].double()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False)


def confusion_matrix(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> list[list[int]]:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, pred in zip(targets, preds):
        matrix[int(target), int(pred)] += 1
    return matrix.tolist()


def evaluate_head(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x).float().to(device))
        loss = criterion(logits, torch.from_numpy(y).long().to(device))
        preds = logits.argmax(dim=1).detach().cpu().numpy()
    return {
        **classification_metrics(preds, y, num_classes),
        "loss": float(loss.detach().cpu()),
        "confusion_matrix": confusion_matrix(preds, y, num_classes),
    }


def validation_score(train_metrics: dict[str, Any], val_metrics: dict[str, Any]) -> float:
    gap = max(0.0, float(train_metrics["macro_f1"]) - float(val_metrics["macro_f1"]))
    return 0.45 * float(val_metrics["accuracy"]) + 0.55 * float(val_metrics["macro_f1"]) - 0.30 * gap


def train_push_jerk_specialist(config: PushJerkSpecialistConfig = CONFIG) -> dict[str, Any]:
    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    append_log(log_path, f"device={device}")
    append_log(log_path, f"classes={list(PUSH_JERK_CLASSES)}")
    append_log(log_path, f"feature_version={PUSH_JERK_FEATURE_VERSION}")

    train_x, train_y, train_ids, train_counts = collect_pair_features("Training", config)
    val_x, val_y, val_ids, val_counts = collect_pair_features("Validation", config)

    feature_mean = train_x.mean(axis=0, keepdims=True)
    feature_std = np.maximum(train_x.std(axis=0, keepdims=True), 1e-6)
    train_x_norm = ((train_x - feature_mean) / feature_std).astype(np.float32)
    val_x_norm = ((val_x - feature_mean) / feature_std).astype(np.float32)

    append_log(log_path, f"train_windows={len(train_y)} val_windows={len(val_y)} feature_dim={train_x.shape[1]}")
    append_log(log_path, f"train_counts={train_counts}")
    append_log(log_path, f"val_counts={val_counts}")

    weights = class_weights(train_y, len(PUSH_JERK_CLASSES))
    train_loader = make_loader(train_x_norm, train_y, weights, config.head_batch_size)
    model = PressSpecialistHead(
        input_dim=train_x_norm.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=len(PUSH_JERK_CLASSES),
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
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            noisy_x = batch_x
            if config.feature_noise_std > 0:
                noisy_x = noisy_x + torch.randn_like(noisy_x) * config.feature_noise_std
            logits = model(noisy_x.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_metrics = evaluate_head(model, train_x_norm, train_y, device, criterion, len(PUSH_JERK_CLASSES))
        val_metrics = evaluate_head(model, val_x_norm, val_y, device, criterion, len(PUSH_JERK_CLASSES))
        score = validation_score(train_metrics, val_metrics)
        scheduler.step(score)
        lr = float(optimizer.param_groups[0]["lr"])
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "score": score, "lr": lr}
        history.append(record)
        write_json(config.output_dir / "history.json", history)
        save_history_csv(config.output_dir / "history.csv", history)

        append_log(
            log_path,
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} "
            f"score={score:.4f} lr={lr:.6f}",
        )

        checkpoint = {
            "model_name": "PushJerkSpecialistHead",
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "input_dim": int(train_x_norm.shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_classes": len(PUSH_JERK_CLASSES),
            "class_names": list(PUSH_JERK_CLASSES),
            "feature_version": PUSH_JERK_FEATURE_VERSION,
            "feature_mean": feature_mean.astype(np.float32),
            "feature_std": feature_std.astype(np.float32),
            "train_counts": train_counts,
            "val_counts": val_counts,
            "train_sample_count": len(set(train_ids)),
            "val_sample_count": len(set(val_ids)),
            "epoch": epoch,
            "score": score,
            "val_metrics": val_metrics,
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
        "classes": list(PUSH_JERK_CLASSES),
        "feature_version": PUSH_JERK_FEATURE_VERSION,
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "interpretation": {
            "target": "푸쉬프레스와 저크프레스만 구분하는 이진 보조 모델",
            "why": "두 동작의 팔 동작은 유사하므로 손목 오버헤드 시점 전후의 무릎/고관절 재굽힘 패턴을 별도로 학습함",
            "webcam": "runs/push_jerk_specialist/best_model.pt가 있으면 프레스 전용 3-class 모델 뒤에서 푸쉬/저크만 한 번 더 보정함",
        },
    }
    write_json(config.output_dir / "train_summary.json", summary)
    lines = [
        "# Push-Jerk Specialist Model",
        "",
        "- Target: `푸쉬프레스`, `저크프레스`",
        f"- Feature version: `{PUSH_JERK_FEATURE_VERSION}`",
        f"- Train windows: `{len(train_y)}`",
        f"- Validation windows: `{len(val_y)}`",
        f"- Best score: `{best_score:.4f}`",
    ]
    if best_record is not None:
        lines.extend(
            [
                f"- Best epoch: `{best_record['epoch']}`",
                f"- Validation accuracy: `{best_record['val']['accuracy']:.4f}`",
                f"- Validation macro F1: `{best_record['val']['macro_f1']:.4f}`",
            ]
        )
    lines.append("")
    lines.append("This head is only used after the webcam pipeline already sees a press-like movement.")
    (config.output_dir / "PUSH_JERK_SPECIALIST_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    append_log(log_path, "training_finished=true")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    train_push_jerk_specialist(CONFIG)
