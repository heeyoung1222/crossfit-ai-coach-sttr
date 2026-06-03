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

from experiment_config import PROJECT_ROOT
from sample_level_error_utils import (
    build_sample_error_features,
    classification_metrics,
    collect_logits_with_meta,
    create_split_loader,
    evaluate_aggregation_strategies,
    execution_phase_index,
)


@dataclass(frozen=True)
class SampleErrorHeadConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "sample_error_head"
    proposal_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"

    seed: int = 42
    epochs: int = 250
    batch_size: int = 32
    head_batch_size: int = 128
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16

    hidden_dim: int = 96
    dropout: float = 0.35
    lr: float = 1.5e-3
    weight_decay: float = 1e-3
    label_smoothing: float = 0.04
    early_stopping_patience: int = 25
    early_stopping_min_delta: float = 1e-4


CONFIG = SampleErrorHeadConfig()


class SampleErrorHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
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
    weights = np.clip(weights, 0.35, 3.0)
    return torch.tensor(weights, dtype=torch.float32)


def make_head_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    class_weight_tensor: torch.Tensor,
) -> DataLoader:
    sample_weights = class_weight_tensor[y].double()
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False)


def evaluate_head(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x).float().to(device))
        loss = criterion(logits, torch.from_numpy(y).long().to(device))
        preds = logits.argmax(dim=1).detach().cpu().numpy()
    metrics = classification_metrics(preds, y, num_classes)
    return {"loss": float(loss.detach().cpu()), **metrics}


def validation_score(train_metrics: dict[str, float], val_metrics: dict[str, float]) -> float:
    gap = max(0.0, train_metrics["macro_f1"] - val_metrics["macro_f1"])
    return 0.45 * val_metrics["accuracy"] + 0.55 * val_metrics["macro_f1"] - 0.20 * gap


def train_sample_error_head(config: SampleErrorHeadConfig = CONFIG) -> dict[str, Any]:
    if not config.proposal_checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {config.proposal_checkpoint}")
    set_seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = create_split_loader(
        "Training",
        config.batch_size,
        config.num_workers,
        config.window_size,
        config.stride,
    )
    val_loader = create_split_loader(
        "Validation",
        config.batch_size,
        config.num_workers,
        config.window_size,
        config.stride,
    )
    exec_idx = execution_phase_index(val_loader.dataset.label_maps)
    num_error_classes = val_loader.dataset.num_error_classes

    append_log(log_path, f"device={device}")
    append_log(log_path, f"proposal_checkpoint={config.proposal_checkpoint}")
    append_log(log_path, f"train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)}")

    train_logits, train_targets, train_sample_ids, model_kind = collect_logits_with_meta(
        config.proposal_checkpoint,
        train_loader,
        device,
    )
    val_logits, val_targets, val_sample_ids, _ = collect_logits_with_meta(
        config.proposal_checkpoint,
        val_loader,
        device,
    )
    append_log(log_path, f"base_model_kind={model_kind}")

    train_x, train_y, train_ids = build_sample_error_features(
        train_logits,
        train_targets,
        train_sample_ids,
        exec_idx,
    )
    val_x, val_y, val_ids = build_sample_error_features(
        val_logits,
        val_targets,
        val_sample_ids,
        exec_idx,
    )
    feature_mean = train_x.mean(axis=0, keepdims=True)
    feature_std = train_x.std(axis=0, keepdims=True)
    feature_std = np.maximum(feature_std, 1e-6)
    train_x_norm = ((train_x - feature_mean) / feature_std).astype(np.float32)
    val_x_norm = ((val_x - feature_mean) / feature_std).astype(np.float32)

    append_log(log_path, f"train_samples={len(train_ids)} val_samples={len(val_ids)} feature_dim={train_x.shape[1]}")

    baseline_train = evaluate_aggregation_strategies(
        train_logits,
        train_targets,
        train_sample_ids,
        exec_idx,
        num_error_classes,
    )
    baseline_val = evaluate_aggregation_strategies(
        val_logits,
        val_targets,
        val_sample_ids,
        exec_idx,
        num_error_classes,
    )
    append_log(
        log_path,
        "best_baseline_val="
        f"{baseline_val[0]['strategy']}/{baseline_val[0]['pooling_space']} "
        f"acc={baseline_val[0]['accuracy']:.4f} f1={baseline_val[0]['macro_f1']:.4f}",
    )

    weights = class_weights(train_y, num_error_classes)
    head_loader = make_head_loader(train_x_norm, train_y, config.head_batch_size, weights)
    model = SampleErrorHead(
        input_dim=train_x_norm.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=num_error_classes,
        dropout=config.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=config.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=6,
        min_lr=1e-5,
    )

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_record: dict[str, Any] | None = None
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch_x, batch_y in head_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_metrics = evaluate_head(model, train_x_norm, train_y, device, criterion, num_error_classes)
        val_metrics = evaluate_head(model, val_x_norm, val_y, device, criterion, num_error_classes)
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
            "model_name": "SampleLevelErrorHead",
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "input_dim": int(train_x_norm.shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_error_classes": num_error_classes,
            "feature_mean": feature_mean.astype(np.float32),
            "feature_std": feature_std.astype(np.float32),
            "phase_execution_index": exec_idx,
            "base_checkpoint": str(config.proposal_checkpoint),
            "baseline_train": baseline_train,
            "baseline_val": baseline_val,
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
        "base_model_kind": model_kind,
        "base_checkpoint": str(config.proposal_checkpoint),
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "best_baseline_validation": baseline_val[0],
        "interpretation": {
            "baseline": "Best non-parametric sample-level aggregation on Validation.",
            "sample_error_head": "A lightweight sample-level classifier trained from proposal ST-TR window logits.",
            "selection_rule": "Use the sample error head only if its validation macro F1 is higher than the baseline aggregation.",
        },
    }
    write_json(config.output_dir / "train_summary.json", summary)
    lines = [
        "# Sample-Level Error Head",
        "",
        f"- Base checkpoint: `{config.proposal_checkpoint}`",
        f"- Best baseline validation accuracy: `{baseline_val[0]['accuracy']:.4f}`",
        f"- Best baseline validation macro F1: `{baseline_val[0]['macro_f1']:.4f}`",
        f"- Best head score: `{best_score:.4f}`",
    ]
    if best_record is not None:
        lines.extend(
            [
                f"- Best head epoch: `{best_record['epoch']}`",
                f"- Best head validation accuracy: `{best_record['val']['accuracy']:.4f}`",
                f"- Best head validation macro F1: `{best_record['val']['macro_f1']:.4f}`",
            ]
        )
    lines.extend(
        [
            "",
            "Use this head only when it beats the robust aggregation baseline.",
            "Otherwise keep the proposal ST-TR sample-level aggregation for the webcam coach.",
        ]
    )
    (config.output_dir / "SAMPLE_ERROR_HEAD_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    append_log(log_path, "training_finished=true")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    train_sample_error_head(CONFIG)
