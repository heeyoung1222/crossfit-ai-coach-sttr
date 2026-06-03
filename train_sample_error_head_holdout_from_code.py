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

from experiment_config import PROJECT_ROOT
from sample_level_error_utils import (
    build_sample_error_features,
    classification_metrics,
    collect_logits_with_meta,
    create_split_loader,
    evaluate_aggregation_strategies,
    execution_phase_index,
)
from train_sample_error_head_from_code import (
    SampleErrorHead,
    class_weights,
    evaluate_head,
    make_head_loader,
    validation_score,
)


@dataclass(frozen=True)
class SampleErrorHoldoutConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "sample_error_head_holdout"
    proposal_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"

    seed: int = 42
    epochs: int = 200
    batch_size: int = 32
    head_batch_size: int = 128
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16
    holdout_ratio: float = 0.5

    hidden_dim: int = 96
    dropout: float = 0.4
    lr: float = 1.2e-3
    weight_decay: float = 1.5e-3
    label_smoothing: float = 0.05
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4


CONFIG = SampleErrorHoldoutConfig()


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
        row.update({f"calibration_{key}": value for key, value in record["calibration"].items()})
        row.update({f"holdout_{key}": value for key, value in record["holdout"].items()})
        rows.append(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stratified_validation_split(
    labels: np.ndarray,
    holdout_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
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


def subset_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    return classification_metrics(preds[indices], labels[indices], num_classes)


def train_holdout(config: SampleErrorHoldoutConfig = CONFIG) -> dict[str, Any]:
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
    calibration_idx, holdout_idx = stratified_validation_split(
        val_y,
        config.holdout_ratio,
        config.seed,
    )

    feature_mean = train_x.mean(axis=0, keepdims=True)
    feature_std = np.maximum(train_x.std(axis=0, keepdims=True), 1e-6)
    train_x_norm = ((train_x - feature_mean) / feature_std).astype(np.float32)
    val_x_norm = ((val_x - feature_mean) / feature_std).astype(np.float32)

    append_log(log_path, f"base_model_kind={model_kind}")
    append_log(log_path, f"train_samples={len(train_ids)} calibration_samples={len(calibration_idx)} holdout_samples={len(holdout_idx)}")

    baseline_val = evaluate_aggregation_strategies(
        val_logits,
        val_targets,
        val_sample_ids,
        exec_idx,
        num_error_classes,
    )
    append_log(
        log_path,
        "baseline_full_validation="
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
        patience=5,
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
        calibration_metrics = evaluate_head(
            model,
            val_x_norm[calibration_idx],
            val_y[calibration_idx],
            device,
            criterion,
            num_error_classes,
        )
        holdout_metrics = evaluate_head(
            model,
            val_x_norm[holdout_idx],
            val_y[holdout_idx],
            device,
            criterion,
            num_error_classes,
        )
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
            f"hold_acc={holdout_metrics['accuracy']:.4f} "
            f"hold_f1={holdout_metrics['macro_f1']:.4f} "
            f"score={score:.4f} lr={lr:.6f}",
        )

        checkpoint = {
            "model_name": "SampleLevelErrorHeadHoldout",
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "input_dim": int(train_x_norm.shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_error_classes": num_error_classes,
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
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "baseline_full_validation": baseline_val[0],
        "split": {
            "train_samples": int(len(train_ids)),
            "calibration_samples": int(len(calibration_idx)),
            "holdout_samples": int(len(holdout_idx)),
            "holdout_ratio": config.holdout_ratio,
            "stratified_by": "error_type",
        },
        "interpretation": {
            "calibration": "Used for early stopping and model selection.",
            "holdout": "Not used for early stopping; use this as the stricter sample-level check.",
            "caution": "This is still not a fully actor-disjoint test because the official AI Hub split contains actor overlap.",
        },
    }
    write_json(config.output_dir / "train_summary.json", summary)
    append_log(log_path, "training_finished=true")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    train_holdout(CONFIG)
