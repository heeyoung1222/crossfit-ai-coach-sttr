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

from exercise_expert import SampleExerciseHead, build_sample_exercise_features
from experiment_config import PROJECT_ROOT
from sample_level_error_utils import collect_logits_with_meta, create_split_loader, execution_phase_index, classification_metrics


PUSH_JERK_CLASSES = ("푸쉬프레스", "저크프레스")


@dataclass(frozen=True)
class PushJerkSampleHeadConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "push_jerk_sample_head"
    proposal_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"

    seed: int = 42
    epochs: int = 160
    batch_size: int = 32
    head_batch_size: int = 64
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16
    holdout_ratio: float = 0.5

    hidden_dim: int = 64
    dropout: float = 0.45
    lr: float = 7e-4
    weight_decay: float = 2.0e-3
    label_smoothing: float = 0.06
    feature_noise_std: float = 0.02
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 1e-4


CONFIG = PushJerkSampleHeadConfig()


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


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(counts.sum() / counts)
    weights = weights / weights.mean()
    return torch.tensor(np.clip(weights, 0.7, 1.5), dtype=torch.float32)


def filter_push_jerk(
    x: np.ndarray,
    y: np.ndarray,
    ids: list[str],
    class_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    pair_to_binary = {class_to_idx[name]: binary_idx for binary_idx, name in enumerate(PUSH_JERK_CLASSES)}
    keep = np.asarray([int(label) in pair_to_binary for label in y], dtype=bool)
    filtered_x = x[keep]
    filtered_y = np.asarray([pair_to_binary[int(label)] for label in y[keep]], dtype=np.int64)
    filtered_ids = [sample_id for sample_id, flag in zip(ids, keep.tolist()) if flag]
    counts = {name: int((filtered_y == idx).sum()) for idx, name in enumerate(PUSH_JERK_CLASSES)}
    if filtered_x.size == 0:
        raise RuntimeError("No push/jerk samples found.")
    return filtered_x, filtered_y, filtered_ids, counts


def make_loader(x: np.ndarray, y: np.ndarray, weights: torch.Tensor, batch_size: int) -> DataLoader:
    sample_weights = weights[y].double()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).long())
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=False)


def per_class_counts(preds: np.ndarray, targets: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(PUSH_JERK_CLASSES):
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


def evaluate_head(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    criterion: nn.Module,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x).float().to(device))
        loss = criterion(logits, torch.from_numpy(y).long().to(device))
        preds = logits.argmax(dim=1).detach().cpu().numpy()
    return {
        "loss": float(loss.detach().cpu()),
        **classification_metrics(preds, y, len(PUSH_JERK_CLASSES)),
        "per_class": per_class_counts(preds, y),
    }


def min_class_accuracy(metrics: dict[str, Any]) -> float:
    rows = metrics.get("per_class", [])
    values = [float(row["accuracy"]) for row in rows if int(row.get("total", 0)) > 0]
    return float(min(values)) if values else 0.0


def validation_score(train_metrics: dict[str, Any], calibration_metrics: dict[str, Any]) -> float:
    macro_gap = max(0.0, float(train_metrics["macro_f1"]) - float(calibration_metrics["macro_f1"]))
    min_gap = max(0.0, min_class_accuracy(train_metrics) - min_class_accuracy(calibration_metrics))
    return (
        0.35 * float(calibration_metrics["accuracy"])
        + 0.40 * float(calibration_metrics["macro_f1"])
        + 0.25 * min_class_accuracy(calibration_metrics)
        - 0.25 * macro_gap
        - 0.35 * min_gap
    )


def train_push_jerk_sample_head(config: PushJerkSampleHeadConfig = CONFIG) -> dict[str, Any]:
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
    append_log(log_path, f"classes={list(PUSH_JERK_CLASSES)}")

    train_logits, train_targets, train_sample_ids, model_kind = collect_logits_with_meta(config.proposal_checkpoint, train_loader, device)
    val_logits, val_targets, val_sample_ids, _ = collect_logits_with_meta(config.proposal_checkpoint, val_loader, device)
    train_x_all, train_y_all, train_ids_all = build_sample_exercise_features(train_logits, train_targets, train_sample_ids, exec_idx)
    val_x_all, val_y_all, val_ids_all = build_sample_exercise_features(val_logits, val_targets, val_sample_ids, exec_idx)

    train_x, train_y, train_ids, train_counts = filter_push_jerk(train_x_all, train_y_all, train_ids_all, class_names)
    val_x, val_y, val_ids, val_counts = filter_push_jerk(val_x_all, val_y_all, val_ids_all, class_names)
    calibration_idx, holdout_idx = stratified_split(val_y, config.holdout_ratio, config.seed)

    feature_mean = train_x.mean(axis=0, keepdims=True)
    feature_std = np.maximum(train_x.std(axis=0, keepdims=True), 1e-6)
    train_x_norm = ((train_x - feature_mean) / feature_std).astype(np.float32)
    val_x_norm = ((val_x - feature_mean) / feature_std).astype(np.float32)

    append_log(log_path, f"base_model_kind={model_kind}")
    append_log(log_path, f"train_samples={len(train_y)} calibration_samples={len(calibration_idx)} holdout_samples={len(holdout_idx)} feature_dim={train_x.shape[1]}")
    append_log(log_path, f"train_counts={train_counts}")
    append_log(log_path, f"val_counts={val_counts}")

    weights = class_weights(train_y, len(PUSH_JERK_CLASSES))
    train_head_loader = make_loader(train_x_norm, train_y, weights, config.head_batch_size)
    model = SampleExerciseHead(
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
        for batch_x, batch_y in train_head_loader:
            optimizer.zero_grad(set_to_none=True)
            noisy_x = batch_x
            if config.feature_noise_std > 0:
                noisy_x = noisy_x + torch.randn_like(noisy_x) * config.feature_noise_std
            logits = model(noisy_x.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        train_metrics = evaluate_head(model, train_x_norm, train_y, device, criterion)
        calibration_metrics = evaluate_head(model, val_x_norm[calibration_idx], val_y[calibration_idx], device, criterion)
        holdout_metrics = evaluate_head(model, val_x_norm[holdout_idx], val_y[holdout_idx], device, criterion)
        score = validation_score(train_metrics, calibration_metrics)
        scheduler.step(score)
        lr = float(optimizer.param_groups[0]["lr"])

        record = {"epoch": epoch, "train": train_metrics, "calibration": calibration_metrics, "holdout": holdout_metrics, "score": score, "lr": lr}
        history.append(record)
        write_json(config.output_dir / "history.json", history)
        save_history_csv(config.output_dir / "history.csv", history)
        append_log(
            log_path,
            f"epoch={epoch} "
            f"cal_acc={calibration_metrics['accuracy']:.4f} "
            f"cal_f1={calibration_metrics['macro_f1']:.4f} "
            f"cal_min={min_class_accuracy(calibration_metrics):.4f} "
            f"hold_acc={holdout_metrics['accuracy']:.4f} "
            f"hold_f1={holdout_metrics['macro_f1']:.4f} "
            f"hold_min={min_class_accuracy(holdout_metrics):.4f} "
            f"score={score:.4f} lr={lr:.6f}",
        )

        checkpoint = {
            "model_name": "PushJerkSampleHead",
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "input_dim": int(train_x_norm.shape[1]),
            "hidden_dim": config.hidden_dim,
            "num_classes": len(PUSH_JERK_CLASSES),
            "class_names": list(PUSH_JERK_CLASSES),
            "feature_mean": feature_mean.astype(np.float32),
            "feature_std": feature_std.astype(np.float32),
            "phase_execution_index": exec_idx,
            "base_checkpoint": str(config.proposal_checkpoint),
            "train_counts": train_counts,
            "val_counts": val_counts,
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
        "classes": list(PUSH_JERK_CLASSES),
        "best_score": best_score,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
        "overfitting_check": (
            {
                "train_macro_f1": float(best_record["train"]["macro_f1"]),
                "calibration_macro_f1": float(best_record["calibration"]["macro_f1"]),
                "holdout_macro_f1": float(best_record["holdout"]["macro_f1"]),
                "train_min_class_accuracy": min_class_accuracy(best_record["train"]),
                "calibration_min_class_accuracy": min_class_accuracy(best_record["calibration"]),
                "holdout_min_class_accuracy": min_class_accuracy(best_record["holdout"]),
                "macro_f1_gap_train_to_calibration": max(
                    0.0,
                    float(best_record["train"]["macro_f1"]) - float(best_record["calibration"]["macro_f1"]),
                ),
                "min_class_gap_train_to_calibration": max(
                    0.0,
                    min_class_accuracy(best_record["train"]) - min_class_accuracy(best_record["calibration"]),
                ),
                "judgement": (
                    "과적합 징후 작음"
                    if max(
                        0.0,
                        float(best_record["train"]["macro_f1"]) - float(best_record["calibration"]["macro_f1"]),
                    )
                    < 0.08
                    else "과적합 가능성 점검 필요"
                ),
            }
            if best_record is not None
            else None
        ),
        "split": {
            "train_samples": int(len(train_y)),
            "calibration_samples": int(len(calibration_idx)),
            "holdout_samples": int(len(holdout_idx)),
            "holdout_ratio": config.holdout_ratio,
            "stratified_by": "push_jerk_class",
        },
        "interpretation": {
            "goal": "푸쉬프레스와 저크프레스만 sample/history-level에서 재판정",
            "overfitting_control": "calibration으로 early stopping, holdout은 모델 선택에 사용하지 않음",
            "caution": "Validation의 푸쉬/저크 sample 수가 작아 holdout 수치 변동 가능성이 있음",
        },
    }
    write_json(config.output_dir / "train_summary.json", summary)
    lines = [
        "# Push-Jerk Sample Head",
        "",
        f"- Base checkpoint: `{config.proposal_checkpoint}`",
        f"- Classes: `{', '.join(PUSH_JERK_CLASSES)}`",
        f"- Best score: `{best_score:.4f}`",
    ]
    if best_record is not None:
        lines.extend(
            [
                f"- Best epoch: `{best_record['epoch']}`",
                f"- Calibration accuracy: `{best_record['calibration']['accuracy']:.4f}`",
                f"- Calibration min-class accuracy: `{min_class_accuracy(best_record['calibration']):.4f}`",
                f"- Holdout accuracy: `{best_record['holdout']['accuracy']:.4f}`",
                f"- Holdout min-class accuracy: `{min_class_accuracy(best_record['holdout']):.4f}`",
            ]
        )
    (config.output_dir / "PUSH_JERK_SAMPLE_HEAD_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    append_log(log_path, "training_finished=true")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    train_push_jerk_sample_head(CONFIG)
