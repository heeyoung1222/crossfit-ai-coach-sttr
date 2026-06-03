from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from crossfit_dataset import create_data_loaders
from experiment_config import DEFAULT_EXPERIMENT, PROJECT_ROOT
from evaluate_model import build_model, infer_model_kind
from preprocessing_pipeline import PreprocessConfig


# VS Code에서 이 파일을 실행하면 best_model.pt를 Validation set으로 분석함.
CHECKPOINT_PATH = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "sttr" / "validation_analysis"
CONFIG = DEFAULT_EXPERIMENT


def confusion_matrix(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, pred in zip(targets, preds):
        matrix[int(target), int(pred)] += 1
    return matrix


def macro_f1(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> float:
    f1_values: list[float] = []
    for cls in range(num_classes):
        tp = int(((preds == cls) & (targets == cls)).sum())
        fp = int(((preds == cls) & (targets != cls)).sum())
        fn = int(((preds != cls) & (targets == cls)).sum())
        if tp == 0 and fp == 0 and fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1_values.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(sum(f1_values) / max(len(f1_values), 1))


def write_matrix_csv(path: Path, matrix: np.ndarray, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target\\pred", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row.tolist()])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)

    preprocess_config = PreprocessConfig(window_size=CONFIG.window_size, stride=CONFIG.stride)
    _, val_loader = create_data_loaders(
        batch_size=CONFIG.batch_size,
        num_workers=CONFIG.num_workers,
        config=preprocess_config,
    )
    model_kind = infer_model_kind(checkpoint, "auto")
    model = build_model(model_kind, checkpoint, val_loader).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_targets: dict[str, list[int]] = {"exercise": [], "phase": [], "error": []}
    all_preds: dict[str, list[int]] = {"exercise": [], "phase": [], "error": []}
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    batches = 0

    with torch.no_grad():
        for batch in val_loader:
            x = batch["x"].to(device)
            angles = batch["angles"].to(device)
            outputs = model(x, angles)
            loss = (
                criterion(outputs["exercise"], batch["exercise_label"].to(device))
                + criterion(outputs["phase"], batch["phase_label"].to(device))
                + criterion(outputs["error"], batch["error_label"].to(device))
            )
            total_loss += float(loss.cpu())
            batches += 1

            for key, label_key in [
                ("exercise", "exercise_label"),
                ("phase", "phase_label"),
                ("error", "error_label"),
            ]:
                all_preds[key].extend(outputs[key].argmax(dim=1).cpu().numpy().tolist())
                all_targets[key].extend(batch[label_key].cpu().numpy().tolist())

    label_maps = val_loader.dataset.label_maps
    class_info = {
        "exercise": [label_maps["idx_to_exercise_class"][str(i)] for i in range(val_loader.dataset.num_exercise_classes)],
        "phase": [label_maps["idx_to_phase_class"][str(i)] for i in range(val_loader.dataset.num_phase_classes)],
        "error": [label_maps["idx_to_error_class"][str(i)] for i in range(val_loader.dataset.num_error_classes)],
    }
    num_classes = {
        "exercise": val_loader.dataset.num_exercise_classes,
        "phase": val_loader.dataset.num_phase_classes,
        "error": val_loader.dataset.num_error_classes,
    }

    report: dict[str, Any] = {
        "checkpoint": str(CHECKPOINT_PATH),
        "device": str(device),
        "val_loss": total_loss / max(batches, 1),
        "num_val_windows": len(val_loader.dataset),
    }

    for key in ["exercise", "phase", "error"]:
        targets = np.asarray(all_targets[key])
        preds = np.asarray(all_preds[key])
        matrix = confusion_matrix(targets, preds, num_classes[key])
        acc = float((targets == preds).mean())
        f1 = macro_f1(targets, preds, num_classes[key])
        report[key] = {"accuracy": acc, "macro_f1": f1}
        write_matrix_csv(OUTPUT_DIR / f"{key}_confusion_matrix.csv", matrix, class_info[key])

    (OUTPUT_DIR / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
