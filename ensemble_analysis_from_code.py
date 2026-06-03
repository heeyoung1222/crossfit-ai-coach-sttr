from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from crossfit_dataset import create_data_loaders
from evaluate_model import build_model, infer_model_kind
from experiment_config import DEFAULT_EXPERIMENT, PROJECT_ROOT
from preprocessing_pipeline import PreprocessConfig
from validation_analysis_from_code import confusion_matrix, macro_f1, write_matrix_csv


@dataclass(frozen=True)
class EnsembleConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "ensemble_analysis"
    checkpoints: tuple[Path, Path] = (
        PROJECT_ROOT / "runs" / "sttr_trainer_grade" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_group_aux" / "best_model.pt",
    )
    run_names: tuple[str, str] = ("sttr_trainer_grade", "sttr_group_aux")
    trainer_grade_weights: tuple[float, ...] = tuple(round(i / 10, 1) for i in range(0, 11))
    batch_size: int = 32
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16


CONFIG = EnsembleConfig()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def collect_logits(
    checkpoint_path: Path,
    val_loader,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kind = infer_model_kind(checkpoint, "auto")
    model = build_model(model_kind, checkpoint, val_loader).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits: dict[str, list[np.ndarray]] = {"exercise": [], "phase": [], "error": []}
    targets: dict[str, list[np.ndarray]] = {"exercise": [], "phase": [], "error": []}

    with torch.no_grad():
        for batch in val_loader:
            x = batch["x"].to(device)
            angles = batch["angles"].to(device)
            outputs = model(x, angles)
            for key, label_key in [
                ("exercise", "exercise_label"),
                ("phase", "phase_label"),
                ("error", "error_label"),
            ]:
                logits[key].append(outputs[key].detach().cpu().numpy())
                targets[key].append(batch[label_key].detach().cpu().numpy())

    return (
        {key: np.concatenate(value, axis=0) for key, value in logits.items()},
        {key: np.concatenate(value, axis=0) for key, value in targets.items()},
        model_kind,
    )


def evaluate_logits(
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    num_classes: dict[str, int],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for key in ["exercise", "phase", "error"]:
        preds = logits[key].argmax(axis=1)
        target = targets[key]
        report[key] = {
            "accuracy": float((preds == target).mean()),
            "macro_f1": macro_f1(target, preds, num_classes[key]),
        }
    report["selection_score"] = selection_score(report)
    return report


def selection_score(report: dict[str, Any]) -> float:
    return (
        0.20 * float(report["exercise"]["accuracy"])
        + 0.10 * float(report["phase"]["accuracy"])
        + 0.30 * float(report["error"]["accuracy"])
        + 0.40 * float(report["error"]["macro_f1"])
    )


def combine_logits(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    first_weight: float,
) -> dict[str, np.ndarray]:
    second_weight = 1.0 - first_weight
    return {
        key: first_weight * first[key] + second_weight * second[key]
        for key in ["exercise", "phase", "error"]
    }


def save_best_confusion(
    output_dir: Path,
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    val_loader,
) -> None:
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

    for key in ["exercise", "phase", "error"]:
        preds = logits[key].argmax(axis=1)
        matrix = confusion_matrix(targets[key], preds, num_classes[key])
        write_matrix_csv(output_dir / f"{key}_confusion_matrix.csv", matrix, class_info[key])


def save_error_per_class(
    output_dir: Path,
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    labels: list[str],
) -> None:
    preds = logits["error"].argmax(axis=1)
    matrix = confusion_matrix(targets["error"], preds, len(labels))
    results = []
    for idx, label in enumerate(labels):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        results.append(
            {
                "class_index": idx,
                "error_type": label,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    csv_path = output_dir / "error_per_class_metrics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    (output_dir / "error_per_class_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main(config: EnsembleConfig = CONFIG) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)
    _, val_loader = create_data_loaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        config=preprocess_config,
        train_max_samples=1,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    first_logits, first_targets, first_kind = collect_logits(config.checkpoints[0], val_loader, device)
    second_logits, second_targets, second_kind = collect_logits(config.checkpoints[1], val_loader, device)

    for key in ["exercise", "phase", "error"]:
        if not np.array_equal(first_targets[key], second_targets[key]):
            raise ValueError(f"Target mismatch for {key}")

    targets = first_targets
    num_classes = {
        "exercise": val_loader.dataset.num_exercise_classes,
        "phase": val_loader.dataset.num_phase_classes,
        "error": val_loader.dataset.num_error_classes,
    }
    labels = [val_loader.dataset.label_maps["idx_to_error_class"][str(i)] for i in range(num_classes["error"])]

    results = []
    best_report: dict[str, Any] | None = None
    best_logits: dict[str, np.ndarray] | None = None
    for weight in config.trainer_grade_weights:
        combined = combine_logits(first_logits, second_logits, weight)
        report = evaluate_logits(combined, targets, num_classes)
        report.update(
            {
                "trainer_grade_weight": weight,
                "group_aux_weight": round(1.0 - weight, 4),
                "checkpoint_1": str(config.checkpoints[0]),
                "checkpoint_2": str(config.checkpoints[1]),
            }
        )
        results.append(report)
        if best_report is None or report["selection_score"] > best_report["selection_score"]:
            best_report = report
            best_logits = combined

    assert best_report is not None and best_logits is not None
    summary = {
        "device": str(device),
        "model_kinds": {
            config.run_names[0]: first_kind,
            config.run_names[1]: second_kind,
        },
        "config": asdict(config),
        "best": best_report,
        "all_results": sorted(results, key=lambda item: float(item["selection_score"]), reverse=True),
    }
    (config.output_dir / "ensemble_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    save_best_confusion(config.output_dir, best_logits, targets, val_loader)
    save_error_per_class(config.output_dir, best_logits, targets, labels)

    lines = [
        "# Ensemble Analysis Report",
        "",
        f"- Best trainer-grade weight: `{best_report['trainer_grade_weight']}`",
        f"- Best group-aux weight: `{best_report['group_aux_weight']}`",
        f"- Selection score: `{best_report['selection_score']:.4f}`",
        f"- Exercise accuracy: `{best_report['exercise']['accuracy']:.4f}`",
        f"- Phase accuracy: `{best_report['phase']['accuracy']:.4f}`",
        f"- Error accuracy: `{best_report['error']['accuracy']:.4f}`",
        f"- Error macro F1: `{best_report['error']['macro_f1']:.4f}`",
    ]
    (config.output_dir / "ENSEMBLE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {config.output_dir}")


if __name__ == "__main__":
    main()
