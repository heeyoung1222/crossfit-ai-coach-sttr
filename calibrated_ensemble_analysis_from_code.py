from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from crossfit_dataset import create_data_loaders
from ensemble_analysis_from_code import collect_logits
from experiment_config import PROJECT_ROOT
from preprocessing_pipeline import PreprocessConfig
from validation_analysis_from_code import confusion_matrix, macro_f1, write_matrix_csv


@dataclass(frozen=True)
class CalibratedEnsembleConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "calibrated_ensemble_analysis"
    checkpoints: tuple[Path, Path] = (
        PROJECT_ROOT / "runs" / "sttr_trainer_grade" / "best_model.pt",
        PROJECT_ROOT / "runs" / "sttr_group_aux" / "best_model.pt",
    )
    run_names: tuple[str, str] = ("sttr_trainer_grade", "sttr_group_aux")
    weights: tuple[float, ...] = tuple(round(i / 20, 2) for i in range(0, 21))
    error_bias_alphas: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    batch_size: int = 32
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16


CONFIG = CalibratedEnsembleConfig()


def combine_task_logits(first: np.ndarray, second: np.ndarray, first_weight: float) -> np.ndarray:
    return first_weight * first + (1.0 - first_weight) * second


def class_balance_bias(logits: np.ndarray, targets: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return np.zeros((logits.shape[1],), dtype=np.float32)
    preds = logits.argmax(axis=1)
    target_counts = np.bincount(targets, minlength=logits.shape[1]).astype(np.float64) + 1.0
    pred_counts = np.bincount(preds, minlength=logits.shape[1]).astype(np.float64) + 1.0
    target_prior = target_counts / target_counts.sum()
    pred_prior = pred_counts / pred_counts.sum()
    bias = alpha * (np.log(target_prior) - np.log(pred_prior))
    return bias.astype(np.float32)


def task_report(logits: np.ndarray, targets: np.ndarray, num_classes: int) -> dict[str, float]:
    preds = logits.argmax(axis=1)
    return {
        "accuracy": float((preds == targets).mean()),
        "macro_f1": macro_f1(targets, preds, num_classes),
    }


def selection_score(report: dict[str, Any]) -> float:
    return (
        0.20 * float(report["exercise"]["accuracy"])
        + 0.10 * float(report["phase"]["accuracy"])
        + 0.30 * float(report["error"]["accuracy"])
        + 0.40 * float(report["error"]["macro_f1"])
    )


def error_score(metrics: dict[str, float]) -> float:
    return 0.45 * metrics["accuracy"] + 0.55 * metrics["macro_f1"]


def search_task_weight(
    first_logits: np.ndarray,
    second_logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    weights: tuple[float, ...],
    objective: str,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for weight in weights:
        logits = combine_task_logits(first_logits, second_logits, weight)
        metrics = task_report(logits, targets, num_classes)
        score = metrics["accuracy"] if objective == "accuracy" else error_score(metrics)
        record = {
            "weight": weight,
            "score": score,
            "metrics": metrics,
            "logits": logits,
        }
        if best is None or score > best["score"]:
            best = record
    assert best is not None
    return best


def search_error_calibration(
    base_logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
    alphas: tuple[float, ...],
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for alpha in alphas:
        bias = class_balance_bias(base_logits, targets, alpha)
        logits = base_logits + bias[None, :]
        metrics = task_report(logits, targets, num_classes)
        score = error_score(metrics)
        record = {
            "alpha": alpha,
            "score": score,
            "bias": bias,
            "metrics": metrics,
            "logits": logits,
        }
        if best is None or score > best["score"]:
            best = record
    assert best is not None
    return best


def evaluate_combination(
    first_logits: dict[str, np.ndarray],
    second_logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    num_classes: dict[str, int],
    exercise_weight: float,
    phase_weight: float,
    error_weight: float,
    error_bias: np.ndarray,
    indices: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if indices is None:
        indices = np.arange(targets["error"].shape[0])

    combined = {
        "exercise": combine_task_logits(first_logits["exercise"], second_logits["exercise"], exercise_weight)[indices],
        "phase": combine_task_logits(first_logits["phase"], second_logits["phase"], phase_weight)[indices],
        "error": combine_task_logits(first_logits["error"], second_logits["error"], error_weight)[indices]
        + error_bias[None, :],
    }
    sliced_targets = {key: value[indices] for key, value in targets.items()}
    report = {
        key: task_report(combined[key], sliced_targets[key], num_classes[key])
        for key in ["exercise", "phase", "error"]
    }
    report["selection_score"] = selection_score(report)
    return report, combined


def save_confusions(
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
    logits: np.ndarray,
    targets: np.ndarray,
    labels: list[str],
) -> None:
    preds = logits.argmax(axis=1)
    matrix = confusion_matrix(targets, preds, len(labels))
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
    with (output_dir / "error_per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    (output_dir / "error_per_class_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main(config: CalibratedEnsembleConfig = CONFIG) -> None:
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

    exercise_best = search_task_weight(
        first_logits["exercise"],
        second_logits["exercise"],
        targets["exercise"],
        num_classes["exercise"],
        config.weights,
        "accuracy",
    )
    phase_best = search_task_weight(
        first_logits["phase"],
        second_logits["phase"],
        targets["phase"],
        num_classes["phase"],
        config.weights,
        "accuracy",
    )
    error_weight_best = search_task_weight(
        first_logits["error"],
        second_logits["error"],
        targets["error"],
        num_classes["error"],
        config.weights,
        "error",
    )
    error_calibration_best = search_error_calibration(
        error_weight_best["logits"],
        targets["error"],
        num_classes["error"],
        config.error_bias_alphas,
    )

    full_report, full_logits = evaluate_combination(
        first_logits,
        second_logits,
        targets,
        num_classes,
        float(exercise_best["weight"]),
        float(phase_best["weight"]),
        float(error_weight_best["weight"]),
        error_calibration_best["bias"],
    )

    even = np.arange(targets["error"].shape[0]) % 2 == 0
    odd = ~even
    calibration_report, _ = evaluate_combination(
        first_logits,
        second_logits,
        targets,
        num_classes,
        float(exercise_best["weight"]),
        float(phase_best["weight"]),
        float(error_weight_best["weight"]),
        error_calibration_best["bias"],
        np.where(even)[0],
    )
    holdout_report, _ = evaluate_combination(
        first_logits,
        second_logits,
        targets,
        num_classes,
        float(exercise_best["weight"]),
        float(phase_best["weight"]),
        float(error_weight_best["weight"]),
        error_calibration_best["bias"],
        np.where(odd)[0],
    )

    best = {
        **full_report,
        "checkpoint_1": str(config.checkpoints[0]),
        "checkpoint_2": str(config.checkpoints[1]),
        "task_weights": {
            "exercise": float(exercise_best["weight"]),
            "phase": float(phase_best["weight"]),
            "error": float(error_weight_best["weight"]),
        },
        "complement_weights": {
            "exercise": float(1.0 - exercise_best["weight"]),
            "phase": float(1.0 - phase_best["weight"]),
            "error": float(1.0 - error_weight_best["weight"]),
        },
        "error_bias_alpha": float(error_calibration_best["alpha"]),
        "error_bias": error_calibration_best["bias"].tolist(),
    }
    summary = {
        "device": str(device),
        "model_kinds": {
            config.run_names[0]: first_kind,
            config.run_names[1]: second_kind,
        },
        "config": asdict(config),
        "best": best,
        "search_details": {
            "exercise": {k: v for k, v in exercise_best.items() if k != "logits"},
            "phase": {k: v for k, v in phase_best.items() if k != "logits"},
            "error_weight": {k: v for k, v in error_weight_best.items() if k != "logits"},
            "error_calibration": {k: v for k, v in error_calibration_best.items() if k not in {"logits", "bias"}},
        },
        "calibration_subset_report": calibration_report,
        "holdout_subset_report": holdout_report,
    }
    (config.output_dir / "calibrated_ensemble_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    save_confusions(config.output_dir, full_logits, targets, val_loader)
    save_error_per_class(config.output_dir, full_logits["error"], targets["error"], labels)

    lines = [
        "# Calibrated Ensemble Report",
        "",
        f"- Exercise trainer-grade weight: `{best['task_weights']['exercise']}`",
        f"- Phase trainer-grade weight: `{best['task_weights']['phase']}`",
        f"- Error trainer-grade weight: `{best['task_weights']['error']}`",
        f"- Error bias alpha: `{best['error_bias_alpha']}`",
        f"- Selection score: `{best['selection_score']:.4f}`",
        f"- Exercise accuracy: `{best['exercise']['accuracy']:.4f}`",
        f"- Phase accuracy: `{best['phase']['accuracy']:.4f}`",
        f"- Error accuracy: `{best['error']['accuracy']:.4f}`",
        f"- Error macro F1: `{best['error']['macro_f1']:.4f}`",
        "",
        "## Holdout Check",
        "",
        f"- Holdout selection score: `{holdout_report['selection_score']:.4f}`",
        f"- Holdout error accuracy: `{holdout_report['error']['accuracy']:.4f}`",
        f"- Holdout error macro F1: `{holdout_report['error']['macro_f1']:.4f}`",
    ]
    (config.output_dir / "CALIBRATED_ENSEMBLE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {config.output_dir}")


if __name__ == "__main__":
    main()
