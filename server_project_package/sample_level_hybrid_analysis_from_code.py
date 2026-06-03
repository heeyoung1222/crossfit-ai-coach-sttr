from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from crossfit_dataset import create_data_loaders
from evaluate_model import build_model, infer_model_kind
from experiment_config import PROJECT_ROOT
from preprocessing_pipeline import PreprocessConfig
from validation_analysis_from_code import macro_f1


@dataclass(frozen=True)
class SampleLevelHybridConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "sample_level_hybrid_analysis"
    proposal_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"
    trainer_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr_trainer_grade" / "best_model.pt"
    group_aux_checkpoint: Path = PROJECT_ROOT / "runs" / "sttr_group_aux" / "best_model.pt"
    calibrated_ensemble_report: Path = (
        PROJECT_ROOT / "runs" / "calibrated_ensemble_analysis" / "calibrated_ensemble_report.json"
    )
    task_hybrid_report: Path = PROJECT_ROOT / "runs" / "task_hybrid_analysis" / "task_hybrid_report.json"
    batch_size: int = 32
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16


CONFIG = SampleLevelHybridConfig()


def collect_logits_with_meta(
    checkpoint_path: Path,
    val_loader,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kind = infer_model_kind(checkpoint, "auto")
    model = build_model(model_kind, checkpoint, val_loader).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits: dict[str, list[np.ndarray]] = {"exercise": [], "phase": [], "error": []}
    targets: dict[str, list[np.ndarray]] = {"exercise": [], "phase": [], "error": []}
    sample_ids: list[str] = []

    with torch.no_grad():
        for batch in val_loader:
            outputs = model(batch["x"].to(device), batch["angles"].to(device))
            for key, label_key in [
                ("exercise", "exercise_label"),
                ("phase", "phase_label"),
                ("error", "error_label"),
            ]:
                logits[key].append(outputs[key].detach().cpu().numpy())
                targets[key].append(batch[label_key].detach().cpu().numpy())
            sample_ids.extend([str(value) for value in batch["sample_id"]])

    return (
        {key: np.concatenate(value, axis=0) for key, value in logits.items()},
        {key: np.concatenate(value, axis=0) for key, value in targets.items()},
        np.asarray(sample_ids),
        model_kind,
    )


def combine(first: np.ndarray, second: np.ndarray, first_weight: float) -> np.ndarray:
    return first_weight * first + (1.0 - first_weight) * second


def build_calibrated_logits(
    report_path: Path,
    base_logits: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    best = report["best"]
    logits = {}
    for task in ["exercise", "phase", "error"]:
        weight = float(best["task_weights"][task])
        logits[task] = combine(base_logits["trainer_grade"][task], base_logits["group_aux"][task], weight)
        if task == "error":
            bias = np.asarray(best.get("error_bias", []), dtype=np.float32)
            if bias.size:
                logits[task] = logits[task] + bias[None, :]
    return logits


def task_metrics(pred: np.ndarray, target: np.ndarray, num_classes: int) -> dict[str, float]:
    return {
        "accuracy": float((pred == target).mean()),
        "macro_f1": macro_f1(target, pred, num_classes),
    }


def window_metrics(
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    num_classes: dict[str, int],
) -> dict[str, dict[str, float]]:
    return {
        task: task_metrics(logits[task].argmax(axis=1), targets[task], num_classes[task])
        for task in ["exercise", "phase", "error"]
    }


def aggregate_by_sample(
    logits: np.ndarray,
    targets: np.ndarray,
    sample_ids: np.ndarray,
    include_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sample_id in enumerate(sample_ids):
        if include_mask is not None and not bool(include_mask[idx]):
            continue
        grouped_indices[str(sample_id)].append(idx)

    fallback_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sample_id in enumerate(sample_ids):
        fallback_indices[str(sample_id)].append(idx)

    preds: list[int] = []
    sample_targets: list[int] = []
    ordered_ids = sorted(fallback_indices)
    for sample_id in ordered_ids:
        indices = grouped_indices.get(sample_id) or fallback_indices[sample_id]
        mean_logits = logits[indices].mean(axis=0)
        preds.append(int(mean_logits.argmax()))
        first_idx = fallback_indices[sample_id][0]
        sample_targets.append(int(targets[first_idx]))
    return np.asarray(preds), np.asarray(sample_targets), ordered_ids


def topk_accuracy(logits: np.ndarray, targets: np.ndarray, k: int) -> float:
    topk = np.argsort(logits, axis=1)[:, -k:]
    return float(np.mean([int(target) in row for target, row in zip(targets, topk)]))


def main(config: SampleLevelHybridConfig = CONFIG) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)
    _, val_loader = create_data_loaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        config=preprocess_config,
        train_max_samples=1,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = {
        "exercise": val_loader.dataset.num_exercise_classes,
        "phase": val_loader.dataset.num_phase_classes,
        "error": val_loader.dataset.num_error_classes,
    }
    phase_exec_idx = int(val_loader.dataset.label_maps["phase_class_to_idx"].get("수행", 1))

    source_configs = {
        "proposal_sttr": config.proposal_checkpoint,
        "trainer_grade": config.trainer_checkpoint,
        "group_aux": config.group_aux_checkpoint,
    }
    base_logits: dict[str, dict[str, np.ndarray]] = {}
    targets: dict[str, np.ndarray] | None = None
    sample_ids: np.ndarray | None = None
    model_kinds: dict[str, str] = {}

    for name, checkpoint_path in source_configs.items():
        if not checkpoint_path.exists():
            continue
        logits, source_targets, source_sample_ids, model_kind = collect_logits_with_meta(checkpoint_path, val_loader, device)
        base_logits[name] = logits
        model_kinds[name] = model_kind
        if targets is None:
            targets = source_targets
            sample_ids = source_sample_ids
        else:
            for task in ["exercise", "phase", "error"]:
                if not np.array_equal(targets[task], source_targets[task]):
                    raise ValueError(f"Target mismatch for {name}/{task}")
            if not np.array_equal(sample_ids, source_sample_ids):
                raise ValueError(f"Sample id mismatch for {name}")

    if targets is None or sample_ids is None:
        raise FileNotFoundError("No model checkpoints found for sample-level analysis.")

    sources: dict[str, dict[str, np.ndarray]] = dict(base_logits)
    if config.calibrated_ensemble_report.exists() and {"trainer_grade", "group_aux"}.issubset(base_logits):
        sources["calibrated_ensemble"] = build_calibrated_logits(config.calibrated_ensemble_report, base_logits)

    if config.task_hybrid_report.exists():
        report = json.loads(config.task_hybrid_report.read_text(encoding="utf-8"))
        task_sources = {task: report["selected_tasks"][task]["source"] for task in ["exercise", "phase", "error"]}
        if all(source in sources for source in task_sources.values()):
            sources["task_hybrid"] = {
                task: sources[task_sources[task]][task]
                for task in ["exercise", "phase", "error"]
            }

    all_reports: dict[str, Any] = {}
    for name, logits in sources.items():
        report: dict[str, Any] = {"window": window_metrics(logits, targets, num_classes)}

        exercise_pred, exercise_target, sample_order = aggregate_by_sample(
            logits["exercise"],
            targets["exercise"],
            sample_ids,
        )
        error_pred_all, error_target, _ = aggregate_by_sample(
            logits["error"],
            targets["error"],
            sample_ids,
        )
        phase_pred = logits["phase"].argmax(axis=1)
        predicted_execution_mask = phase_pred == phase_exec_idx
        target_execution_mask = targets["phase"] == phase_exec_idx
        error_pred_pred_exec, error_target_pred_exec, _ = aggregate_by_sample(
            logits["error"],
            targets["error"],
            sample_ids,
            predicted_execution_mask,
        )
        error_pred_true_exec, error_target_true_exec, _ = aggregate_by_sample(
            logits["error"],
            targets["error"],
            sample_ids,
            target_execution_mask,
        )

        report["sample"] = {
            "num_samples": len(sample_order),
            "exercise_all_windows": task_metrics(exercise_pred, exercise_target, num_classes["exercise"]),
            "error_all_windows": task_metrics(error_pred_all, error_target, num_classes["error"]),
            "error_predicted_execution_windows": task_metrics(
                error_pred_pred_exec,
                error_target_pred_exec,
                num_classes["error"],
            ),
            "error_target_execution_windows_upper_bound": task_metrics(
                error_pred_true_exec,
                error_target_true_exec,
                num_classes["error"],
            ),
        }
        report["window"]["error"]["top2_accuracy"] = topk_accuracy(logits["error"], targets["error"], 2)
        report["window"]["error"]["top3_accuracy"] = topk_accuracy(logits["error"], targets["error"], 3)
        all_reports[name] = report

    best_window_error = max(
        all_reports,
        key=lambda name: all_reports[name]["window"]["error"]["macro_f1"],
    )
    best_sample_error = max(
        all_reports,
        key=lambda name: all_reports[name]["sample"]["error_predicted_execution_windows"]["macro_f1"],
    )
    summary = {
        "device": str(device),
        "config": asdict(config),
        "model_kinds": model_kinds,
        "phase_execution_index": phase_exec_idx,
        "reports": all_reports,
        "best_window_error_source": best_window_error,
        "best_sample_error_source": best_sample_error,
        "recommendation": {
            "webcam_error_source": best_sample_error,
            "reason": "sample-level predicted-execution aggregation is closest to real webcam coaching.",
        },
    }
    (config.output_dir / "sample_level_hybrid_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    best = all_reports[best_sample_error]["sample"]["error_predicted_execution_windows"]
    lines = [
        "# Sample-Level Hybrid Report",
        "",
        f"- Best window error source: `{best_window_error}`",
        f"- Best sample error source: `{best_sample_error}`",
        f"- Sample-level error accuracy: `{best['accuracy']:.4f}`",
        f"- Sample-level error macro F1: `{best['macro_f1']:.4f}`",
        "",
        "The sample-level score aggregates multiple window predictions by sample.",
        "This is closer to a real AI coach that observes motion over several seconds.",
    ]
    (config.output_dir / "SAMPLE_LEVEL_HYBRID_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {config.output_dir}")


if __name__ == "__main__":
    main()
