from __future__ import annotations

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
from validation_analysis_from_code import macro_f1


@dataclass(frozen=True)
class TaskHybridConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "task_hybrid_analysis"
    single_checkpoints: dict[str, Path] | None = None
    ensemble_report: Path = PROJECT_ROOT / "runs" / "ensemble_analysis" / "ensemble_report.json"
    calibrated_ensemble_report: Path = (
        PROJECT_ROOT / "runs" / "calibrated_ensemble_analysis" / "calibrated_ensemble_report.json"
    )
    batch_size: int = 32
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16


CONFIG = TaskHybridConfig(
    single_checkpoints={
        "proposal_sttr": PROJECT_ROOT / "runs" / "sttr" / "best_model.pt",
        "trainer_grade": PROJECT_ROOT / "runs" / "sttr_trainer_grade" / "best_model.pt",
        "group_aux": PROJECT_ROOT / "runs" / "sttr_group_aux" / "best_model.pt",
    }
)


def soft_combine(first: np.ndarray, second: np.ndarray, first_weight: float) -> np.ndarray:
    return first_weight * first + (1.0 - first_weight) * second


def task_metrics(logits: np.ndarray, targets: np.ndarray, num_classes: int) -> dict[str, float]:
    preds = logits.argmax(axis=1)
    return {
        "accuracy": float((preds == targets).mean()),
        "macro_f1": macro_f1(targets, preds, num_classes),
    }


def error_selection_score(metrics: dict[str, float]) -> float:
    return 0.45 * metrics["accuracy"] + 0.55 * metrics["macro_f1"]


def load_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_report_logits(
    report_path: Path,
    report: dict[str, Any],
    base_logits: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    best = report["best"]
    if "task_weights" in best:
        first_name = "trainer_grade"
        second_name = "group_aux"
        logits = {}
        for task in ["exercise", "phase", "error"]:
            first_weight = float(best["task_weights"][task])
            values = soft_combine(base_logits[first_name][task], base_logits[second_name][task], first_weight)
            if task == "error":
                bias = np.asarray(best.get("error_bias", []), dtype=np.float32)
                if bias.size:
                    values = values + bias[None, :]
            logits[task] = values
        return logits

    first_name = "trainer_grade"
    second_name = "group_aux"
    first_weight = float(best["trainer_grade_weight"])
    return {
        task: soft_combine(base_logits[first_name][task], base_logits[second_name][task], first_weight)
        for task in ["exercise", "phase", "error"]
    }


def main(config: TaskHybridConfig = CONFIG) -> None:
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

    targets: dict[str, np.ndarray] | None = None
    sources: dict[str, dict[str, Any]] = {}
    base_logits: dict[str, dict[str, np.ndarray]] = {}

    for name, checkpoint_path in (config.single_checkpoints or {}).items():
        if not checkpoint_path.exists():
            continue
        logits, source_targets, model_kind = collect_logits(checkpoint_path, val_loader, device)
        if targets is None:
            targets = source_targets
        else:
            for task in ["exercise", "phase", "error"]:
                if not np.array_equal(targets[task], source_targets[task]):
                    raise ValueError(f"Target mismatch for source={name}, task={task}")
        base_logits[name] = logits
        sources[name] = {
            "type": "checkpoint",
            "checkpoint": str(checkpoint_path),
            "model_kind": model_kind,
            "logits": logits,
        }

    if targets is None:
        raise FileNotFoundError("No checkpoints found for task hybrid analysis.")

    ensemble_report = load_report(config.ensemble_report)
    if ensemble_report is not None and {"trainer_grade", "group_aux"}.issubset(base_logits):
        sources["ensemble"] = {
            "type": "ensemble_report",
            "report": str(config.ensemble_report),
            "logits": build_report_logits(config.ensemble_report, ensemble_report, base_logits),
        }

    calibrated_report = load_report(config.calibrated_ensemble_report)
    if calibrated_report is not None and {"trainer_grade", "group_aux"}.issubset(base_logits):
        sources["calibrated_ensemble"] = {
            "type": "ensemble_report",
            "report": str(config.calibrated_ensemble_report),
            "logits": build_report_logits(config.calibrated_ensemble_report, calibrated_report, base_logits),
        }

    all_metrics: dict[str, dict[str, Any]] = {}
    for name, source in sources.items():
        logits = source["logits"]
        all_metrics[name] = {
            task: task_metrics(logits[task], targets[task], num_classes[task])
            for task in ["exercise", "phase", "error"]
        }

    selected: dict[str, dict[str, Any]] = {}
    for task in ["exercise", "phase"]:
        best_name = max(all_metrics, key=lambda name: all_metrics[name][task]["accuracy"])
        selected[task] = {
            "source": best_name,
            "objective": "accuracy",
            "metrics": all_metrics[best_name][task],
        }

    best_error_name = max(all_metrics, key=lambda name: error_selection_score(all_metrics[name]["error"]))
    selected["error"] = {
        "source": best_error_name,
        "objective": "0.45*accuracy + 0.55*macro_f1",
        "metrics": all_metrics[best_error_name]["error"],
    }

    final_report = {
        "exercise": selected["exercise"]["metrics"],
        "phase": selected["phase"]["metrics"],
        "error": selected["error"]["metrics"],
    }
    final_report["selection_score"] = (
        0.20 * final_report["exercise"]["accuracy"]
        + 0.10 * final_report["phase"]["accuracy"]
        + 0.30 * final_report["error"]["accuracy"]
        + 0.40 * final_report["error"]["macro_f1"]
    )

    clean_sources = {
        name: {key: value for key, value in source.items() if key != "logits"}
        for name, source in sources.items()
    }
    summary = {
        "device": str(device),
        "config": asdict(config),
        "sources": clean_sources,
        "all_metrics": all_metrics,
        "selected_tasks": selected,
        "final_report": final_report,
    }
    (config.output_dir / "task_hybrid_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    lines = [
        "# Task Hybrid Report",
        "",
        f"- Exercise source: `{selected['exercise']['source']}`",
        f"- Phase source: `{selected['phase']['source']}`",
        f"- Error source: `{selected['error']['source']}`",
        f"- Exercise accuracy: `{final_report['exercise']['accuracy']:.4f}`",
        f"- Phase accuracy: `{final_report['phase']['accuracy']:.4f}`",
        f"- Error accuracy: `{final_report['error']['accuracy']:.4f}`",
        f"- Error macro F1: `{final_report['error']['macro_f1']:.4f}`",
        f"- Selection score: `{final_report['selection_score']:.4f}`",
    ]
    (config.output_dir / "TASK_HYBRID_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {config.output_dir}")


if __name__ == "__main__":
    main()
