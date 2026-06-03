from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from experiment_config import PROJECT_ROOT
from sample_level_error_utils import (
    collect_logits_with_meta,
    create_split_loader,
    evaluate_aggregation_strategies,
    execution_phase_index,
)


@dataclass(frozen=True)
class RobustAggregationConfig:
    output_dir: Path = PROJECT_ROOT / "runs" / "robust_sample_aggregation"
    checkpoint: Path = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"
    batch_size: int = 32
    num_workers: int = 2
    window_size: int = 64
    stride: int = 16


CONFIG = RobustAggregationConfig()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main(config: RobustAggregationConfig = CONFIG) -> dict[str, Any]:
    if not config.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {config.checkpoint}")
    config.output_dir.mkdir(parents=True, exist_ok=True)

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

    train_logits, train_targets, train_sample_ids, model_kind = collect_logits_with_meta(
        config.checkpoint,
        train_loader,
        device,
    )
    val_logits, val_targets, val_sample_ids, _ = collect_logits_with_meta(
        config.checkpoint,
        val_loader,
        device,
    )

    train_results = evaluate_aggregation_strategies(
        train_logits,
        train_targets,
        train_sample_ids,
        exec_idx,
        num_error_classes,
    )
    val_results = evaluate_aggregation_strategies(
        val_logits,
        val_targets,
        val_sample_ids,
        exec_idx,
        num_error_classes,
    )
    best = val_results[0]

    summary = {
        "device": str(device),
        "model_kind": model_kind,
        "config": asdict(config),
        "phase_execution_index": exec_idx,
        "num_train_samples": int(len(set(train_sample_ids))),
        "num_val_samples": int(len(set(val_sample_ids))),
        "best_validation_strategy": best,
        "train_results": train_results,
        "validation_results": val_results,
        "recommendation": {
            "webcam_error_strategy": best["strategy"],
            "pooling_space": best["pooling_space"],
            "reason": "This keeps the proposal ST-TR model and changes only the final sample-level decision rule.",
        },
    }

    write_json(config.output_dir / "robust_aggregation_report.json", summary)
    lines = [
        "# Robust Sample Aggregation",
        "",
        f"- Best strategy: `{best['strategy']}`",
        f"- Pooling space: `{best['pooling_space']}`",
        f"- Validation accuracy: `{best['accuracy']:.4f}`",
        f"- Validation macro F1: `{best['macro_f1']:.4f}`",
        "",
        "This step does not collect new data or retrain the base model.",
        "It searches for a more stable sample-level decision rule for Error Type.",
    ]
    (config.output_dir / "ROBUST_AGGREGATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {config.output_dir}")
    return summary


if __name__ == "__main__":
    main()
