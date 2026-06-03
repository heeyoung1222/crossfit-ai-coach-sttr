from __future__ import annotations

import json
from pathlib import Path

from experiment_config import PROJECT_ROOT


REQUIRED_FILES = [
    PROJECT_ROOT / "preprocessing" / "label_maps.json",
    PROJECT_ROOT / "runs" / "sttr" / "best_model.pt",
    PROJECT_ROOT / "runs" / "sttr" / "history.json",
    PROJECT_ROOT / "runs" / "sample_error_head" / "best_model.pt",
    PROJECT_ROOT / "runs" / "sample_error_head" / "train_summary.json",
]


OPTIONAL_FILES = [
    PROJECT_ROOT / "runs" / "task_hybrid_analysis" / "task_hybrid_report.json",
    PROJECT_ROOT / "runs" / "calibrated_ensemble_analysis" / "calibrated_ensemble_report.json",
    PROJECT_ROOT / "runs" / "sample_level_hybrid_analysis" / "sample_level_hybrid_report.json",
    PROJECT_ROOT / "runs" / "robust_sample_aggregation" / "robust_aggregation_report.json",
    PROJECT_ROOT / "runs" / "sttr_sample_supervised" / "best_model.pt",
    PROJECT_ROOT / "runs" / "sttr_sample_supervised" / "train_summary.json",
    PROJECT_ROOT / "runs" / "sample_exercise_head" / "best_model.pt",
    PROJECT_ROOT / "runs" / "sample_exercise_head" / "train_summary.json",
    PROJECT_ROOT / "runs" / "push_jerk_sample_head" / "best_model.pt",
    PROJECT_ROOT / "runs" / "push_jerk_sample_head" / "train_summary.json",
    PROJECT_ROOT / "runs" / "press_specialist" / "best_model.pt",
    PROJECT_ROOT / "runs" / "press_specialist" / "train_summary.json",
    PROJECT_ROOT / "runs" / "push_jerk_specialist" / "best_model.pt",
    PROJECT_ROOT / "runs" / "push_jerk_specialist" / "train_summary.json",
]


def describe(path: Path) -> dict[str, object]:
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 3) if exists else None,
    }


def main() -> None:
    required = [describe(path) for path in REQUIRED_FILES]
    optional = [describe(path) for path in OPTIONAL_FILES]
    missing = [item["path"] for item in required if not item["exists"]]
    report = {
        "project_root": str(PROJECT_ROOT),
        "required": required,
        "optional": optional,
        "ready_for_webcam": len(missing) == 0,
        "missing_required": missing,
        "next_step": (
            "python run_webcam_coach_from_code.py"
            if not missing
            else "Run the missing training/analysis scripts listed in missing_required."
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
