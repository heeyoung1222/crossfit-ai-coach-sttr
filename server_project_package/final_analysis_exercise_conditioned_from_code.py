from __future__ import annotations

import json
from pathlib import Path

import analyze_error_classes_from_code
import overfitting_analysis_from_code
import validation_analysis_from_code
import visualize_from_code
from experiment_config import PROJECT_ROOT


RUN_DIR = PROJECT_ROOT / "runs" / "sttr_exercise_conditioned_fixed"
FINAL_REPORT_PATH = RUN_DIR / "FINAL_EXERCISE_CONDITIONED_REPORT.md"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    validation_analysis_from_code.CHECKPOINT_PATH = RUN_DIR / "best_model.pt"
    validation_analysis_from_code.OUTPUT_DIR = RUN_DIR / "validation_analysis"

    overfitting_analysis_from_code.RUN_DIR = RUN_DIR
    overfitting_analysis_from_code.HISTORY_PATH = RUN_DIR / "history.json"
    overfitting_analysis_from_code.VALIDATION_REPORT_PATH = RUN_DIR / "validation_analysis" / "validation_report.json"
    overfitting_analysis_from_code.OUTPUT_DIR = RUN_DIR / "overfitting_analysis"

    visualize_from_code.CHECKPOINT_PATH = RUN_DIR / "best_model.pt"
    visualize_from_code.HISTORY_PATH = RUN_DIR / "history.json"
    visualize_from_code.OUTPUT_DIR = RUN_DIR / "visualizations"

    analyze_error_classes_from_code.RUN_DIR = RUN_DIR
    analyze_error_classes_from_code.CONFUSION_CSV = RUN_DIR / "validation_analysis" / "error_confusion_matrix.csv"
    analyze_error_classes_from_code.OUTPUT_CSV = RUN_DIR / "validation_analysis" / "error_per_class_metrics.csv"
    analyze_error_classes_from_code.OUTPUT_JSON = RUN_DIR / "validation_analysis" / "error_per_class_metrics.json"

    print("1. validation analysis")
    validation_analysis_from_code.main()
    print("2. overfitting analysis")
    overfitting_analysis_from_code.main()
    print("3. visualization")
    visualize_from_code.main()
    print("4. error per-class analysis")
    analyze_error_classes_from_code.main()

    validation_report = load_json(RUN_DIR / "validation_analysis" / "validation_report.json")
    overfit_report = load_json(RUN_DIR / "overfitting_analysis" / "overfitting_report.json")

    lines = [
        "# Exercise-Conditioned ST-TR Final Report",
        "",
        "## Validation Metrics",
        "",
        f"- Exercise accuracy: `{validation_report['exercise']['accuracy']:.4f}`",
        f"- Exercise macro F1: `{validation_report['exercise']['macro_f1']:.4f}`",
        f"- Phase accuracy: `{validation_report['phase']['accuracy']:.4f}`",
        f"- Phase macro F1: `{validation_report['phase']['macro_f1']:.4f}`",
        f"- Error accuracy: `{validation_report['error']['accuracy']:.4f}`",
        f"- Error macro F1: `{validation_report['error']['macro_f1']:.4f}`",
        "",
        "## Overfitting Check",
        "",
        f"- Exercise gap: `{overfit_report['exercise_gap']:.4f}` / {overfit_report['exercise_overfit_judgement']}",
        f"- Phase gap: `{overfit_report['phase_gap']:.4f}` / {overfit_report['phase_overfit_judgement']}",
        f"- Error gap: `{overfit_report['error_gap']:.4f}` / {overfit_report['error_overfit_judgement']}",
        f"- Loss gap: `{overfit_report['loss_gap']:.4f}`",
        "",
        "## Applied Improvements",
        "",
        "- Exercise-conditioned error heads",
        "- Exercise-error candidate mask",
        "- Coordinate velocity and joint speed features",
        "- Normal/error binary head",
        "- Focal loss, EMA, early stopping",
        "- Gap-penalized validation score",
    ]
    FINAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved final report: {FINAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
