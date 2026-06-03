from __future__ import annotations

import json
from pathlib import Path

import analyze_error_classes_from_code
import overfitting_analysis_from_code
import validation_analysis_from_code
import visualize_from_code
from experiment_config import PROJECT_ROOT


# Error Type 개선 모델 학습 후 VS Code에서 이 파일을 실행하면 최종 분석이 생성됨.
RUN_DIR = PROJECT_ROOT / "runs" / "sttr_error_improved"
FINAL_REPORT_PATH = RUN_DIR / "FINAL_ERROR_IMPROVED_MODEL_REPORT.md"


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
        "# Error Type 개선 모델 최종 리포트",
        "",
        "## 1. 모델 정확도",
        "",
        f"- Exercise accuracy: `{validation_report['exercise']['accuracy']:.4f}`",
        f"- Exercise macro F1: `{validation_report['exercise']['macro_f1']:.4f}`",
        f"- Phase accuracy: `{validation_report['phase']['accuracy']:.4f}`",
        f"- Phase macro F1: `{validation_report['phase']['macro_f1']:.4f}`",
        f"- Error accuracy: `{validation_report['error']['accuracy']:.4f}`",
        f"- Error macro F1: `{validation_report['error']['macro_f1']:.4f}`",
        "",
        "## 2. 과적합 판단",
        "",
        f"- Exercise gap: `{overfit_report['exercise_gap']:.4f}` → {overfit_report['exercise_overfit_judgement']}",
        f"- Phase gap: `{overfit_report['phase_gap']:.4f}` → {overfit_report['phase_overfit_judgement']}",
        f"- Error gap: `{overfit_report['error_gap']:.4f}` → {overfit_report['error_overfit_judgement']}",
        f"- Loss gap: `{overfit_report['loss_gap']:.4f}`",
        "",
        "## 3. 적용한 과적합 억제 장치",
        "",
        "- class-weighted error loss",
        "- weighted random sampler",
        "- error task loss weight 증가",
        "- label smoothing",
        "- dropout 증가",
        "- weight decay 증가",
        "- coordinate noise augmentation",
        "- ReduceLROnPlateau scheduler",
        "- early stopping",
        "",
        "## 4. 생성 파일",
        "",
        "- `runs/sttr_error_improved/best_model.pt`",
        "- `runs/sttr_error_improved/history.json`",
        "- `runs/sttr_error_improved/validation_analysis/validation_report.json`",
        "- `runs/sttr_error_improved/validation_analysis/error_per_class_metrics.csv`",
        "- `runs/sttr_error_improved/overfitting_analysis/OVERFITTING_REPORT.md`",
        "- `runs/sttr_error_improved/visualizations/training_curves.png`",
    ]
    FINAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved final report: {FINAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
