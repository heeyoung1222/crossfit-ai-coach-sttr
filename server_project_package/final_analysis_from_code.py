from __future__ import annotations

import json
from pathlib import Path

import overfitting_analysis_from_code
import validation_analysis_from_code
import visualize_from_code
from experiment_config import PROJECT_ROOT


# VS Code에서 이 파일을 실행하면 학습 완료 후 필요한 분석을 한 번에 수행함.
RUN_DIR = PROJECT_ROOT / "runs" / "sttr"
FINAL_REPORT_PATH = RUN_DIR / "FINAL_MODEL_REPORT.md"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    print("1. validation analysis")
    validation_analysis_from_code.main()

    print("2. overfitting analysis")
    overfitting_analysis_from_code.main()

    print("3. visualization")
    visualize_from_code.main()

    validation_report = load_json(RUN_DIR / "validation_analysis" / "validation_report.json")
    overfit_report = load_json(RUN_DIR / "overfitting_analysis" / "overfitting_report.json")

    lines = [
        "# 최종 모델 리포트",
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
        "## 3. 생성 파일",
        "",
        "- `runs/sttr/validation_analysis/validation_report.json`",
        "- `runs/sttr/validation_analysis/*_confusion_matrix.csv`",
        "- `runs/sttr/overfitting_analysis/OVERFITTING_REPORT.md`",
        "- `runs/sttr/overfitting_analysis/overfitting_curves.png`",
        "- `runs/sttr/visualizations/training_curves.png`",
        "- `runs/sttr/visualizations/attention_spatial_last_block.png`",
        "- `runs/sttr/visualizations/attention_temporal_last_block.png`",
        "- `runs/sttr/visualizations/skeleton_sample.png`",
        "",
        "## 4. 해석",
        "",
        "- Exercise와 Phase는 실시간 데모에서 비교적 안정적으로 사용할 수 있음.",
        "- Error task는 21-class 세부 오류 분류라 가장 어렵고, 실제 웹캠 테스트 기반 보정이 추가로 필요함.",
        "- 웹캠 AI 코치는 모델 예측과 관절각 규칙을 결합해 Coach 1~3 피드백을 제공함.",
    ]
    FINAL_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved final report: {FINAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
