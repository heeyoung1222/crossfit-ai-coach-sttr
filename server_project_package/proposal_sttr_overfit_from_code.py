from __future__ import annotations

import overfitting_analysis_from_code
import validation_analysis_from_code
from experiment_config import PROJECT_ROOT


RUN_DIR = PROJECT_ROOT / "runs" / "sttr"


def main() -> None:
    validation_analysis_from_code.CHECKPOINT_PATH = RUN_DIR / "best_model.pt"
    validation_analysis_from_code.OUTPUT_DIR = RUN_DIR / "validation_analysis"

    overfitting_analysis_from_code.RUN_DIR = RUN_DIR
    overfitting_analysis_from_code.HISTORY_PATH = RUN_DIR / "history.json"
    overfitting_analysis_from_code.VALIDATION_REPORT_PATH = RUN_DIR / "validation_analysis" / "validation_report.json"
    overfitting_analysis_from_code.OUTPUT_DIR = RUN_DIR / "overfitting_analysis"

    print("1. proposal ST-TR validation analysis")
    validation_analysis_from_code.main()
    print("2. proposal ST-TR overfitting analysis")
    overfitting_analysis_from_code.main()


if __name__ == "__main__":
    main()
