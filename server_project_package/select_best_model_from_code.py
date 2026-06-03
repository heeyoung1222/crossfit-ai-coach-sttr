from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from experiment_config import PROJECT_ROOT


CANDIDATE_RUNS = [
    "sttr_trainer_grade",
    "sttr_group_aux",
    "sttr_exercise_conditioned_fixed",
    "sttr_error_tuned_v2",
    "sttr_error_improved",
    "sttr",
]

SELECTED_DIR = PROJECT_ROOT / "runs" / "selected"


def load_report(run_dir: Path) -> dict[str, Any] | None:
    report_path = run_dir / "validation_analysis" / "validation_report.json"
    checkpoint_path = run_dir / "best_model.pt"
    if not report_path.exists() or not checkpoint_path.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["run_name"] = run_dir.name
    report["run_dir"] = str(run_dir)
    report["checkpoint"] = str(checkpoint_path)
    return report


def score(report: dict[str, Any]) -> float:
    exercise = report["exercise"]
    phase = report["phase"]
    error = report["error"]
    return (
        0.20 * float(exercise["accuracy"])
        + 0.10 * float(phase["accuracy"])
        + 0.30 * float(error["accuracy"])
        + 0.40 * float(error["macro_f1"])
    )


def main() -> None:
    reports = []
    for run_name in CANDIDATE_RUNS:
        report = load_report(PROJECT_ROOT / "runs" / run_name)
        if report is None:
            continue
        report["selection_score"] = score(report)
        reports.append(report)

    if not reports:
        raise FileNotFoundError("No candidate validation reports found. Run final analysis first.")

    reports.sort(key=lambda item: float(item["selection_score"]), reverse=True)
    best = reports[0]

    SELECTED_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["checkpoint"], SELECTED_DIR / "best_model.pt")
    (SELECTED_DIR / "selected_model.json").write_text(
        json.dumps({"best": best, "all_candidates": reports}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({"selected": best, "all_candidates": reports}, ensure_ascii=False, indent=2))
    print(f"saved selected checkpoint: {SELECTED_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    main()
