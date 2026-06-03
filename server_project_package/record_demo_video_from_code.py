from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from experiment_config import PROJECT_ROOT
from realtime_coach import run_webcam


# VS Code에서 실행하면 웹캠 AI 코치 화면을 mp4로 저장함.
def preferred_checkpoint() -> Path:
    proposal = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"
    selected = PROJECT_ROOT / "runs" / "selected" / "best_model.pt"
    trainer_grade = PROJECT_ROOT / "runs" / "sttr_trainer_grade" / "best_model.pt"
    group_aux = PROJECT_ROOT / "runs" / "sttr_group_aux" / "best_model.pt"
    tuned_v2 = PROJECT_ROOT / "runs" / "sttr_error_tuned_v2" / "best_model.pt"
    improved = PROJECT_ROOT / "runs" / "sttr_error_improved" / "best_model.pt"
    exercise_conditioned = PROJECT_ROOT / "runs" / "sttr_exercise_conditioned" / "best_model.pt"
    if proposal.exists():
        return proposal
    if selected.exists():
        return selected
    if trainer_grade.exists():
        return trainer_grade
    if group_aux.exists():
        return group_aux
    if tuned_v2.exists():
        return tuned_v2
    if improved.exists():
        return improved
    return exercise_conditioned if exercise_conditioned.exists() else proposal


CHECKPOINT_PATH = preferred_checkpoint()
TASK_HYBRID_REPORT_PATH = PROJECT_ROOT / "runs" / "task_hybrid_analysis" / "task_hybrid_report.json"
CALIBRATED_ENSEMBLE_REPORT_PATH = PROJECT_ROOT / "runs" / "calibrated_ensemble_analysis" / "calibrated_ensemble_report.json"
ENSEMBLE_REPORT_PATH = PROJECT_ROOT / "runs" / "ensemble_analysis" / "ensemble_report.json"
SAMPLE_ERROR_HEAD_PATH = PROJECT_ROOT / "runs" / "sample_error_head" / "best_model.pt"
USE_ENSEMBLE_IF_AVAILABLE = False
USE_TASK_HYBRID_IF_AVAILABLE = False
USE_SAMPLE_ERROR_HEAD_IF_AVAILABLE = True
OUTPUT_VIDEO_PATH = PROJECT_ROOT / "runs" / "demo" / "webcam_ai_coach_demo.mp4"
RECORD_SECONDS = 60.0
CAMERA_INDEX = 0


def preferred_ensemble_report() -> Path | None:
    if not USE_ENSEMBLE_IF_AVAILABLE:
        return None
    if CALIBRATED_ENSEMBLE_REPORT_PATH.exists():
        return CALIBRATED_ENSEMBLE_REPORT_PATH
    if ENSEMBLE_REPORT_PATH.exists():
        return ENSEMBLE_REPORT_PATH
    return None


def preferred_task_hybrid_report() -> Path | None:
    if not USE_TASK_HYBRID_IF_AVAILABLE:
        return None
    if TASK_HYBRID_REPORT_PATH.exists():
        return TASK_HYBRID_REPORT_PATH
    return None


def main() -> None:
    args = SimpleNamespace(
        checkpoint=CHECKPOINT_PATH,
        ensemble_report=preferred_ensemble_report(),
        task_hybrid_report=preferred_task_hybrid_report(),
        sample_error_head=SAMPLE_ERROR_HEAD_PATH if USE_SAMPLE_ERROR_HEAD_IF_AVAILABLE else None,
        model_kind="auto",
        camera=CAMERA_INDEX,
        window_size=64,
        angle_dim=10,
        width=1280,
        height=720,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        no_model=False,
        no_flip=False,
        use_world_landmarks=False,
        synthetic=False,
        no_sample_error_head=not USE_SAMPLE_ERROR_HEAD_IF_AVAILABLE,
        record_path=OUTPUT_VIDEO_PATH,
        max_seconds=RECORD_SECONDS,
    )
    run_webcam(args)
    print(f"saved demo video: {OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
