from __future__ import annotations

import importlib
import json
import platform
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
REQUIRED_MODEL_FILES = [
    PROJECT_ROOT / "runs" / "sttr" / "best_model.pt",
    PROJECT_ROOT / "runs" / "sample_error_head" / "best_model.pt",
    PROJECT_ROOT / "preprocessing" / "label_maps.json",
]


def import_status(package: str) -> dict[str, object]:
    try:
        module = importlib.import_module(package)
        return {
            "ok": True,
            "version": str(getattr(module, "__version__", "unknown")),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
        }


def mediapipe_pose_status() -> dict[str, object]:
    try:
        import mediapipe as mp

        has_solutions = hasattr(mp, "solutions")
        has_pose = bool(has_solutions and hasattr(mp.solutions, "pose"))
        return {
            "ok": has_pose,
            "has_solutions": has_solutions,
            "has_pose": has_pose,
            "version": str(getattr(mp, "__version__", "unknown")),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def camera_status(index: int = 0) -> dict[str, object]:
    cv2_status = import_status("cv2")
    if not cv2_status["ok"]:
        return {"ok": False, "error": "opencv-python is not installed"}
    import cv2

    cap = cv2.VideoCapture(index)
    ok = cap.isOpened()
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) if ok else 0
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) if ok else 0
    cap.release()
    return {
        "ok": bool(ok),
        "camera_index": index,
        "width": int(width),
        "height": int(height),
    }


def main() -> None:
    files = []
    for path in REQUIRED_MODEL_FILES:
        files.append(
            {
                "path": str(path),
                "exists": path.exists(),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 3) if path.exists() else None,
            }
        )

    packages = {
        "torch": import_status("torch"),
        "cv2": import_status("cv2"),
        "mediapipe": mediapipe_pose_status(),
        "numpy": import_status("numpy"),
        "pandas": import_status("pandas"),
        "flask": import_status("flask"),
    }
    ready = (
        all(item["exists"] for item in files)
        and all(item["ok"] for item in packages.values())
        and camera_status(0)["ok"]
    )
    report = {
        "python": platform.python_version(),
        "project_root": str(PROJECT_ROOT),
        "files": files,
        "packages": packages,
        "camera": camera_status(0),
        "ready_for_webcam": ready,
        "next_step": "python run_webcam_coach_from_code.py" if ready else "Fix missing files/packages/camera first.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
