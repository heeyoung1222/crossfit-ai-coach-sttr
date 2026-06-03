from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiment_config import PROJECT_ROOT


# VS Code에서 이 파일을 실행하면 학습 정확도, 검증 정확도, 과적합 여부를 분석함.
RUN_DIR = PROJECT_ROOT / "runs" / "sttr"
HISTORY_PATH = RUN_DIR / "history.json"
VALIDATION_REPORT_PATH = RUN_DIR / "validation_analysis" / "validation_report.json"
OUTPUT_DIR = RUN_DIR / "overfitting_analysis"


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def metric_series(history: list[dict[str, Any]], split: str, metric: str) -> list[float]:
    return [float(row[split][metric]) for row in history]


def last(history: list[dict[str, Any]], split: str, metric: str) -> float:
    return float(history[-1][split][metric])


def best_by_val_loss(history: list[dict[str, Any]]) -> dict[str, Any]:
    return min(history, key=lambda row: float(row["val"]["loss"]))


def judge_gap(train_value: float, val_value: float, warning: float, severe: float) -> str:
    gap = train_value - val_value
    if gap >= severe:
        return "과적합 의심 강함"
    if gap >= warning:
        return "과적합 가능성 있음"
    return "과적합 징후 작음"


def analyze(history: list[dict[str, Any]], validation_report: dict[str, Any] | None = None) -> dict[str, Any]:
    best = best_by_val_loss(history)
    final = history[-1]

    summary = {
        "epochs": len(history),
        "best_epoch_by_val_loss": int(best["epoch"]),
        "best_val_loss": float(best["val"]["loss"]),
        "final_epoch": int(final["epoch"]),
        "final_train_loss": float(final["train"]["loss"]),
        "final_val_loss": float(final["val"]["loss"]),
        "final_exercise_train_acc": float(final["train"]["exercise_acc"]),
        "final_exercise_val_acc": float(final["val"]["exercise_acc"]),
        "final_phase_train_acc": float(final["train"]["phase_acc"]),
        "final_phase_val_acc": float(final["val"]["phase_acc"]),
        "final_error_train_acc": float(final["train"]["error_acc"]),
        "final_error_val_acc": float(final["val"]["error_acc"]),
        "exercise_gap": float(final["train"]["exercise_acc"] - final["val"]["exercise_acc"]),
        "phase_gap": float(final["train"]["phase_acc"] - final["val"]["phase_acc"]),
        "error_gap": float(final["train"]["error_acc"] - final["val"]["error_acc"]),
        "loss_gap": float(final["val"]["loss"] - final["train"]["loss"]),
    }
    summary["exercise_overfit_judgement"] = judge_gap(
        summary["final_exercise_train_acc"], summary["final_exercise_val_acc"], 0.10, 0.20
    )
    summary["phase_overfit_judgement"] = judge_gap(
        summary["final_phase_train_acc"], summary["final_phase_val_acc"], 0.10, 0.20
    )
    summary["error_overfit_judgement"] = judge_gap(
        summary["final_error_train_acc"], summary["final_error_val_acc"], 0.10, 0.20
    )

    if validation_report is not None:
        summary["full_validation_report"] = validation_report
    return summary


def save_plot(history: list[dict[str, Any]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=160)

    axes[0].plot(epochs, metric_series(history, "train", "loss"), label="Train")
    axes[0].plot(epochs, metric_series(history, "val", "loss"), label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, metric_series(history, "train", "exercise_acc"), label="Train Exercise")
    axes[1].plot(epochs, metric_series(history, "val", "exercise_acc"), label="Val Exercise")
    axes[1].plot(epochs, metric_series(history, "train", "phase_acc"), label="Train Phase")
    axes[1].plot(epochs, metric_series(history, "val", "phase_acc"), label="Val Phase")
    axes[1].set_title("Exercise / Phase Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, metric_series(history, "train", "error_acc"), label="Train Error")
    axes[2].plot(epochs, metric_series(history, "val", "error_acc"), label="Val Error")
    axes[2].plot(epochs, metric_series(history, "train", "error_macro_f1"), label="Train Error F1")
    axes[2].plot(epochs, metric_series(history, "val", "error_macro_f1"), label="Val Error F1")
    axes[2].set_title("Error Classification")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_markdown(summary: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# 모델 성능 및 과적합 분석",
        "",
        "## 1. 최종 성능",
        "",
        f"- 학습 epoch: `{summary['epochs']}`",
        f"- best epoch by validation loss: `{summary['best_epoch_by_val_loss']}`",
        f"- final train loss: `{summary['final_train_loss']:.4f}`",
        f"- final validation loss: `{summary['final_val_loss']:.4f}`",
        f"- Exercise validation accuracy: `{summary['final_exercise_val_acc']:.4f}`",
        f"- Phase validation accuracy: `{summary['final_phase_val_acc']:.4f}`",
        f"- Error validation accuracy: `{summary['final_error_val_acc']:.4f}`",
        "",
        "## 2. 과적합 판단",
        "",
        f"- Exercise train-val gap: `{summary['exercise_gap']:.4f}` → {summary['exercise_overfit_judgement']}",
        f"- Phase train-val gap: `{summary['phase_gap']:.4f}` → {summary['phase_overfit_judgement']}",
        f"- Error train-val gap: `{summary['error_gap']:.4f}` → {summary['error_overfit_judgement']}",
        f"- Validation loss - train loss: `{summary['loss_gap']:.4f}`",
        "",
        "## 3. 해석",
        "",
        "- train accuracy가 validation accuracy보다 크게 높으면 과적합 가능성이 있음.",
        "- validation loss가 후반에 계속 증가하면 과적합 또는 일반화 성능 저하 가능성이 있음.",
        "- error classification은 클래스 수가 많고 동작별 오류 패턴이 유사해 가장 어려운 task임.",
        "",
        "## 4. 다음 개선 방향",
        "",
        "- error class imbalance 보정",
        "- error loss weight 조정",
        "- 운동별 오류 head 분리",
        "- 웹캠 실제 테스트 기반 threshold 조정",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    history = load_json(HISTORY_PATH)
    validation_report = load_json(VALIDATION_REPORT_PATH) if VALIDATION_REPORT_PATH.exists() else None
    summary = analyze(history, validation_report)

    (OUTPUT_DIR / "overfitting_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_markdown(summary, OUTPUT_DIR / "OVERFITTING_REPORT.md")
    save_plot(history, OUTPUT_DIR / "overfitting_curves.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
