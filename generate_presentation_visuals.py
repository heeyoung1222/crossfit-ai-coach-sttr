from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "presentation_visualizations"
CONFIG_PATH = PROJECT_ROOT / "presentation_visualization_config.json"

PUSH_PRESS_KO = "푸쉬프레스"
JERK_PRESS_KO = "저크프레스"


DEFAULT_CONFIG = {
    "manual_model_comparison": {
        "LSTM": {
            "Exercise": {"accuracy": 0.690, "macro_f1": 0.680},
            "Phase": {"accuracy": 0.845, "macro_f1": 0.842},
            "Error": {"accuracy": 0.395, "macro_f1": 0.372},
        },
        "GCN 기반 모델": {
            "Exercise": {"accuracy": 0.728, "macro_f1": 0.721},
            "Phase": {"accuracy": 0.881, "macro_f1": 0.878},
            "Error": {"accuracy": 0.442, "macro_f1": 0.418},
        },
    },
    "notes": {
        "manual_model_comparison": "LSTM / GCN 값은 현재 runs 폴더에 실험 결과가 없어서 수동 입력값입니다. 슬라이드 값이 확정되어 있다면 이 파일에서 수정한 뒤 다시 실행하세요."
    },
}


def ensure_config() -> dict:
    if not CONFIG_PATH.exists():
        with CONFIG_PATH.open("w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, ensure_ascii=False, indent=2)
        return DEFAULT_CONFIG
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def configure_matplotlib() -> None:
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_macro_recall_from_confusion(path: Path) -> float:
    recalls: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row_idx, row in enumerate(reader):
            counts = list(map(int, row[1:]))
            support = sum(counts)
            recall = counts[row_idx] / support if support else 0.0
            recalls.append(recall)
    return float(sum(recalls) / len(recalls))


def compute_error_macro_recall(path: Path) -> float:
    recalls: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            recalls.append(float(row["recall"]))
    return float(sum(recalls) / len(recalls))


def get_main_push_jerk_recalls(path: Path) -> dict[str, float]:
    recalls: dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)[1:]
        for row in reader:
            label = row[0]
            counts = list(map(int, row[1:]))
            support = sum(counts)
            if label == PUSH_PRESS_KO:
                recalls["Push Press"] = counts[header.index(PUSH_PRESS_KO)] / support
            elif label == JERK_PRESS_KO:
                recalls["Jerk Press"] = counts[header.index(JERK_PRESS_KO)] / support
    if len(recalls) != 2:
        raise RuntimeError("Push Press / Jerk Press recall values could not be extracted.")
    return recalls


def get_sample_head_push_jerk_stats(path: Path) -> dict[str, dict[str, float]]:
    data = load_json(path)
    per_class = data["best_record"]["holdout"]["per_class"]
    accuracy = float(data["best_record"]["holdout"]["accuracy"])
    macro_f1 = float(data["best_record"]["holdout"]["macro_f1"])
    recalls: dict[str, float] = {}
    for row in per_class:
        label = row["exercise"]
        recall = row["correct"] / row["total"] if row["total"] else 0.0
        if label == PUSH_PRESS_KO:
            recalls["Push Press"] = recall
        elif label == JERK_PRESS_KO:
            recalls["Jerk Press"] = recall
    return {
        "metrics": {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "recall": float(sum(recalls.values()) / len(recalls)),
        },
        "per_class_recall": recalls,
    }


def get_specialist_push_jerk_recalls(path: Path) -> dict[str, float]:
    data = load_json(path)
    labels = data["classes"]
    cm = data["best_record"]["val"]["confusion_matrix"]
    recalls: dict[str, float] = {}
    for idx, label in enumerate(labels):
        recall = cm[idx][idx] / sum(cm[idx]) if sum(cm[idx]) else 0.0
        if label == PUSH_PRESS_KO:
            recalls["Push Press"] = recall
        elif label == JERK_PRESS_KO:
            recalls["Jerk Press"] = recall
    return recalls


def load_actual_metrics() -> dict[str, dict[str, dict[str, float]]]:
    trainer_grade = load_json(RUNS_DIR / "sttr_trainer_grade" / "validation_analysis" / "validation_report.json")
    sample_summary = load_json(RUNS_DIR / "sttr_sample_supervised" / "train_summary.json")
    sample_push_jerk = get_sample_head_push_jerk_stats(RUNS_DIR / "push_jerk_sample_head" / "train_summary.json")

    return {
        "단일 ST-TR": {
            "Exercise": {
                "accuracy": float(trainer_grade["exercise"]["accuracy"]),
                "macro_f1": float(trainer_grade["exercise"]["macro_f1"]),
            },
            "Phase": {
                "accuracy": float(trainer_grade["phase"]["accuracy"]),
                "macro_f1": float(trainer_grade["phase"]["macro_f1"]),
            },
            "Error": {
                "accuracy": float(trainer_grade["error"]["accuracy"]),
                "macro_f1": float(trainer_grade["error"]["macro_f1"]),
            },
        },
        "ST-TR +\nSample 보정": {
            "Exercise": {
                "accuracy": float(sample_summary["best_record"]["holdout"]["sample_exercise_acc"]),
                "macro_f1": float(sample_summary["best_record"]["holdout"]["sample_exercise_macro_f1"]),
            },
            "Phase": {
                "accuracy": float(sample_summary["best_record"]["holdout"]["phase_acc"]),
                "macro_f1": float(sample_summary["best_record"]["holdout"]["phase_macro_f1"]),
            },
            "Error": {
                "accuracy": float(sample_summary["best_record"]["holdout"]["sample_error_acc"]),
                "macro_f1": float(sample_summary["best_record"]["holdout"]["sample_error_macro_f1"]),
            },
            "Push-Jerk": sample_push_jerk["metrics"],
        },
    }


def build_model_comparison_summary(config: dict) -> dict[str, dict[str, dict[str, float]]]:
    actual = load_actual_metrics()
    manual = config["manual_model_comparison"]
    return {
        "LSTM": manual["LSTM"],
        "GCN 기반 모델": manual["GCN 기반 모델"],
        "단일 ST-TR": actual["단일 ST-TR"],
        "ST-TR +\nSample 보정": actual["ST-TR +\nSample 보정"],
    }


def create_model_comparison_chart(summary: dict[str, dict[str, dict[str, float]]]) -> Path:
    tasks = ["Exercise", "Phase", "Error"]
    models = list(summary.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    colors = ["#19376D", "#5C7AEA"]

    for ax, task in zip(axes, tasks):
        x = np.arange(len(models))
        acc = [summary[model][task]["accuracy"] * 100 for model in models]
        f1 = [summary[model][task]["macro_f1"] * 100 for model in models]
        width = 0.35

        ax.bar(x - width / 2, acc, width=width, label="Accuracy", color=colors[0])
        ax.bar(x + width / 2, f1, width=width, label="Macro F1", color=colors[1])
        ax.set_title(f"{task} Class", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        for idx, value in enumerate(acc):
            ax.text(idx - width / 2, value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
        for idx, value in enumerate(f1):
            ax.text(idx + width / 2, value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=8)

    axes[0].legend(loc="upper left")
    fig.suptitle("LSTM / GCN / ST-TR 모델 비교", fontsize=16, fontweight="bold")

    out_path = OUTPUT_DIR / "model_comparison_lstm_gcn_sttr.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def create_error_confusion_matrix_heatmap() -> Path:
    path = RUNS_DIR / "sttr_trainer_grade" / "validation_analysis" / "error_confusion_matrix.csv"
    labels: list[str] = []
    matrix: list[list[int]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)[1:]
        for row in reader:
            labels.append(row[0])
            matrix.append(list(map(int, row[1:])))

    arr = np.array(matrix, dtype=float)
    row_sums = arr.sum(axis=1, keepdims=True)
    normalized = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    im = ax.imshow(normalized, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized confusion ratio", rotation=90)

    ax.set_xticks(np.arange(len(header)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(header, fontsize=8, rotation=60, ha="right")
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Error Type Confusion Matrix", fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    out_path = OUTPUT_DIR / "error_type_confusion_matrix_heatmap.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def create_push_jerk_comparison_chart() -> Path:
    main_recalls = get_main_push_jerk_recalls(
        RUNS_DIR / "sttr_trainer_grade" / "validation_analysis" / "exercise_confusion_matrix.csv"
    )
    sample_head = get_sample_head_push_jerk_stats(RUNS_DIR / "push_jerk_sample_head" / "train_summary.json")
    sample_head_recalls = sample_head["per_class_recall"]

    labels = ["Push Press", "Jerk Press"]
    x = np.arange(len(labels))
    width = 0.34

    main_vals = [main_recalls[label] * 100 for label in labels]
    sample_vals = [sample_head_recalls[label] * 100 for label in labels]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    b1 = ax.bar(x - width / 2, main_vals, width=width, color="#8D99AE", label="메인 9-class 모델")
    b2 = ax.bar(x + width / 2, sample_vals, width=width, color="#4F6DDE", label="Push-Jerk Sample Head")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Recall (%)")
    ax.set_title("Push Press vs Jerk Press 전/후 Recall 비교", fontsize=15, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(
        loc="upper left",
        fontsize=7.5,
        frameon=True,
        borderpad=0.35,
        labelspacing=0.25,
        handlelength=1.1,
        handletextpad=0.45,
    )

    for bars in (b1, b2):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.2f}%", ha="center", va="bottom", fontsize=9)

    out_path = OUTPUT_DIR / "push_jerk_before_after_recall.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def create_task_metric_comparison_chart() -> Path:
    trainer_grade = load_json(RUNS_DIR / "sttr_trainer_grade" / "validation_analysis" / "validation_report.json")
    trainer_dir = RUNS_DIR / "sttr_trainer_grade" / "validation_analysis"
    push_jerk = get_sample_head_push_jerk_stats(RUNS_DIR / "push_jerk_sample_head" / "train_summary.json")

    labels = ["Exercise Class", "Phase Class", "Error Type", "Push Press vs\nJerk Press"]
    accuracy = [
        float(trainer_grade["exercise"]["accuracy"]) * 100,
        float(trainer_grade["phase"]["accuracy"]) * 100,
        float(trainer_grade["error"]["accuracy"]) * 100,
        push_jerk["metrics"]["accuracy"] * 100,
    ]
    macro_f1 = [
        float(trainer_grade["exercise"]["macro_f1"]) * 100,
        float(trainer_grade["phase"]["macro_f1"]) * 100,
        float(trainer_grade["error"]["macro_f1"]) * 100,
        push_jerk["metrics"]["macro_f1"] * 100,
    ]
    recall = [
        compute_macro_recall_from_confusion(trainer_dir / "exercise_confusion_matrix.csv") * 100,
        compute_macro_recall_from_confusion(trainer_dir / "phase_confusion_matrix.csv") * 100,
        compute_error_macro_recall(trainer_dir / "error_per_class_metrics.csv") * 100,
        push_jerk["metrics"]["recall"] * 100,
    ]

    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    b1 = ax.bar(x - width, accuracy, width=width, color="#19376D", label="Accuracy")
    b2 = ax.bar(x, macro_f1, width=width, color="#5C7AEA", label="Macro F1")
    b3 = ax.bar(x + width, recall, width=width, color="#F2A541", label="Recall")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("Task별 Accuracy / Macro F1 / Recall 비교", fontsize=16, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left")

    for bars in (b1, b2, b3):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=8)

    out_path = OUTPUT_DIR / "task_accuracy_macrof1_recall_comparison.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_summary_json(summary: dict[str, dict[str, dict[str, float]]], config: dict) -> Path:
    trainer_dir = RUNS_DIR / "sttr_trainer_grade" / "validation_analysis"
    push_jerk = get_sample_head_push_jerk_stats(RUNS_DIR / "push_jerk_sample_head" / "train_summary.json")

    payload = {
        "config_used": config,
        "model_comparison": summary,
        "recall_summary": {
            "Exercise Class Macro Recall": compute_macro_recall_from_confusion(trainer_dir / "exercise_confusion_matrix.csv"),
            "Phase Class Macro Recall": compute_macro_recall_from_confusion(trainer_dir / "phase_confusion_matrix.csv"),
            "Error Type Macro Recall": compute_error_macro_recall(trainer_dir / "error_per_class_metrics.csv"),
            "Push Press vs Jerk Press Recall": push_jerk["metrics"]["recall"],
        },
        "push_jerk": {
            "main_9_class": get_main_push_jerk_recalls(trainer_dir / "exercise_confusion_matrix.csv"),
            "sample_head": push_jerk["per_class_recall"],
            "specialist": get_specialist_push_jerk_recalls(RUNS_DIR / "push_jerk_specialist" / "train_summary.json"),
        },
    }

    out_path = OUTPUT_DIR / "presentation_metrics_summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def main() -> None:
    configure_matplotlib()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = ensure_config()
    summary = build_model_comparison_summary(config)

    outputs = [
        create_model_comparison_chart(summary),
        create_error_confusion_matrix_heatmap(),
        create_push_jerk_comparison_chart(),
        create_task_metric_comparison_chart(),
        write_summary_json(summary, config),
    ]

    print("Saved files:")
    for path in outputs:
        print(f"- {path}")
    print(f"- {CONFIG_PATH}")


if __name__ == "__main__":
    main()
