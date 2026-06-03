from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from crossfit_dataset import create_data_loaders
from evaluate_model import build_model, infer_model_kind
from experiment_config import DEFAULT_EXPERIMENT, PROJECT_ROOT
from preprocessing_pipeline import PreprocessConfig


# VS Code에서 이 파일을 실행하면 학습 곡선, attention map, skeleton 예시가 저장됨.
CHECKPOINT_PATH = PROJECT_ROOT / "runs" / "sttr" / "best_model.pt"
HISTORY_PATH = PROJECT_ROOT / "runs" / "sttr" / "history.json"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "sttr" / "visualizations"
CONFIG = DEFAULT_EXPERIMENT


SKELETON_EDGES = [
    ("Head", "Neck"),
    ("Neck", "LShoulder"),
    ("Neck", "RShoulder"),
    ("LShoulder", "LElbow"),
    ("LElbow", "LWrist"),
    ("RShoulder", "RElbow"),
    ("RElbow", "RWrist"),
    ("Neck", "Hip"),
    ("Hip", "LHip"),
    ("Hip", "RHip"),
    ("LHip", "LKnee"),
    ("LKnee", "LAnkle"),
    ("LAnkle", "LHeel"),
    ("LAnkle", "LBigToe"),
    ("RHip", "RKnee"),
    ("RKnee", "RAnkle"),
    ("RAnkle", "RHeel"),
    ("RAnkle", "RBigToe"),
]


def save_training_curves() -> None:
    if not HISTORY_PATH.exists():
        print(f"skip training curves: {HISTORY_PATH} not found")
        return
    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    epochs = [r["epoch"] for r in history]
    train_loss = [r["train"]["loss"] for r in history]
    val_loss = [r["val"]["loss"] for r in history]
    val_ex = [r["val"]["exercise_acc"] for r in history]
    val_phase = [r["val"]["phase_acc"] for r in history]
    val_error = [r["val"]["error_acc"] for r in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=160)
    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_loss, label="Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, val_ex, label="Exercise")
    axes[1].plot(epochs, val_phase, label="Phase")
    axes[1].plot(epochs, val_error, label="Error")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png")
    plt.close(fig)


def save_heatmap(matrix: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=160)
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("Key")
    ax.set_ylabel("Query")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_skeleton(coords: np.ndarray, joint_names: list[str], path: Path) -> None:
    joint_to_idx = {name: i for i, name in enumerate(joint_names)}
    fig = plt.figure(figsize=(5, 6), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(coords[:, 0], coords[:, 2], -coords[:, 1], s=18, c="#2f6fb3")
    for a, b in SKELETON_EDGES:
        if a not in joint_to_idx or b not in joint_to_idx:
            continue
        p1 = coords[joint_to_idx[a]]
        p2 = coords[joint_to_idx[b]]
        ax.plot([p1[0], p2[0]], [p1[2], p2[2]], [-p1[1], -p2[1]], c="#5f6f7f", linewidth=1.5)
    ax.set_title("Normalized 3D Skeleton")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.view_init(elev=15, azim=-75)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_attention_and_skeleton() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    preprocess_config = PreprocessConfig(window_size=CONFIG.window_size, stride=CONFIG.stride)
    _, val_loader = create_data_loaders(
        batch_size=1,
        num_workers=0,
        config=preprocess_config,
        val_max_samples=1,
        train_max_samples=1,
    )
    batch = next(iter(val_loader))
    model_kind = infer_model_kind(checkpoint, "auto")
    model = build_model(model_kind, checkpoint, val_loader).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        outputs = model(batch["x"].to(device), batch["angles"].to(device), return_attention=True)

    attention = outputs.get("attention", [])
    if attention:
        last = attention[-1]
        spatial = last["spatial"].detach().cpu().numpy()
        temporal = last["temporal"].detach().cpu().numpy()
        save_heatmap(spatial.mean(axis=(0, 1)), OUTPUT_DIR / "attention_spatial_last_block.png", "Spatial Attention")
        save_heatmap(temporal.mean(axis=(0, 1)), OUTPUT_DIR / "attention_temporal_last_block.png", "Temporal Attention")

    joint_names = val_loader.dataset._load_processed_sample(0)["joint_names"].tolist()
    coords = batch["x"][0, CONFIG.window_size // 2].numpy()
    save_skeleton(coords, joint_names, OUTPUT_DIR / "skeleton_sample.png")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_training_curves()
    save_attention_and_skeleton()
    print(f"saved visualizations: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
