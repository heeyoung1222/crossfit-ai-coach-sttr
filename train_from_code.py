from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

import build_preprocessing_artifacts as prep_artifacts
from crossfit_dataset import create_data_loaders
from experiment_config import DEFAULT_EXPERIMENT, ExperimentConfig
from models import STTRMultiTaskModel
from preprocessing_pipeline import PreprocessConfig
from train_baseline import run_epoch


# VS Code에서 이 파일만 실행해도 학습이 시작됨.
# 설정을 바꾸고 싶으면 아래 CONFIG 값만 수정하면 됨.
CONFIG = DEFAULT_EXPERIMENT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def append_log(log_path: Path, message: str) -> None:
    print(message, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def build_preprocessing(config: ExperimentConfig) -> None:
    prep_artifacts.OUT_DIR.mkdir(exist_ok=True)
    rows, joint_names = prep_artifacts.collect_manifest(config.data_root)
    label_maps = prep_artifacts.build_label_maps(rows)
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)

    prep_artifacts.write_csv_manifest(rows)
    prep_artifacts.write_json(prep_artifacts.LABEL_MAP_PATH, label_maps)
    prep_artifacts.write_json(
        prep_artifacts.CONFIG_PATH,
        asdict(preprocess_config) | {"joint_names": joint_names},
    )
    sample_summary = prep_artifacts.write_sample_npz(rows, label_maps, preprocess_config)
    prep_artifacts.write_pipeline_doc(
        config.data_root,
        rows,
        joint_names,
        label_maps,
        sample_summary,
        preprocess_config,
    )
    print(f"preprocessing samples={len(rows)} joints={len(joint_names)}")


def check_dataloader_once(config: ExperimentConfig) -> None:
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)
    train_loader, val_loader = create_data_loaders(
        batch_size=min(config.batch_size, 8),
        num_workers=0,
        config=preprocess_config,
        train_max_samples=12,
        val_max_samples=6,
    )
    batch = next(iter(train_loader))
    assert batch["x"].ndim == 4
    assert batch["angles"].ndim == 3
    assert batch["x"].shape[-2:] == (26, 3)
    print(f"dataloader train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)}")
    print(f"batch x={tuple(batch['x'].shape)} angles={tuple(batch['angles'].shape)}")


def save_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for record in history:
        row = {"epoch": record["epoch"]}
        row.update({f"train_{k}": v for k, v in record["train"].items()})
        row.update({f"val_{k}": v for k, v in record["val"].items()})
        rows.append(row)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_experiment(config: ExperimentConfig = CONFIG) -> dict[str, Any]:
    set_seed(config.seed)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"
    log_path.write_text("", encoding="utf-8")

    append_log(log_path, f"project={Path(__file__).resolve().parent}")
    append_log(log_path, f"data_root={config.data_root}")
    append_log(log_path, f"output_dir={output_dir}")

    if config.run_preprocess:
        append_log(log_path, "step=preprocessing")
        build_preprocessing(config)

    if config.run_dataloader_check:
        append_log(log_path, "step=dataloader_check")
        check_dataloader_once(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocess_config = PreprocessConfig(window_size=config.window_size, stride=config.stride)
    train_loader, val_loader = create_data_loaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        config=preprocess_config,
        train_max_samples=config.train_max_samples,
        val_max_samples=config.val_max_samples,
    )

    model_config = {
        "num_joints": 26,
        "coord_dim": 3,
        "angle_dim": 10,
        "hidden_dim": config.hidden_dim,
        "num_layers": config.layers,
        "num_heads": config.heads,
        "dropout": config.dropout,
        "max_frames": config.window_size,
        "num_exercise_classes": train_loader.dataset.num_exercise_classes,
        "num_phase_classes": train_loader.dataset.num_phase_classes,
        "num_error_classes": train_loader.dataset.num_error_classes,
    }
    model = STTRMultiTaskModel(**model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    append_log(log_path, f"device={device}")
    append_log(log_path, f"train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)}")
    append_log(
        log_path,
        "classes="
        f"exercise:{train_loader.dataset.num_exercise_classes}, "
        f"phase:{train_loader.dataset.num_phase_classes}, "
        f"error:{train_loader.dataset.num_error_classes}",
    )

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_record: dict[str, Any] | None = None

    write_json(output_dir / "train_config.json", asdict(config))
    write_json(output_dir / "model_config.json", model_config)

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            max_batches=config.max_train_batches,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=config.max_val_batches,
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        write_json(output_dir / "history.json", history)
        save_history_csv(output_dir / "history.csv", history)

        message = (
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_ex={val_metrics['exercise_acc']:.3f} "
            f"val_phase={val_metrics['phase_acc']:.3f} "
            f"val_error={val_metrics['error_acc']:.3f}"
        )
        append_log(log_path, message)

        checkpoint = {
            "model_name": "STTRMultiTaskModel",
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "train_config": asdict(config),
            "val_metrics": val_metrics,
            "epoch": epoch,
        }
        torch.save(checkpoint, output_dir / "last_model.pt")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_record = record
            torch.save(checkpoint, output_dir / "best_model.pt")

    summary = {
        "output_dir": str(output_dir),
        "best_val_loss": best_val_loss,
        "best_record": best_record,
        "last_record": history[-1] if history else None,
    }
    write_json(output_dir / "train_summary.json", summary)
    append_log(log_path, "training_finished=true")
    return summary


def main() -> None:
    summary = train_experiment(CONFIG)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
