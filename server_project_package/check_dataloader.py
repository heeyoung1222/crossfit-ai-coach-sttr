from __future__ import annotations

import torch

from crossfit_dataset import CrossFitWindowDataset, create_data_loaders
from preprocessing_pipeline import PreprocessConfig


def check_batch(batch: dict[str, object], dataset: CrossFitWindowDataset) -> None:
    x = batch["x"]
    angles = batch["angles"]
    exercise_label = batch["exercise_label"]
    phase_label = batch["phase_label"]
    phase_sequence = batch["phase_sequence"]
    error_label = batch["error_label"]

    assert isinstance(x, torch.Tensor)
    assert isinstance(angles, torch.Tensor)
    assert x.ndim == 4, x.shape
    assert angles.ndim == 3, angles.shape
    assert x.shape[1:] == (64, 26, 3), x.shape
    assert angles.shape[1:] == (64, 10), angles.shape
    assert exercise_label.ndim == 1
    assert phase_label.ndim == 1
    assert phase_sequence.shape == (x.shape[0], 64)
    assert error_label.ndim == 1
    assert torch.isfinite(x).all()
    assert torch.isfinite(angles).all()
    assert int(exercise_label.min()) >= 0
    assert int(exercise_label.max()) < dataset.num_exercise_classes
    assert int(phase_label.min()) >= 0
    assert int(phase_label.max()) < dataset.num_phase_classes
    assert int(phase_sequence.min()) >= 0
    assert int(phase_sequence.max()) < dataset.num_phase_classes
    assert int(error_label.min()) >= 0
    assert int(error_label.max()) < dataset.num_error_classes


def main() -> None:
    config = PreprocessConfig(window_size=64, stride=16)
    train_loader, val_loader = create_data_loaders(
        batch_size=8,
        num_workers=0,
        config=config,
        train_max_samples=12,
        val_max_samples=6,
    )
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset

    print("train_samples", len(train_dataset.manifest))
    print("train_windows", len(train_dataset))
    print("val_samples", len(val_dataset.manifest))
    print("val_windows", len(val_dataset))
    print("exercise_classes", train_dataset.num_exercise_classes)
    print("phase_classes", train_dataset.num_phase_classes)
    print("error_classes", train_dataset.num_error_classes)

    first_item = train_dataset[0]
    print("first_item_x", tuple(first_item["x"].shape))
    print("first_item_angles", tuple(first_item["angles"].shape))
    print("first_item_labels", int(first_item["exercise_label"]), int(first_item["phase_label"]), int(first_item["error_label"]))
    print("first_item_meta", first_item["sample_id"], first_item["motion"], first_item["error_type"])

    train_batch = next(iter(train_loader))
    check_batch(train_batch, train_dataset)
    print("train_batch_x", tuple(train_batch["x"].shape))
    print("train_batch_angles", tuple(train_batch["angles"].shape))
    print("train_batch_exercise_labels", train_batch["exercise_label"].tolist())
    print("train_batch_phase_labels", train_batch["phase_label"].tolist())
    print("train_batch_error_labels", train_batch["error_label"].tolist())

    val_batch = next(iter(val_loader))
    check_batch(val_batch, val_dataset)
    print("val_batch_x", tuple(val_batch["x"].shape))
    print("val_batch_angles", tuple(val_batch["angles"].shape))
    print("PASS dataloader smoke test")


if __name__ == "__main__":
    main()
