from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing_pipeline import PreprocessConfig, make_window_starts, preprocess_sample


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "preprocessing" / "dataset_manifest.csv"
DEFAULT_LABEL_MAPS = PROJECT_ROOT / "preprocessing" / "label_maps.json"


class CrossFitWindowDataset(Dataset):
    """Window-level dataset for the CrossFit ST-TR multi-task model."""

    def __init__(
        self,
        manifest_path: str | Path = DEFAULT_MANIFEST,
        label_maps_path: str | Path = DEFAULT_LABEL_MAPS,
        split: str = "Training",
        config: PreprocessConfig | None = None,
        cache_size: int = 8,
        max_samples: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.label_maps_path = Path(label_maps_path)
        self.split = split
        self.config = config or PreprocessConfig()
        self.cache_size = cache_size
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        if not self.label_maps_path.exists():
            raise FileNotFoundError(f"Label maps not found: {self.label_maps_path}")

        self.label_maps = json.loads(self.label_maps_path.read_text(encoding="utf-8"))
        manifest = pd.read_csv(self.manifest_path, encoding="utf-8-sig")
        manifest = manifest[manifest["split"] == split].reset_index(drop=True)
        if max_samples is not None:
            manifest = manifest.head(max_samples).reset_index(drop=True)
        if manifest.empty:
            raise ValueError(f"No rows found for split={split}")

        self.manifest = manifest
        self.index: list[tuple[int, int]] = []
        for sample_idx, row in self.manifest.iterrows():
            starts = make_window_starts(
                int(row["n_frames"]),
                self.config.window_size,
                self.config.stride,
                self.config.include_last_window,
            )
            self.index.extend((int(sample_idx), int(window_idx)) for window_idx in range(len(starts)))

    @property
    def num_exercise_classes(self) -> int:
        return len(self.label_maps["exercise_class_to_idx"])

    @property
    def num_phase_classes(self) -> int:
        return len(self.label_maps["phase_class_to_idx"])

    @property
    def num_error_classes(self) -> int:
        return len(self.label_maps["error_class_to_idx"])

    @property
    def feature_dim(self) -> int:
        sample = self._load_processed_sample(0)
        return int(sample["angles"].shape[-1] + sample["distance_features"].shape[-1])

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample_idx, window_idx = self.index[idx]
        processed = self._load_processed_sample(sample_idx)
        row = self.manifest.iloc[sample_idx]

        item = {
            "x": torch.from_numpy(processed["x"][window_idx]).float(),
            "angles": torch.from_numpy(
                np.concatenate(
                    [
                        processed["angles"][window_idx],
                        processed["distance_features"][window_idx],
                    ],
                    axis=-1,
                )
            ).float(),
            "distance_features": torch.from_numpy(processed["distance_features"][window_idx]).float(),
            "exercise_label": torch.tensor(processed["exercise_label"][window_idx], dtype=torch.long),
            "phase_label": torch.tensor(processed["phase_label"][window_idx], dtype=torch.long),
            "phase_sequence": torch.from_numpy(processed["phase_sequence"][window_idx]).long(),
            "error_label": torch.tensor(processed["error_label"][window_idx], dtype=torch.long),
            "window_start": torch.tensor(processed["window_starts"][window_idx], dtype=torch.long),
            "sample_id": str(row["sample_id"]),
            "motion": str(row["motion_category3"]),
            "error_type": str(row["motion_category4"]),
        }
        return item

    def _load_processed_sample(self, sample_idx: int) -> dict[str, Any]:
        if sample_idx in self._cache:
            processed = self._cache.pop(sample_idx)
            self._cache[sample_idx] = processed
            return processed

        row = self.manifest.iloc[sample_idx]
        exercise_idx = self.label_maps["exercise_class_to_idx"][row["motion_category3"]]
        error_idx = self.label_maps["error_class_to_idx"][row["motion_category4"]]
        processed = preprocess_sample(
            Path(row["csv_path"]),
            Path(row["annotation_path"]),
            int(exercise_idx),
            int(error_idx),
            self.config,
        )

        self._cache[sample_idx] = processed
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return processed


def create_data_loaders(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    label_maps_path: str | Path = DEFAULT_LABEL_MAPS,
    batch_size: int = 32,
    num_workers: int = 0,
    config: PreprocessConfig | None = None,
    train_max_samples: int | None = None,
    val_max_samples: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = CrossFitWindowDataset(
        manifest_path=manifest_path,
        label_maps_path=label_maps_path,
        split="Training",
        config=config,
        max_samples=train_max_samples,
    )
    val_dataset = CrossFitWindowDataset(
        manifest_path=manifest_path,
        label_maps_path=label_maps_path,
        split="Validation",
        config=config,
        max_samples=val_max_samples,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
    return train_loader, val_loader
