from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def default_data_root() -> Path:
    server_root = Path.home() / "jung_hy" / "data" / "02_labeling_data"
    if server_root.exists():
        return server_root
    local_root = Path(r"D:\크로스핏_동작_데이터\02_라벨링데이터")
    return local_root


@dataclass(frozen=True)
class ExperimentConfig:
    data_root: Path = default_data_root()
    run_name: str = "sttr"
    output_dir: Path = PROJECT_ROOT / "runs" / "sttr"

    seed: int = 42
    epochs: int = 30
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    hidden_dim: int = 128
    layers: int = 3
    heads: int = 4
    dropout: float = 0.1
    window_size: int = 64
    stride: int = 16
    num_workers: int = 2

    train_max_samples: int | None = None
    val_max_samples: int | None = None
    max_train_batches: int | None = None
    max_val_batches: int | None = None

    run_verify: bool = True
    run_preprocess: bool = True
    run_dataloader_check: bool = True
    run_train: bool = True
    run_eval: bool = True


DEFAULT_EXPERIMENT = ExperimentConfig()


SMOKE_EXPERIMENT = replace(
    DEFAULT_EXPERIMENT,
    run_name="sttr_smoke",
    output_dir=PROJECT_ROOT / "runs" / "sttr_smoke",
    epochs=1,
    batch_size=4,
    hidden_dim=64,
    layers=1,
    heads=4,
    train_max_samples=12,
    val_max_samples=6,
    max_train_batches=2,
    max_val_batches=2,
    num_workers=0,
)


HYPERPARAMETER_GRID = [
    {
        "run_name": "sttr_lr3e4_h128_l3",
        "lr": 3e-4,
        "hidden_dim": 128,
        "layers": 3,
        "heads": 4,
        "dropout": 0.1,
        "batch_size": 16,
    },
    {
        "run_name": "sttr_lr1e4_h128_l3",
        "lr": 1e-4,
        "hidden_dim": 128,
        "layers": 3,
        "heads": 4,
        "dropout": 0.1,
        "batch_size": 16,
    },
    {
        "run_name": "sttr_lr3e4_h192_l3",
        "lr": 3e-4,
        "hidden_dim": 192,
        "layers": 3,
        "heads": 4,
        "dropout": 0.1,
        "batch_size": 12,
    },
]
