from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from crossfit_dataset import create_data_loaders
from models import STTRMultiTaskModel
from preprocessing_pipeline import PreprocessConfig
from train_baseline import run_epoch


PROJECT_ROOT = Path(__file__).resolve().parent


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ST-TR multi-task model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-max-samples", type=int, default=None)
    parser.add_argument("--val-max-samples", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "sttr")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test settings.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.epochs = 1
        args.batch_size = 4
        args.hidden_dim = 64
        args.layers = 1
        args.heads = 4
        args.train_max_samples = 12
        args.val_max_samples = 6
        args.max_train_batches = 2
        args.max_val_batches = 2
        args.output_dir = PROJECT_ROOT / "runs" / "sttr_smoke"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PreprocessConfig(window_size=args.window_size, stride=args.stride)
    train_loader, val_loader = create_data_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        config=config,
        train_max_samples=args.train_max_samples,
        val_max_samples=args.val_max_samples,
    )

    model_config = {
        "num_joints": 26,
        "coord_dim": 3,
        "angle_dim": train_loader.dataset.feature_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.layers,
        "num_heads": args.heads,
        "dropout": args.dropout,
        "max_frames": args.window_size,
        "num_exercise_classes": train_loader.dataset.num_exercise_classes,
        "num_phase_classes": train_loader.dataset.num_phase_classes,
        "num_error_classes": train_loader.dataset.num_error_classes,
    }
    model = STTRMultiTaskModel(**model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")

    print(f"device={device}")
    print(f"train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)}")
    print(
        "classes="
        f"exercise:{train_loader.dataset.num_exercise_classes}, "
        f"phase:{train_loader.dataset.num_phase_classes}, "
        f"error:{train_loader.dataset.num_error_classes}"
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            max_batches=args.max_train_batches,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            max_batches=args.max_val_batches,
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        print(
            f"epoch={epoch} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_ex={val_metrics['exercise_acc']:.3f} "
            f"val_phase={val_metrics['phase_acc']:.3f} "
            f"val_error={val_metrics['error_acc']:.3f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_name": "STTRMultiTaskModel",
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "train_config": serializable_config(args),
                    "val_metrics": val_metrics,
                },
                args.output_dir / "best_model.pt",
            )

    (args.output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "train_config.json").write_text(
        json.dumps(serializable_config(args), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved={args.output_dir}")


if __name__ == "__main__":
    main()
