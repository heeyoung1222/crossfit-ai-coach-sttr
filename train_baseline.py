from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from crossfit_dataset import create_data_loaders
from models import TemporalTransformerBaseline
from preprocessing_pipeline import PreprocessConfig


PROJECT_ROOT = Path(__file__).resolve().parent


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline multi-task temporal transformer.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-max-samples", type=int, default=None)
    parser.add_argument("--val-max-samples", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "baseline")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test settings.")
    return parser.parse_args()


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def compute_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], criterion: nn.Module) -> tuple[torch.Tensor, dict[str, float]]:
    exercise_loss = criterion(outputs["exercise"], batch["exercise_label"])
    phase_loss = criterion(outputs["phase"], batch["phase_label"])
    error_loss = criterion(outputs["error"], batch["error_label"])
    loss = exercise_loss + phase_loss + error_loss
    return loss, {
        "exercise_loss": float(exercise_loss.detach().cpu()),
        "phase_loss": float(phase_loss.detach().cpu()),
        "error_loss": float(error_loss.detach().cpu()),
    }


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == target).float().mean().detach().cpu())


def macro_f1_from_logits(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    pred = logits.argmax(dim=1).detach().cpu()
    target = target.detach().cpu()
    f1_values: list[float] = []
    for cls in range(num_classes):
        tp = int(((pred == cls) & (target == cls)).sum())
        fp = int(((pred == cls) & (target != cls)).sum())
        fn = int(((pred != cls) & (target == cls)).sum())
        if tp == 0 and fp == 0 and fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + recall == 0:
            f1_values.append(0.0)
        else:
            f1_values.append(2 * precision * recall / (precision + recall))
    return float(sum(f1_values) / max(len(f1_values), 1))


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {
        "loss": 0.0,
        "exercise_acc": 0.0,
        "phase_acc": 0.0,
        "error_acc": 0.0,
        "error_macro_f1": 0.0,
    }
    batches = 0

    for batch_idx, batch in enumerate(loader, 1):
        if max_batches is not None and batch_idx > max_batches:
            break
        batch = move_batch(batch, device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            outputs = model(batch["x"], batch["angles"])
            loss, _ = compute_loss(outputs, batch, criterion)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        totals["loss"] += float(loss.detach().cpu())
        totals["exercise_acc"] += accuracy(outputs["exercise"], batch["exercise_label"])
        totals["phase_acc"] += accuracy(outputs["phase"], batch["phase_label"])
        totals["error_acc"] += accuracy(outputs["error"], batch["error_label"])
        totals["error_macro_f1"] += macro_f1_from_logits(
            outputs["error"], batch["error_label"], loader.dataset.num_error_classes
        )
        batches += 1

    return {key: value / max(batches, 1) for key, value in totals.items()} | {"batches": float(batches)}


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.epochs = 1
        args.batch_size = 8
        args.train_max_samples = 24
        args.val_max_samples = 8
        args.max_train_batches = 3
        args.max_val_batches = 2
        args.output_dir = PROJECT_ROOT / "runs" / "baseline_smoke"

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

    model = TemporalTransformerBaseline(
        angle_dim=model_config["angle_dim"],
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
        num_heads=args.heads,
        dropout=args.dropout,
        max_frames=args.window_size,
        num_exercise_classes=train_loader.dataset.num_exercise_classes,
        num_phase_classes=train_loader.dataset.num_phase_classes,
        num_error_classes=train_loader.dataset.num_error_classes,
    ).to(device)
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
            model, train_loader, criterion, device, optimizer, max_batches=args.max_train_batches
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, device, optimizer=None, max_batches=args.max_val_batches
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
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "config": serializable_config(args),
                    "val_metrics": val_metrics,
                },
                args.output_dir / "best_model.pt",
            )

    (args.output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved={args.output_dir}")


if __name__ == "__main__":
    main()
