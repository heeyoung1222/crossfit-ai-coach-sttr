from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from crossfit_dataset import CrossFitWindowDataset
from evaluate_model import build_model, infer_model_kind
from preprocessing_pipeline import PreprocessConfig


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def macro_f1_score(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> float:
    scores: list[float] = []
    for cls in range(num_classes):
        tp = float(((preds == cls) & (targets == cls)).sum())
        fp = float(((preds == cls) & (targets != cls)).sum())
        fn = float(((preds != cls) & (targets == cls)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1e-12)
        recall = tp / max(tp + fn, 1e-12)
        scores.append(2.0 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(scores)) if scores else 0.0


def classification_metrics(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> dict[str, float]:
    return {
        "accuracy": float((preds == targets).mean()),
        "macro_f1": macro_f1_score(targets, preds, num_classes),
    }


def topk_accuracy(logits: np.ndarray, targets: np.ndarray, k: int) -> float:
    topk = np.argsort(logits, axis=1)[:, -k:]
    return float(np.mean([int(target) in row for target, row in zip(targets, topk)]))


def execution_phase_index(label_maps: dict[str, Any]) -> int:
    phase_map = label_maps.get("phase_class_to_idx", {})
    for name, idx in phase_map.items():
        text = str(name)
        if "수행" in text or "Execution" in text:
            return int(idx)
    return int(phase_map.get("Execution", phase_map.get("execution", 1)))


def create_split_loader(
    split: str,
    batch_size: int,
    num_workers: int,
    window_size: int,
    stride: int,
) -> DataLoader:
    dataset = CrossFitWindowDataset(
        split=split,
        config=PreprocessConfig(window_size=window_size, stride=stride),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def collect_logits_with_meta(
    checkpoint_path: Path,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kind = infer_model_kind(checkpoint, "auto")
    model = build_model(model_kind, checkpoint, loader).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits: dict[str, list[np.ndarray]] = {"exercise": [], "phase": [], "error": []}
    targets: dict[str, list[np.ndarray]] = {"exercise": [], "phase": [], "error": []}
    sample_ids: list[str] = []

    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["x"].to(device), batch["angles"].to(device))
            for key, label_key in [
                ("exercise", "exercise_label"),
                ("phase", "phase_label"),
                ("error", "error_label"),
            ]:
                logits[key].append(outputs[key].detach().cpu().numpy())
                targets[key].append(batch[label_key].detach().cpu().numpy())
            sample_ids.extend([str(value) for value in batch["sample_id"]])

    return (
        {key: np.concatenate(value, axis=0) for key, value in logits.items()},
        {key: np.concatenate(value, axis=0) for key, value in targets.items()},
        np.asarray(sample_ids),
        model_kind,
    )


def sample_groups(sample_ids: np.ndarray) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, sample_id in enumerate(sample_ids):
        grouped[str(sample_id)].append(idx)
    return dict(grouped)


def sample_targets(targets: np.ndarray, sample_ids: np.ndarray) -> tuple[np.ndarray, list[str]]:
    groups = sample_groups(sample_ids)
    ordered_ids = sorted(groups)
    y = np.asarray([int(targets[groups[sample_id][0]]) for sample_id in ordered_ids], dtype=np.int64)
    return y, ordered_ids


def choose_indices(
    indices: list[int],
    phase_logits: np.ndarray,
    error_logits: np.ndarray,
    exec_idx: int,
    strategy: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    idx = np.asarray(indices, dtype=np.int64)
    phase_prob = softmax_np(phase_logits[idx])
    error_prob = softmax_np(error_logits[idx])
    exec_prob = phase_prob[:, exec_idx]
    phase_pred = phase_logits[idx].argmax(axis=1)
    error_sorted = np.sort(error_prob, axis=1)
    error_margin = error_sorted[:, -1] - error_sorted[:, -2]

    if strategy.startswith("pred_exec"):
        selected = idx[phase_pred == exec_idx]
        return (selected if selected.size else idx), None

    if strategy.startswith("top_phase_"):
        ratio = float(strategy.split("_")[-1]) / 100.0
        keep = max(1, int(np.ceil(len(idx) * ratio)))
        order = np.argsort(exec_prob)[-keep:]
        return idx[order], None

    if strategy == "phase_weighted":
        return idx, exec_prob + 1e-6

    if strategy == "phase_error_conf_weighted":
        return idx, exec_prob * (error_margin + 1e-6) + 1e-6

    return idx, None


def aggregate_error_predictions(
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    sample_ids: np.ndarray,
    exec_idx: int,
    strategy: str,
    use_prob: bool,
) -> tuple[np.ndarray, np.ndarray]:
    groups = sample_groups(sample_ids)
    preds: list[int] = []
    y_true: list[int] = []
    for sample_id in sorted(groups):
        base_indices = groups[sample_id]
        selected, weights = choose_indices(
            base_indices,
            logits["phase"],
            logits["error"],
            exec_idx,
            strategy,
        )
        values = softmax_np(logits["error"][selected]) if use_prob else logits["error"][selected]
        if weights is not None:
            weights = weights.astype(np.float64)
            weights = weights / max(float(weights.sum()), 1e-12)
            pooled = (values * weights[:, None]).sum(axis=0)
        elif strategy.endswith("_max"):
            pooled = values.max(axis=0)
        else:
            pooled = values.mean(axis=0)
        preds.append(int(pooled.argmax()))
        y_true.append(int(targets["error"][base_indices[0]]))
    return np.asarray(preds, dtype=np.int64), np.asarray(y_true, dtype=np.int64)


def evaluate_aggregation_strategies(
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    sample_ids: np.ndarray,
    exec_idx: int,
    num_error_classes: int,
) -> list[dict[str, Any]]:
    strategies = [
        ("all", False),
        ("all", True),
        ("pred_exec", False),
        ("pred_exec", True),
        ("phase_weighted", False),
        ("phase_weighted", True),
        ("phase_error_conf_weighted", True),
        ("top_phase_75", True),
        ("top_phase_50", True),
        ("top_phase_35", True),
        ("top_phase_25", True),
    ]
    results: list[dict[str, Any]] = []
    for strategy, use_prob in strategies:
        preds, y_true = aggregate_error_predictions(
            logits,
            targets,
            sample_ids,
            exec_idx,
            strategy,
            use_prob,
        )
        metrics = classification_metrics(preds, y_true, num_error_classes)
        results.append(
            {
                "strategy": strategy,
                "pooling_space": "probability" if use_prob else "logit",
                **metrics,
            }
        )
    results.sort(key=lambda item: (item["macro_f1"], item["accuracy"]), reverse=True)
    return results


def build_sample_error_features(
    logits: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    sample_ids: np.ndarray,
    exec_idx: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    groups = sample_groups(sample_ids)
    features: list[np.ndarray] = []
    y_true: list[int] = []
    ordered_ids = sorted(groups)
    for sample_id in ordered_ids:
        idx = np.asarray(groups[sample_id], dtype=np.int64)
        error_logits = logits["error"][idx]
        phase_logits = logits["phase"][idx]
        exercise_logits = logits["exercise"][idx]
        error_prob = softmax_np(error_logits)
        phase_prob = softmax_np(phase_logits)
        exercise_prob = softmax_np(exercise_logits)
        phase_pred = phase_logits.argmax(axis=1)
        exec_mask = phase_pred == exec_idx
        exec_idx_arr = idx[exec_mask] if exec_mask.any() else idx
        local_exec = np.isin(idx, exec_idx_arr)

        exec_error_logits = error_logits[local_exec]
        exec_error_prob = error_prob[local_exec]
        exec_phase_prob = phase_prob[:, exec_idx]
        error_sorted = np.sort(error_prob, axis=1)
        error_margin = error_sorted[:, -1] - error_sorted[:, -2]
        stats = np.asarray(
            [
                len(idx) / 32.0,
                float(exec_mask.mean()),
                float(exec_phase_prob.mean()),
                float(exec_phase_prob.max()),
                float(exec_phase_prob.std()),
                float(error_prob.max(axis=1).mean()),
                float(error_margin.mean()),
                float(error_margin.max()),
            ],
            dtype=np.float32,
        )
        feature = np.concatenate(
            [
                error_logits.mean(axis=0),
                error_logits.std(axis=0),
                error_logits.max(axis=0),
                error_prob.mean(axis=0),
                exec_error_logits.mean(axis=0),
                exec_error_logits.std(axis=0),
                exec_error_logits.max(axis=0),
                exec_error_prob.mean(axis=0),
                phase_prob.mean(axis=0),
                phase_prob.max(axis=0),
                exercise_prob.mean(axis=0),
                exercise_prob.max(axis=0),
                stats,
            ]
        ).astype(np.float32)
        features.append(feature)
        y_true.append(int(targets["error"][idx[0]]))
    return np.vstack(features), np.asarray(y_true, dtype=np.int64), ordered_ids
