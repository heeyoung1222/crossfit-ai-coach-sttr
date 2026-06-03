from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from experiment_config import DEFAULT_EXPERIMENT, HYPERPARAMETER_GRID, PROJECT_ROOT
from train_from_code import train_experiment


# VS Code에서 이 파일을 실행하면 아래 후보들을 순서대로 학습함.
# 빠르게 비교하려면 TUNING_EPOCHS를 작게 두고, 최종 후보만 길게 재학습하면 됨.
TUNING_EPOCHS = 8
TUNING_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "hparam_search"
USE_SMALL_SUBSET = False


def main() -> None:
    TUNING_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for candidate in HYPERPARAMETER_GRID:
        run_name = candidate["run_name"]
        output_dir = TUNING_OUTPUT_ROOT / run_name
        config = replace(
            DEFAULT_EXPERIMENT,
            run_name=run_name,
            output_dir=output_dir,
            epochs=TUNING_EPOCHS,
            lr=candidate["lr"],
            hidden_dim=candidate["hidden_dim"],
            layers=candidate["layers"],
            heads=candidate["heads"],
            dropout=candidate["dropout"],
            batch_size=candidate["batch_size"],
            run_preprocess=False,
            run_dataloader_check=False,
            train_max_samples=240 if USE_SMALL_SUBSET else None,
            val_max_samples=60 if USE_SMALL_SUBSET else None,
        )
        summary = train_experiment(config)
        best = summary.get("best_record") or {}
        row = {
            "run_name": run_name,
            "output_dir": str(output_dir),
            "best_epoch": best.get("epoch"),
            "best_val_loss": summary.get("best_val_loss"),
            "val_exercise_acc": (best.get("val") or {}).get("exercise_acc"),
            "val_phase_acc": (best.get("val") or {}).get("phase_acc"),
            "val_error_acc": (best.get("val") or {}).get("error_acc"),
            "val_error_macro_f1": (best.get("val") or {}).get("error_macro_f1"),
            **candidate,
        }
        results.append(row)

        (TUNING_OUTPUT_ROOT / "search_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        with (TUNING_OUTPUT_ROOT / "search_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print(json.dumps(results, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
