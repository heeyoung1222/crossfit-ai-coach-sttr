from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from experiment_config import PROJECT_ROOT


# validation_analysis_from_code.py 실행 후 이 파일을 실행하면 Error Type별 성능을 표로 정리함.
RUN_DIR = PROJECT_ROOT / "runs" / "sttr_error_improved"
CONFUSION_CSV = RUN_DIR / "validation_analysis" / "error_confusion_matrix.csv"
OUTPUT_CSV = RUN_DIR / "validation_analysis" / "error_per_class_metrics.csv"
OUTPUT_JSON = RUN_DIR / "validation_analysis" / "error_per_class_metrics.json"


def read_confusion_matrix(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        labels = header[1:]
        rows = []
        for row in reader:
            rows.append([int(x) for x in row[1:]])
    return labels, np.asarray(rows, dtype=np.int64)


def main() -> None:
    labels, matrix = read_confusion_matrix(CONFUSION_CSV)
    results = []
    for idx, label in enumerate(labels):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        results.append(
            {
                "class_index": idx,
                "error_type": label,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    OUTPUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
