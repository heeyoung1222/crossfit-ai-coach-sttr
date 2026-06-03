from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from experiment_config import PROJECT_ROOT


MANIFEST_PATH = PROJECT_ROOT / "preprocessing" / "dataset_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "data_leakage_check"

LOGICAL_SAMPLE_COLUMNS = [
    "major_folder",
    "motion_folder",
    "error_folder",
    "level_folder",
    "actor_id",
    "set_no",
]
ACTOR_MOTION_COLUMNS = ["actor_id", "motion_category3"]


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def make_key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in manifest: {missing}")
    return df[columns].fillna("").astype(str).agg("|".join, axis=1)


def overlap_report(train_values: pd.Series, val_values: pd.Series, preview_limit: int = 30) -> dict[str, Any]:
    train_set = set(train_values.dropna().astype(str))
    val_set = set(val_values.dropna().astype(str))
    overlap = sorted(train_set & val_set)
    return {
        "count": len(overlap),
        "preview": overlap[:preview_limit],
    }


def split_label_counts(df: pd.DataFrame, column: str) -> dict[str, dict[str, int]]:
    if column not in df.columns:
        return {}
    counts = (
        df.groupby(["split", column], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["split", "count"], ascending=[True, False])
    )
    result: dict[str, dict[str, int]] = {}
    for _, row in counts.iterrows():
        split = str(row["split"])
        label = str(row[column])
        result.setdefault(split, {})[label] = int(row["count"])
    return result


def build_markdown_report(summary: dict[str, Any]) -> str:
    exact = summary["exact_overlap"]
    actor = summary["actor_overlap"]
    judgement = summary["judgement"]

    lines = [
        "# Data Split Leakage Check",
        "",
        "## Summary",
        "",
        f"- Training samples: `{summary['split_counts'].get('Training', 0)}`",
        f"- Validation samples: `{summary['split_counts'].get('Validation', 0)}`",
        f"- Leakage judgement: **{judgement}**",
        "",
        "## Exact Overlap",
        "",
        f"- sample_id overlap: `{exact['sample_id']['count']}`",
        f"- csv_path overlap: `{exact['csv_path']['count']}`",
        f"- annotation_path overlap: `{exact['annotation_path']['count']}`",
        f"- logical sample overlap: `{exact['logical_sample_key']['count']}`",
        "",
        "## Actor-Level Check",
        "",
        f"- actor_id overlap: `{actor['actor_id']['count']}`",
        f"- actor + exercise overlap: `{actor['actor_motion_key']['count']}`",
        "",
        "## Interpretation",
        "",
        "- `csv_path`, `annotation_path`, `logical sample` overlap이 0이면 같은 샘플이 Training과 Validation에 동시에 들어간 직접 누수는 발견되지 않은 것임.",
        "- `actor_id` overlap이 있으면 같은 사람이 두 split에 있을 수 있다는 뜻이며, 이는 파일 누수는 아니지만 사람별 자세 특성이 검증 성능을 쉽게 만들 수 있는 actor-level risk임.",
        "- 현재 프로젝트 성능은 독립 Test 성능이 아니라 AI Hub Validation 기준 성능임. 여러 모델 선택과 앙상블 가중치 탐색에 Validation을 사용했으므로 최종 수치는 validation-tuned 성능으로 보고하는 것이 정확함.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}. Run build_preprocessing_artifacts.py first."
        )

    df = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
    if "split" not in df.columns:
        raise KeyError("Manifest must contain a split column.")

    train = df[df["split"] == "Training"].copy()
    val = df[df["split"] == "Validation"].copy()
    if train.empty or val.empty:
        raise ValueError("Manifest must contain both Training and Validation rows.")

    train["logical_sample_key"] = make_key(train, LOGICAL_SAMPLE_COLUMNS)
    val["logical_sample_key"] = make_key(val, LOGICAL_SAMPLE_COLUMNS)
    train["actor_motion_key"] = make_key(train, ACTOR_MOTION_COLUMNS)
    val["actor_motion_key"] = make_key(val, ACTOR_MOTION_COLUMNS)

    exact_overlap = {
        "sample_id": overlap_report(train["sample_id"], val["sample_id"]),
        "csv_path": overlap_report(train["csv_path"], val["csv_path"]),
        "annotation_path": overlap_report(train["annotation_path"], val["annotation_path"]),
        "logical_sample_key": overlap_report(train["logical_sample_key"], val["logical_sample_key"]),
    }
    actor_overlap = {
        "actor_id": overlap_report(train["actor_id"], val["actor_id"], preview_limit=80),
        "actor_motion_key": overlap_report(train["actor_motion_key"], val["actor_motion_key"], preview_limit=80),
    }

    exact_overlap_count = sum(item["count"] for item in exact_overlap.values())
    if exact_overlap_count > 0:
        judgement = "직접 누수 의심"
    elif actor_overlap["actor_id"]["count"] > 0:
        judgement = "직접 샘플 누수 없음, actor-level overlap 존재"
    else:
        judgement = "직접 샘플 누수 없음, actor-level overlap도 발견되지 않음"

    summary: dict[str, Any] = {
        "manifest": str(MANIFEST_PATH),
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "exact_overlap": exact_overlap,
        "actor_overlap": actor_overlap,
        "label_counts": {
            "exercise": split_label_counts(df, "motion_category3"),
            "error": split_label_counts(df, "motion_category4"),
            "actor_level": split_label_counts(df, "actor_level"),
        },
        "judgement": judgement,
        "notes": [
            "Training/Validation split is taken from the AI Hub directory names.",
            "CrossFitWindowDataset filters manifest by split before creating window indexes.",
            "No independent Test split has been created yet.",
            "Validation was reused for model selection and ensemble search, so final scores should be reported as validation-tuned metrics.",
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT_DIR / "split_leakage_report.json", summary)
    (OUTPUT_DIR / "SPLIT_LEAKAGE_REPORT.md").write_text(build_markdown_report(summary), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
