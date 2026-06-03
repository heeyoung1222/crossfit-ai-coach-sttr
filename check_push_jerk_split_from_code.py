from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from experiment_config import PROJECT_ROOT


MANIFEST_PATH = PROJECT_ROOT / "preprocessing" / "dataset_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "push_jerk_split_check"
PUSH_JERK_CLASSES = ["푸쉬프레스", "저크프레스"]
LOGICAL_COLUMNS = ["major_folder", "motion_folder", "error_folder", "level_folder", "actor_id", "set_no"]


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def make_key(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return df[columns].fillna("").astype(str).agg("|".join, axis=1)


def overlap(a: pd.Series, b: pd.Series, limit: int = 30) -> dict[str, Any]:
    a_set = set(a.dropna().astype(str))
    b_set = set(b.dropna().astype(str))
    values = sorted(a_set & b_set)
    return {"count": len(values), "preview": values[:limit]}


def split_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    counts = df.groupby(["split", "motion_category3"]).size().reset_index(name="count")
    for _, row in counts.iterrows():
        result.setdefault(str(row["split"]), {})[str(row["motion_category3"])] = int(row["count"])
    return result


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    df = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
    pair_df = df[df["motion_category3"].isin(PUSH_JERK_CLASSES)].copy()
    if pair_df.empty:
        raise RuntimeError("No push/jerk rows found in manifest.")

    train = pair_df[pair_df["split"] == "Training"].copy()
    val = pair_df[pair_df["split"] == "Validation"].copy()
    train["logical_key"] = make_key(train, LOGICAL_COLUMNS)
    val["logical_key"] = make_key(val, LOGICAL_COLUMNS)
    train["actor_motion_key"] = make_key(train, ["actor_id", "motion_category3"])
    val["actor_motion_key"] = make_key(val, ["actor_id", "motion_category3"])

    exact_overlap = {
        "sample_id": overlap(train["sample_id"], val["sample_id"]),
        "csv_path": overlap(train["csv_path"], val["csv_path"]),
        "annotation_path": overlap(train["annotation_path"], val["annotation_path"]),
        "logical_key": overlap(train["logical_key"], val["logical_key"]),
    }
    actor_overlap = {
        "actor_id": overlap(train["actor_id"], val["actor_id"], limit=80),
        "actor_motion_key": overlap(train["actor_motion_key"], val["actor_motion_key"], limit=80),
    }
    exact_count = sum(item["count"] for item in exact_overlap.values())
    if exact_count > 0:
        judgement = "직접 샘플 누수 의심"
    elif actor_overlap["actor_id"]["count"] > 0:
        judgement = "직접 샘플 누수 없음, actor-level overlap 존재"
    else:
        judgement = "직접 샘플 누수 없음, actor-level overlap도 없음"

    summary = {
        "manifest": str(MANIFEST_PATH),
        "classes": PUSH_JERK_CLASSES,
        "split_counts": split_counts(pair_df),
        "exact_overlap": exact_overlap,
        "actor_overlap": actor_overlap,
        "judgement": judgement,
        "notes": [
            "Training/Validation split is inherited from AI Hub folders.",
            "train_push_jerk_sample_head_from_code.py further splits official Validation into calibration and holdout.",
            "Calibration is used for early stopping; holdout is not used for model selection.",
            "Actor overlap is not direct file leakage, but it can make validation easier than a fully actor-disjoint test.",
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT_DIR / "push_jerk_split_report.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
