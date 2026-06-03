from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from preprocessing_pipeline import (
    EXERCISE_ORDER,
    PHASE_CLASS_TO_IDX,
    PreprocessConfig,
    infer_joint_names,
    preprocess_sample,
    read_annotation,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(r"D:\크로스핏_동작_데이터\02_라벨링데이터")
OUT_DIR = PROJECT_ROOT / "preprocessing"
MANIFEST_PATH = OUT_DIR / "dataset_manifest.csv"
LABEL_MAP_PATH = OUT_DIR / "label_maps.json"
CONFIG_PATH = OUT_DIR / "preprocessing_config.json"
SAMPLE_NPZ_PATH = OUT_DIR / "sample_preprocessed_windows.npz"
PIPELINE_DOC_PATH = OUT_DIR / "PREPROCESSING_PIPELINE.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CrossFit preprocessing artifacts.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset labeling root containing Training and Validation directories.",
    )
    return parser.parse_args()


def discover_data_root(data_root: Path | None = None) -> Path:
    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(data_root)

    env_root = os.environ.get("CROSSFIT_DATA_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    candidates.extend(
        [
            DEFAULT_DATA_ROOT,
            Path.home() / "data" / "02_라벨링데이터",
            Path.home() / "data" / "crossfit" / "02_라벨링데이터",
            Path("/data/crossfit/02_라벨링데이터"),
        ]
    )
    for candidate in candidates:
        if (candidate / "Training").exists() and (candidate / "Validation").exists():
            return candidate

    d_drive = Path("D:/")
    candidates = list(d_drive.glob("*/02_*")) if d_drive.exists() else []
    for candidate in candidates:
        if (candidate / "Training").exists() and (candidate / "Validation").exists():
            return candidate
    if not candidates:
        raise FileNotFoundError("Could not find crossfit labeling data root.")
    raise FileNotFoundError(
        "Could not find crossfit labeling data root. "
        "Pass --data-root or set CROSSFIT_DATA_ROOT."
    )


def count_csv_rows(csv_path: Path) -> int:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return max(sum(1 for _ in f) - 1, 0)


def read_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def parse_sample_path(split_dir: Path, csv_path: Path) -> dict[str, str]:
    rel = csv_path.relative_to(split_dir)
    return {
        "major_folder": rel.parts[0],
        "motion_folder": rel.parts[1],
        "error_folder": rel.parts[2],
        "level_folder": rel.parts[3],
        "actor_id": rel.parts[4],
        "set_no": rel.parts[5],
    }


def collect_manifest(data_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    reference_joints: list[str] | None = None

    for split in ["Training", "Validation"]:
        split_dir = data_root / split
        if not split_dir.exists():
            continue

        for csv_path in sorted(split_dir.rglob("3d_points.csv")):
            meta = parse_sample_path(split_dir, csv_path)
            json_path = csv_path.parent / "camera0" / "video" / "annotation.json"
            if not json_path.exists():
                continue

            header = read_header(csv_path)
            joint_names = infer_joint_names(header)
            if reference_joints is None:
                reference_joints = joint_names
            elif joint_names != reference_joints:
                raise ValueError(f"Joint schema mismatch at {csv_path}")

            ann_data = read_annotation(json_path)
            ann = ann_data["annotations"][0]
            actor = ann_data.get("actor", {})
            n_frames = count_csv_rows(csv_path)
            sample_id = f"{split}_{meta['motion_folder']}_{meta['error_folder']}_{meta['level_folder']}_{meta['actor_id']}_{meta['set_no']}"

            rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    **meta,
                    "csv_path": str(csv_path),
                    "annotation_path": str(json_path),
                    "n_frames": n_frames,
                    "start_frame": ann["start_frame"],
                    "end_frame": ann["end_frame"],
                    "motion_category2": ann["motion_category2"],
                    "motion_category3": ann["motion_category3"],
                    "motion_category4": ann["motion_category4"],
                    "actor_level": actor.get("actor_level"),
                    "actor_height": actor.get("actor_height"),
                    "actor_gender": actor.get("actor_gender"),
                    "actor_age": actor.get("actor_age"),
                }
            )

    if reference_joints is None:
        raise FileNotFoundError("No valid 3d_points.csv samples found.")
    return rows, reference_joints


def build_label_maps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    observed_exercises = {r["motion_category3"] for r in rows}
    exercise_classes = [x for x in EXERCISE_ORDER if x in observed_exercises]
    exercise_classes += sorted(observed_exercises - set(exercise_classes))

    error_classes = ["정상"] + sorted({r["motion_category4"] for r in rows if r["motion_category4"] != "정상"})

    return {
        "exercise_class_to_idx": {name: i for i, name in enumerate(exercise_classes)},
        "idx_to_exercise_class": {str(i): name for i, name in enumerate(exercise_classes)},
        "phase_class_to_idx": PHASE_CLASS_TO_IDX,
        "idx_to_phase_class": {str(v): k for k, v in PHASE_CLASS_TO_IDX.items()},
        "error_class_to_idx": {name: i for i, name in enumerate(error_classes)},
        "idx_to_error_class": {str(i): name for i, name in enumerate(error_classes)},
    }


def write_csv_manifest(rows: list[dict[str, Any]]) -> None:
    with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_sample_npz(rows: list[dict[str, Any]], label_maps: dict[str, Any], config: PreprocessConfig) -> dict[str, Any]:
    first = rows[0]
    exercise_idx = label_maps["exercise_class_to_idx"][first["motion_category3"]]
    error_idx = label_maps["error_class_to_idx"][first["motion_category4"]]
    processed = preprocess_sample(
        Path(first["csv_path"]),
        Path(first["annotation_path"]),
        exercise_idx,
        error_idx,
        config,
    )
    np.savez_compressed(SAMPLE_NPZ_PATH, **processed)
    return {
        "sample_id": first["sample_id"],
        "x_shape": list(processed["x"].shape),
        "angles_shape": list(processed["angles"].shape),
        "phase_sequence_shape": list(processed["phase_sequence"].shape),
        "window_count": int(processed["x"].shape[0]),
        "joint_count": int(processed["x"].shape[2]),
        "coord_dim": int(processed["x"].shape[3]),
        "angle_count": int(processed["angles"].shape[2]),
        "window_size": config.window_size,
        "stride": config.stride,
    }


def write_pipeline_doc(
    data_root: Path,
    rows: list[dict[str, Any]],
    joint_names: list[str],
    label_maps: dict[str, Any],
    sample_summary: dict[str, Any],
    config: PreprocessConfig,
) -> None:
    split_counts: dict[str, int] = {}
    for row in rows:
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1

    lines = [
        "# 전처리 파이프라인 확정안",
        "",
        "## 1. 입력 스키마",
        "",
        f"- 데이터 루트: `{data_root}`",
        f"- 실제 관절 수: `{len(joint_names)}`개",
        f"- 좌표 피처 수: `{len(joint_names) * 3}`개",
        f"- 입력 좌표 텐서: `[frames, {len(joint_names)}, 3]`",
        f"- 관절 목록: `{', '.join(joint_names)}`",
        "",
        "## 2. 라벨 정의",
        "",
        "- Exercise label: `motion_category3` 사용",
        "- Error label: `motion_category4` 사용, `정상`을 0번 클래스로 고정",
        "- Phase label: `start_frame~end_frame`은 `수행`, 이전은 `준비`, 이후는 `복귀`",
        "- Window phase label: window 내부 frame phase의 majority vote 사용",
        "",
        "## 3. 좌표 전처리",
        "",
        "- 결측값: forward-fill 후 backward-fill, 남은 결측은 0으로 대체",
        "- 중심 정규화: `Hip` 좌표를 원점으로 이동",
        "- scale 정규화: `Neck-Hip` 거리의 median을 기본 body scale로 사용",
        "- 관절각도: 무릎, 팔꿈치, 고관절, 어깨, 발목 총 10개 angle feature 계산",
        "- angle feature 단위: `angle / pi`, 범위는 대략 0~1",
        "",
        "## 4. 슬라이딩 윈도우",
        "",
        f"- window_size: `{config.window_size}` frames",
        f"- stride: `{config.stride}` frames",
        "- 마지막 구간이 stride에 맞지 않으면 end-aligned window 추가",
        "- 최종 좌표 입력: `[num_windows, 64, 26, 3]`",
        "- 최종 각도 입력: `[num_windows, 64, 10]`",
        "",
        "## 5. 모델 입력/출력 확정",
        "",
        "- `x`: normalized 3D coordinates, shape `[B, T, J, 3]`",
        "- `angles`: selected joint angle features, shape `[B, T, A]`",
        "- `exercise_label`: sequence-level 9-class label",
        "- `phase_label`: sequence-level 3-class label",
        "- `phase_sequence`: frame-level phase label, auxiliary analysis용",
        "- `error_label`: sequence-level normal/error-type label",
        "",
        "## 6. 생성된 산출물",
        "",
        f"- manifest: `{MANIFEST_PATH}`",
        f"- label maps: `{LABEL_MAP_PATH}`",
        f"- config: `{CONFIG_PATH}`",
        f"- sample npz: `{SAMPLE_NPZ_PATH}`",
        "",
        "## 7. 현재 스캔 요약",
        "",
        f"- 전체 샘플 수: `{len(rows)}`",
        f"- split별 샘플 수: `{split_counts}`",
        f"- exercise classes: `{len(label_maps['exercise_class_to_idx'])}`",
        f"- error classes: `{len(label_maps['error_class_to_idx'])}`",
        f"- sample processed shape: `{sample_summary}`",
        "",
        "## 8. 확정 사항",
        "",
        "- 실제 데이터 기준으로 `36 joints`가 아니라 `26 joints`를 사용함.",
        "- 전처리 코드는 고정 컬럼 수를 가정하지 않고 CSV header에서 관절 스키마를 자동 추출함.",
        "- 첫 학습은 좌표 텐서 중심으로 진행하고, angle feature는 별도 입력 branch 또는 late fusion에 사용함.",
    ]
    PIPELINE_DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    data_root = discover_data_root(args.data_root)
    config = PreprocessConfig()
    rows, joint_names = collect_manifest(data_root)
    label_maps = build_label_maps(rows)

    write_csv_manifest(rows)
    write_json(LABEL_MAP_PATH, label_maps)
    write_json(CONFIG_PATH, asdict(config) | {"joint_names": joint_names})
    sample_summary = write_sample_npz(rows, label_maps, config)
    write_pipeline_doc(data_root, rows, joint_names, label_maps, sample_summary, config)

    print(f"data_root={data_root}")
    print(f"samples={len(rows)}")
    print(f"joints={len(joint_names)}")
    print(f"exercise_classes={len(label_maps['exercise_class_to_idx'])}")
    print(f"error_classes={len(label_maps['error_class_to_idx'])}")
    print(f"manifest={MANIFEST_PATH}")
    print(f"label_maps={LABEL_MAP_PATH}")
    print(f"sample_npz={SAMPLE_NPZ_PATH}")
    print(f"sample_summary={sample_summary}")


if __name__ == "__main__":
    main()
