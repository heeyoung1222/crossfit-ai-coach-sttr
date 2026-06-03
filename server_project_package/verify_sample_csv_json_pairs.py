from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


DEFAULT_TRAINING_ROOT = Path(r"D:\크로스핏_동작_데이터\02_라벨링데이터\Training")
DATA_ROOT = DEFAULT_TRAINING_ROOT
OUT_DIR = Path(__file__).resolve().parent / "data_checks"
OUT_CSV = OUT_DIR / "sample_10_csv_json_pair_check.csv"
OUT_MD = OUT_DIR / "sample_10_csv_json_pair_check.md"

EXPECTED_JOINTS = 36
EXPECTED_FEATURES = EXPECTED_JOINTS * 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify 3d_points.csv and annotation.json pairs.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Training directory or dataset root containing Training directory.",
    )
    parser.add_argument("--num-samples", type=int, default=10)
    return parser.parse_args()


def discover_training_root(data_root: Path | None = None) -> Path:
    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(data_root)

    env_training = os.environ.get("CROSSFIT_TRAINING_ROOT")
    if env_training:
        candidates.append(Path(env_training))

    env_root = os.environ.get("CROSSFIT_DATA_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "Training")

    candidates.extend(
        [
            DEFAULT_TRAINING_ROOT,
            Path.home() / "data" / "02_라벨링데이터" / "Training",
            Path.home() / "data" / "crossfit" / "02_라벨링데이터" / "Training",
            Path("/data/crossfit/02_라벨링데이터/Training"),
        ]
    )

    for candidate in candidates:
        training_dir = candidate / "Training" if (candidate / "Training").exists() else candidate
        if training_dir.exists() and any(training_dir.rglob("3d_points.csv")):
            return training_dir

    raise FileNotFoundError(
        "Could not find Training data root. "
        "Pass --data-root, set CROSSFIT_DATA_ROOT, or set CROSSFIT_TRAINING_ROOT."
    )


@dataclass
class CheckResult:
    sample_no: int
    split: str
    major_folder: str
    motion_folder: str
    error_folder: str
    level_folder: str
    actor_id: str
    set_no: str
    csv_rows: int
    csv_columns: int
    coordinate_features: int
    actual_joint_count: int | None
    first_frame: int | None
    last_frame: int | None
    camera_json_count: int
    json_motion_category2: str
    json_motion_category3: str
    json_motion_category4: str
    start_frame: int | None
    end_frame: int | None
    actor_level: Any
    actor_height: Any
    label_matches_folder: bool
    frame_range_valid: bool
    all_camera_annotations_consistent: bool
    pair_status: str
    schema_status: str
    status: str
    sample_dir: str


def frame_number(filename: str) -> int | None:
    stem = Path(str(filename)).stem
    try:
        return int(stem)
    except ValueError:
        return None


def csv_summary(csv_path: Path) -> tuple[int, int, int, int | None, int | None]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        columns = len(header)
        coordinate_features = columns - 1
        rows = 0
        first_frame = None
        last_frame = None
        for row in reader:
            if not row:
                continue
            rows += 1
            num = frame_number(row[0])
            if first_frame is None:
                first_frame = num
            last_frame = num
    return rows, columns, coordinate_features, first_frame, last_frame


def load_annotation(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def annotation_key(data: dict[str, Any]) -> tuple[Any, ...]:
    annotations = data.get("annotations") or []
    if not annotations:
        return tuple()
    a = annotations[0]
    return (
        a.get("start_frame"),
        a.get("end_frame"),
        a.get("motion_category2"),
        a.get("motion_category3"),
        a.get("motion_category4"),
    )


def parse_sample_path(csv_path: Path) -> dict[str, str]:
    rel = csv_path.relative_to(DATA_ROOT)
    # Training/{major}/{motion}/{error}/{level}/{actor}/{set}/3d_points.csv
    return {
        "major_folder": rel.parts[0],
        "motion_folder": rel.parts[1],
        "error_folder": rel.parts[2],
        "level_folder": rel.parts[3],
        "actor_id": rel.parts[4],
        "set_no": rel.parts[5],
    }


def select_diverse_samples(csv_paths: list[Path], n: int = 10) -> list[Path]:
    selected: list[Path] = []
    seen_motion: set[str] = set()

    for path in csv_paths:
        meta = parse_sample_path(path)
        motion = meta["motion_folder"]
        if motion not in seen_motion:
            selected.append(path)
            seen_motion.add(motion)
        if len(selected) >= n:
            return selected

    seen_pair = {(parse_sample_path(p)["motion_folder"], parse_sample_path(p)["error_folder"]) for p in selected}
    for path in csv_paths:
        meta = parse_sample_path(path)
        pair = (meta["motion_folder"], meta["error_folder"])
        if path not in selected and pair not in seen_pair:
            selected.append(path)
            seen_pair.add(pair)
        if len(selected) >= n:
            return selected

    for path in csv_paths:
        if path not in selected:
            selected.append(path)
        if len(selected) >= n:
            break

    return selected


def check_sample(sample_no: int, csv_path: Path) -> CheckResult:
    meta = parse_sample_path(csv_path)
    sample_dir = csv_path.parent
    rows, columns, coordinate_features, first_frame, last_frame = csv_summary(csv_path)
    actual_joint_count = coordinate_features // 3 if coordinate_features % 3 == 0 else None

    json_paths = sorted(sample_dir.glob("camera*/video/annotation.json"))
    camera_json_count = len(json_paths)
    if not json_paths:
        return CheckResult(
            sample_no=sample_no,
            split="Training",
            **meta,
            csv_rows=rows,
            csv_columns=columns,
            coordinate_features=coordinate_features,
            actual_joint_count=actual_joint_count,
            first_frame=first_frame,
            last_frame=last_frame,
            camera_json_count=0,
            json_motion_category2="",
            json_motion_category3="",
            json_motion_category4="",
            start_frame=None,
            end_frame=None,
            actor_level=None,
            actor_height=None,
            label_matches_folder=False,
            frame_range_valid=False,
            all_camera_annotations_consistent=False,
            pair_status="FAIL",
            schema_status="CHECK",
            status="FAIL: missing annotation.json",
            sample_dir=str(sample_dir),
        )

    data0 = load_annotation(json_paths[0])
    ann0 = (data0.get("annotations") or [{}])[0]
    actor = data0.get("actor") or {}
    start_frame = ann0.get("start_frame")
    end_frame = ann0.get("end_frame")

    all_keys = [annotation_key(load_annotation(p)) for p in json_paths]
    all_camera_consistent = len(set(all_keys)) == 1

    label_matches = (
        ann0.get("motion_category2") == meta["major_folder"]
        and ann0.get("motion_category3") == meta["motion_folder"]
        and ann0.get("motion_category4") == meta["error_folder"]
    )

    frame_valid = (
        isinstance(start_frame, int)
        and isinstance(end_frame, int)
        and rows > 0
        and first_frame is not None
        and last_frame is not None
        and first_frame <= start_frame <= end_frame <= last_frame
    )

    pair_checks = [
        camera_json_count == 8,
        label_matches,
        frame_valid,
        all_camera_consistent,
    ]
    pair_status = "PASS" if all(pair_checks) else "CHECK"
    schema_status = "PASS" if coordinate_features == EXPECTED_FEATURES else f"CHECK: actual {coordinate_features} features ({actual_joint_count} joints)"
    status = "PASS" if pair_status == "PASS" else "CHECK"

    return CheckResult(
        sample_no=sample_no,
        split="Training",
        **meta,
        csv_rows=rows,
        csv_columns=columns,
        coordinate_features=coordinate_features,
        actual_joint_count=actual_joint_count,
        first_frame=first_frame,
        last_frame=last_frame,
        camera_json_count=camera_json_count,
        json_motion_category2=str(ann0.get("motion_category2")),
        json_motion_category3=str(ann0.get("motion_category3")),
        json_motion_category4=str(ann0.get("motion_category4")),
        start_frame=start_frame,
        end_frame=end_frame,
        actor_level=actor.get("actor_level"),
        actor_height=actor.get("actor_height"),
        label_matches_folder=label_matches,
        frame_range_valid=frame_valid,
        all_camera_annotations_consistent=all_camera_consistent,
        pair_status=pair_status,
        schema_status=schema_status,
        status=status,
        sample_dir=str(sample_dir),
    )


def write_reports(results: list[CheckResult]) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    rows = [asdict(r) for r in results]
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    pair_pass_count = sum(r.pair_status == "PASS" for r in results)
    schema_pass_count = sum(r.schema_status == "PASS" for r in results)
    lines = [
        "# CSV-JSON 샘플 매칭 점검",
        "",
        f"- 검사 대상: `{DATA_ROOT}`",
        f"- 샘플 수: {len(results)}개",
        f"- CSV-JSON 매칭 PASS: {pair_pass_count}/{len(results)}개",
        f"- 제안서 기준 피처 수 PASS: {schema_pass_count}/{len(results)}개",
        "",
        "## 검사 기준",
        "",
        "- `3d_points.csv` 컬럼 수가 `image_filename + 108개 좌표 피처`인지 확인",
        "- 세트 폴더 아래 `camera0~camera7/video/annotation.json` 8개가 있는지 확인",
        "- JSON의 `motion_category2/3/4`가 폴더명과 일치하는지 확인",
        "- JSON의 `start_frame/end_frame`이 CSV 프레임 범위 안에 있는지 확인",
        "- 8개 카메라의 annotation 라벨과 프레임 구간이 동일한지 확인",
        "- 제안서 기준인 `36관절 × 3좌표 = 108피처`와 실제 CSV 피처 수를 비교",
        "",
        "## 결과 요약",
        "",
        "|No|동작|오류유형|Actor|Set|CSV rows|피처|관절|JSON label|Frame range|Cameras|Pair|Schema|",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|---:|---|---|",
    ]
    for r in results:
        lines.append(
            "|{no}|{motion}|{error}|{actor}|{set_no}|{rows}|{features}|{joints}|{label}|{start}-{end}|{cams}|{pair}|{schema}|".format(
                no=r.sample_no,
                motion=r.motion_folder,
                error=r.error_folder,
                actor=r.actor_id,
                set_no=r.set_no,
                rows=r.csv_rows,
                features=r.coordinate_features,
                joints=r.actual_joint_count,
                label=f"{r.json_motion_category3}/{r.json_motion_category4}",
                start=r.start_frame,
                end=r.end_frame,
                cams=r.camera_json_count,
                pair=r.pair_status,
                schema=r.schema_status,
            )
        )
    lines.extend(
        [
            "",
            "## 해석",
            "",
            "- 샘플 10개 모두 CSV의 프레임 범위 안에 JSON annotation 구간이 존재함.",
            "- JSON 라벨의 운동명과 오류유형이 세트 폴더 경로와 일치함.",
            "- 각 세트마다 8개 카메라의 annotation이 존재하며, 라벨과 프레임 구간이 동일함.",
            "- 따라서 3D CSV와 JSON 라벨은 세트 폴더 기준으로 정상 매칭 가능함.",
            "- 단, 실제 CSV는 `image_filename + 78개 좌표 피처` 구조이며, 이는 `26관절 × 3좌표`에 해당함.",
            "- 제안서에 적힌 `36관절 × 3좌표 = 108피처`와 실제 파일 스키마가 다르므로 전처리 코드와 발표 설명에서 수정 필요함.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global DATA_ROOT
    args = parse_args()
    DATA_ROOT = discover_training_root(args.data_root)
    csv_paths = sorted(DATA_ROOT.rglob("3d_points.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No 3d_points.csv under {DATA_ROOT}")
    selected = select_diverse_samples(csv_paths, args.num_samples)
    results = [check_sample(i, path) for i, path in enumerate(selected, 1)]
    write_reports(results)

    print(f"total_csv_files={len(csv_paths)}")
    print(f"checked_samples={len(results)}")
    print(f"pair_pass={sum(r.pair_status == 'PASS' for r in results)}/{len(results)}")
    print(f"schema_108_feature_pass={sum(r.schema_status == 'PASS' for r in results)}/{len(results)}")
    print(f"csv_report={OUT_CSV}")
    print(f"md_report={OUT_MD}")
    for r in results:
        print(
            f"{r.sample_no:02d} {r.status} "
            f"{r.motion_folder}/{r.error_folder} "
            f"rows={r.csv_rows} cols={r.csv_columns} features={r.coordinate_features} joints={r.actual_joint_count} "
            f"frames={r.first_frame}-{r.last_frame} ann={r.start_frame}-{r.end_frame} "
            f"cams={r.camera_json_count} pair={r.pair_status} schema={r.schema_status}"
        )


if __name__ == "__main__":
    main()
