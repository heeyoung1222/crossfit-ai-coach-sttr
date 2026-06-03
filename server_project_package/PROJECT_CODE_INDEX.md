# 프로젝트 코드 인덱스

이 파일은 프로젝트가 진행되면서 생성한 코드와 산출물을 한눈에 보기 위한 목록임.  
최종 제출 전에는 이 인덱스를 기준으로 실행 순서, 코드 역할, 결과 파일을 다시 정리하면 됨.

## 1. 데이터 검증

| 파일 | 역할 |
|---|---|
| `verify_sample_csv_json_pairs.py` | 실제 데이터 샘플 10개에서 `3d_points.csv`와 `annotation.json`이 같은 세트인지 검증함 |
| `data_checks/sample_10_csv_json_pair_check.md` | 샘플 10개 검증 결과를 사람이 읽기 쉬운 보고서로 저장함 |
| `data_checks/sample_10_csv_json_pair_check.csv` | 샘플 10개 검증 결과를 표 형태로 저장함 |

검증 내용:
- CSV와 JSON의 폴더 경로 연결 확인
- 8개 카메라 annotation 일관성 확인
- JSON 라벨과 폴더명 라벨 일치 여부 확인
- annotation frame 범위가 CSV frame 수 안에 있는지 확인

## 2. 전처리

| 파일 | 역할 |
|---|---|
| `preprocessing_pipeline.py` | 좌표 로드, 관절 스키마 자동 추출, Hip 중심 정규화, scale 정규화, 관절각 계산, phase label 생성, sliding window 생성 |
| `build_preprocessing_artifacts.py` | 전체 Training/Validation 데이터 manifest, label map, 전처리 config, 샘플 전처리 결과 생성 |
| `preprocessing/PREPROCESSING_PIPELINE.md` | 확정된 전처리 파이프라인 설명 문서 |
| `preprocessing/dataset_manifest.csv` | 전체 샘플 목록과 CSV/JSON 경로 |
| `preprocessing/label_maps.json` | exercise, phase, error class 라벨 매핑 |
| `preprocessing/preprocessing_config.json` | window size, stride, joint list 등 전처리 설정 |
| `preprocessing/sample_preprocessed_windows.npz` | 전처리 결과 샘플 파일 |

확정 전처리 출력:
- 좌표 입력: `[num_windows, 64, 26, 3]`
- 관절각 입력: `[num_windows, 64, 10]`
- 운동 라벨: 9-class
- 구간 라벨: 3-class
- 오류 라벨: 21-class

## 3. PyTorch 데이터 로더

| 파일 | 역할 |
|---|---|
| `crossfit_dataset.py` | PyTorch `Dataset`과 `DataLoader` 구현 |
| `check_dataloader.py` | DataLoader smoke test로 batch shape, dtype, label 범위 검증 |

현재 DataLoader 출력:
- `x`: `[B, 64, 26, 3]`
- `angles`: `[B, 64, 10]`
- `exercise_label`: `[B]`
- `phase_label`: `[B]`
- `phase_sequence`: `[B, 64]`
- `error_label`: `[B]`

## 4. 모델 및 학습

| 파일 | 역할 |
|---|---|
| `experiment_config.py` | 학습, 평가, 튜닝에 쓰는 공통 설정 파일 |
| `train_from_code.py` | VS Code에서 실행하는 코드 기반 ST-TR 학습 파일 |
| `train_error_improved_from_code.py` | Error Type 개선과 과적합 억제를 적용한 재학습 파일 |
| `train_trainer_grade_from_code.py` | 계층형 head, focal loss, EMA를 적용한 trainer-grade 학습 파일 |
| `train_group_aux_from_code.py` | 오류 대분류 보조 head를 추가한 안정 개선 학습 파일 |
| `train_exercise_conditioned_from_code.py` | mask-safe loss를 적용한 운동별 오류 head 실험 학습 파일 |
| `models.py` | 첫 학습 경로 검증용 `TemporalTransformerBaseline` 모델 구현 |
| `train_baseline.py` | baseline 모델 학습, 검증, checkpoint 저장 스크립트 |
| `train_sttr.py` | 정식 ST-TR multi-task 모델 학습 스크립트 |
| `evaluate_model.py` | 학습된 checkpoint를 Validation set에서 평가하는 스크립트 |
| `validation_analysis_from_code.py` | VS Code에서 실행하는 Validation 상세 분석 파일 |
| `overfitting_analysis_from_code.py` | 학습/검증 차이로 과적합 여부를 분석하는 파일 |
| `final_analysis_from_code.py` | Validation 분석, 과적합 분석, 시각화를 한 번에 실행하는 최종 분석 파일 |
| `final_analysis_error_improved_from_code.py` | Error Type 개선 모델의 최종 분석 파일 |
| `final_analysis_trainer_grade_from_code.py` | trainer-grade 모델의 최종 분석 파일 |
| `final_analysis_group_aux_from_code.py` | 오류 대분류 보조 head 모델의 최종 분석 파일 |
| `final_analysis_exercise_conditioned_from_code.py` | 운동별 오류 head 개선 모델의 최종 분석 파일 |
| `select_best_model_from_code.py` | 여러 모델의 Validation report를 비교해 웹캠용 최종 checkpoint를 선택하는 파일 |
| `ensemble_analysis_from_code.py` | trainer-grade와 group-aux 모델의 logits 앙상블을 비교 분석하는 파일 |
| `calibrated_ensemble_analysis_from_code.py` | task별 앙상블 가중치와 오류 class bias를 보정하는 앙상블 분석 파일 |
| `task_hybrid_analysis_from_code.py` | Exercise/Phase/Error별로 가장 좋은 예측 source를 선택하는 하이브리드 분석 파일 |
| `sample_level_hybrid_analysis_from_code.py` | 여러 window를 샘플 단위로 누적해 실제 코치 방식에 가까운 오류 성능을 분석하는 파일 |
| `sample_level_error_utils.py` | sample/video 단위 Error Type 개선에 필요한 logits 수집, window 집계, feature 생성 공통 함수 |
| `robust_sample_aggregation_from_code.py` | proposal ST-TR을 유지하면서 Error Type sample-level 집계 전략을 비교하는 파일 |
| `train_sample_error_head_from_code.py` | proposal ST-TR window logits를 모아 sample-level Error Type 전용 head를 학습하는 파일 |
| `train_sample_error_head_holdout_from_code.py` | sample-level Error Head를 calibration/holdout으로 재검증해 과적합 위험을 확인하는 파일 |
| `check_required_run_files_from_code.py` | 웹캠 실행에 필요한 `runs` 결과 파일 존재 여부를 확인하는 파일 |
| `analyze_error_classes_from_code.py` | 오류 유형별 precision/recall/F1을 계산하는 파일 |
| `hyperparameter_search_from_code.py` | VS Code에서 실행하는 하이퍼파라미터 후보 비교 파일 |
| `visualize_from_code.py` | 학습 곡선, attention map, skeleton 시각화 생성 파일 |
| `run_full_pipeline.py` | VS Code에서 데이터 검증부터 학습/평가까지 한 번에 실행하는 통합 파이프라인 |
| `runs/baseline_smoke/best_model.pt` | smoke test 학습에서 저장된 모델 checkpoint |
| `runs/baseline_smoke/history.json` | smoke test 학습 로그 |
| `runs/sttr_smoke/best_model.pt` | ST-TR smoke test checkpoint |
| `runs/sttr_smoke/history.json` | ST-TR smoke test 학습 로그 |
| `runs/sttr_smoke/eval_smoke.json` | ST-TR smoke test 평가 결과 |

현재 구현된 모델:
- `TemporalTransformerBaseline`: 전체 학습 경로 검증용
- `STTRMultiTaskModel`: Spatial Self-Attention, Temporal Self-Attention, FFN, Multi-Task Head 포함
- `STTRGroupAuxMultiTaskModel`: trainer-grade 구조에 error group 보조 head 추가
- `STTRExerciseConditionedMultiTaskModel`: ST-TR encoder, normal/error binary head, 운동별 error head, motion feature 포함

주의:
- `runs/sttr_smoke`는 코드 동작 확인용 결과임
- 실제 성능 평가는 전체 학습 후 `runs/sttr/best_model.pt` 기준으로 판단해야 함

## 5. 실시간 웹캠 AI 코치

| 파일 | 역할 |
|---|---|
| `realtime_coach.py` | MediaPipe webcam pose를 AI Hub 26관절 형식으로 변환하고 실시간 코치 화면을 실행함 |
| `coach_feedback.py` | 오류 유형과 관절각 규칙을 한국어 코칭 문장으로 변환함 |
| `run_webcam_coach_from_code.py` | VS Code에서 실행하는 웹캠 AI 코치 파일 |
| `record_demo_video_from_code.py` | VS Code에서 실행하는 웹캠 데모 영상 저장 파일 |
| `run_webcam_ai_coach.bat` | 웹캠 코치 실행용 배치 파일 |
| `run_sttr_smoke_test.bat` | ST-TR smoke 학습, 평가, synthetic 코치 검증을 한 번에 실행함 |
| `requirements.txt` | 기본 학습 코드 실행에 필요한 패키지 |
| `requirements_realtime.txt` | 웹캠 실시간 코치에 필요한 패키지 |
| `environment_realtime.yml` | 별도 conda 환경 생성용 설정 |

실시간 코치 흐름:
- 웹캠 frame 입력
- MediaPipe Pose landmark 검출
- AI Hub 26관절 스키마 변환
- 전처리와 동일한 정규화 및 관절각 계산
- 64 frame window 생성
- ST-TR 모델 추론
- 운동 종류, 동작 구간, 오류 유형, 코치 피드백 표시

## 6. 제안서 및 발표 자료

| 파일 | 역할 |
|---|---|
| `딥러닝 제안서.pptx` | 최종 제안서 PPT |
| `딥러닝 제안서.pdf` | 최종 제안서 PDF |
| `딥러닝_제안서_발표대본_10분.pdf` | 10분 이내 발표 영상용 대본 |
| `STTR_PaperStyle_Architecture_Editable_v2.pptx` | 수정 가능한 ST-TR 아키텍처 figure |
| `PROJECT_WORKFLOW.md` | 프로젝트 진행 순서와 실행 방법 설명 문서 |
| `COACH_FEEDBACK_RULES.md` | 실시간 코치 피드백 생성 규칙 설명 문서 |

## 7. 현재 권장 실행 순서

```powershell
cd "C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트"

# 1. CSV-JSON 연결 검증
python .\verify_sample_csv_json_pairs.py

# 2. 전처리 산출물 생성
python .\build_preprocessing_artifacts.py

# 3. DataLoader 검증
python .\check_dataloader.py

# 4. baseline smoke 학습
python .\train_baseline.py --smoke

# 5. ST-TR smoke 학습
python .\train_sttr.py --smoke

# 6. ST-TR checkpoint 평가
python .\evaluate_model.py --checkpoint .\runs\sttr_smoke\best_model.pt --val-max-samples 6 --max-val-batches 2 --output-json .\runs\sttr_smoke\eval_smoke.json

# 7. 카메라 없이 실시간 코치 코드 경로 확인
python .\realtime_coach.py --synthetic

# 8. 웹캠 실시간 코치 실행
python .\realtime_coach.py

# VS Code/서버용 통합 실행
python .\run_full_pipeline.py --smoke
python .\run_full_pipeline.py --data-root "D:\크로스핏_동작_데이터\02_라벨링데이터" --epochs 30 --batch-size 16
```

## 8. 현재까지 확인된 중요 사실

- 실제 데이터는 제안서의 36관절이 아니라 26관절 구조임
- `3d_points.csv`는 78개 좌표 feature와 filename 열로 구성됨
- 일부 CSV의 첫 번째 열 이름이 비어 있어 filename 열 fallback 처리를 추가함
- Training 샘플 3,240개, Validation 샘플 405개를 manifest에 등록함
- PyTorch CPU 환경에서 DataLoader와 baseline 학습 경로가 정상 동작함
- PyTorch CPU 환경에서 ST-TR smoke 학습과 평가가 정상 동작함
- `mediapipe 0.10.35`, `opencv 4.13.0`, `torch 2.11.0+cpu` 설치 및 import 확인함
