# 프로젝트 진행 순서

이 문서는 현재 프로젝트가 어떤 순서로 완성되고 있는지 설명하는 실행 가이드임.  
최종 제출 전에는 이 문서와 `PROJECT_CODE_INDEX.md`를 같이 보면 전체 구조를 이해할 수 있음.

## 1. 현재까지 완료된 단계

### 1단계: 데이터 연결 검증

실제 데이터 샘플 10개를 읽어서 `3d_points.csv`와 `annotation.json`이 같은 세트인지 확인함.

확인한 내용:
- CSV 파일과 JSON annotation 경로 연결
- 8개 카메라 annotation 일관성
- 폴더명 라벨과 JSON 라벨 일치
- annotation frame 범위가 CSV frame 수 안에 포함되는지 확인

결론:
- 샘플 10개 기준 CSV-JSON 연결 정상
- 실제 관절 수는 제안서의 36개가 아니라 26개임
- 실제 좌표 feature는 78개임

실행:

```powershell
python .\verify_sample_csv_json_pairs.py
```

## 2. 전처리 파이프라인

전처리 입력은 AI Hub `3d_points.csv`와 `annotation.json`임.

처리 순서:
- 26개 관절의 3D 좌표 로드
- Hip 중심 좌표 정규화
- Neck-Hip 기준 scale 정규화
- 무릎, 팔꿈치, 고관절, 어깨, 발목 관절각 계산
- 준비/수행/복귀 phase label 생성
- 64 frame sliding window 생성

전처리 출력:
- 좌표: `[num_windows, 64, 26, 3]`
- 관절각: `[num_windows, 64, 10]`
- 운동 라벨: 9-class
- 구간 라벨: 3-class
- 오류 라벨: 21-class

실행:

```powershell
python .\build_preprocessing_artifacts.py
```

## 3. PyTorch DataLoader

전처리 코드를 PyTorch 학습에 바로 연결하는 `Dataset`과 `DataLoader`를 구현함.

DataLoader batch 출력:
- `x`: 좌표 sequence
- `angles`: 관절각 sequence
- `exercise_label`: 운동 종류
- `phase_label`: 동작 구간
- `phase_sequence`: frame별 구간
- `error_label`: 오류 유형

검증 실행:

```powershell
python .\check_dataloader.py
```

## 4. 모델 구현

두 가지 모델을 구현함.

### Baseline

전체 학습 경로를 빠르게 검증하기 위한 Temporal Transformer 모델임.

구조:
- 좌표 flatten
- 관절각 결합
- Temporal Transformer Encoder
- Exercise / Phase / Error multi-task head

### ST-TR

제안서의 핵심 모델 구조임.

구조:
- Joint projection
- Angle embedding
- Joint positional encoding
- Frame positional encoding
- Spatial Self-Attention
- Temporal Self-Attention
- Feed-Forward Network
- N layers
- Multi-Task Head

학습 smoke test:

```powershell
python .\train_sttr.py --smoke
```

전체 학습 예시:

```powershell
python .\train_sttr.py --epochs 30 --batch-size 16 --lr 3e-4 --output-dir .\runs\sttr
```

## 5. 평가

학습된 checkpoint를 불러와 Validation set 기준 성능을 계산함.

실행:

```powershell
python .\evaluate_model.py --checkpoint .\runs\sttr\best_model.pt --output-json .\runs\sttr\eval.json
```

현재 검증된 smoke 평가:

```powershell
python .\evaluate_model.py --checkpoint .\runs\sttr_smoke\best_model.pt --val-max-samples 6 --max-val-batches 2 --output-json .\runs\sttr_smoke\eval_smoke.json
```

주의:
- `sttr_smoke`는 코드 연결 검증용이라 실제 성능을 의미하지 않음
- 실제 성능은 전체 학습 후 `runs/sttr/best_model.pt` 기준으로 판단해야 함

## 6. 실시간 웹캠 AI 코치

웹캠에서 사람 몸을 인식하고 MediaPipe pose landmark를 AI Hub 26관절 형식으로 변환함.

실시간 처리 순서:
- 웹캠 frame 입력
- MediaPipe Pose로 33개 landmark 검출
- AI Hub 26관절 스키마로 변환
- Hip 중심 정규화
- 관절각 계산
- 64 frame buffer 생성
- ST-TR 모델 추론
- 화면에 운동 종류, 동작 구간, 오류 유형, 코치 피드백 표시

실행:

```powershell
python .\realtime_coach.py
```

또는 배치 파일 실행:

```powershell
.\run_webcam_ai_coach.bat
```

카메라 없이 코드 경로만 확인:

```powershell
python .\realtime_coach.py --synthetic
```

## 7. 최종 완성 흐름

전체 프로젝트는 아래 흐름으로 완성됨.

```text
AI Hub CSV/JSON
  -> 데이터 연결 검증
  -> 전처리 manifest/label map 생성
  -> PyTorch DataLoader
  -> ST-TR Multi-Task Model
  -> 학습 및 평가
  -> 웹캠 Pose 변환
  -> 실시간 운동 분류/구간 분류/오류 피드백
```

## 8. 현재 상태

완료:
- 데이터 샘플 연결 검증
- 전처리 파이프라인 확정
- DataLoader 구현
- Baseline 학습 경로 구현
- ST-TR 모델 구현
- ST-TR 학습 스크립트 구현
- 평가 스크립트 구현
- MediaPipe 기반 웹캠 AI 코치 구현
- synthetic smoke test 통과

남은 핵심 작업:
- 전체 Training 데이터로 ST-TR 장시간 학습
- Validation 성능 분석
- Attention map 시각화
- Skeleton 렌더링 결과 저장
- 발표용 최종 성능표 및 데모 영상 제작
