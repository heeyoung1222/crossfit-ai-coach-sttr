# 트레이너급 AI 코치 개선 전략

## 1. Error Type 개선

기존 모델의 Error Type task는 21-class 분류라 가장 어려운 과제임.  
이를 개선하기 위해 `train_error_improved_from_code.py`를 추가함.

적용한 개선:

```text
class-weighted error loss
weighted random sampler
error task loss weight 증가
label smoothing
dropout 증가
weight decay 증가
coordinate noise augmentation
ReduceLROnPlateau scheduler
early stopping
```

## 2. 과적합 억제

과적합을 완전히 0으로 보장할 수는 없지만, 아래 장치로 강하게 억제함.

```text
Validation score가 개선되지 않으면 early stopping
Validation score 기준 best_model.pt 저장
Dropout과 weight decay로 모델 복잡도 억제
Label smoothing으로 지나친 확신 감소
Coordinate noise로 입력 변화에 강하게 학습
Learning rate scheduler로 후반부 과학습 완화
```

## 3. 실행 파일

VS Code에서 아래 순서로 실행함.

```text
1. train_error_improved_from_code.py
2. final_analysis_error_improved_from_code.py
3. run_webcam_coach_from_code.py
4. record_demo_video_from_code.py
```

## 4. 결과 위치

```text
runs/sttr_error_improved/best_model.pt
runs/sttr_error_improved/history.json
runs/sttr_error_improved/validation_analysis/validation_report.json
runs/sttr_error_improved/validation_analysis/error_per_class_metrics.csv
runs/sttr_error_improved/overfitting_analysis/OVERFITTING_REPORT.md
runs/sttr_error_improved/FINAL_ERROR_IMPROVED_MODEL_REPORT.md
```

## 5. 웹캠 적용

개선 모델을 웹캠에 적용하려면 `run_webcam_coach_from_code.py`의 `CHECKPOINT_PATH`를 아래로 설정함.

```python
CHECKPOINT_PATH = PROJECT_ROOT / "runs" / "sttr_error_improved" / "best_model.pt"
```
