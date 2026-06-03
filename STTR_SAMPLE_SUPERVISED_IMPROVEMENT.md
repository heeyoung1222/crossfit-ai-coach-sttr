# ST-TR Sample-Supervised Improvement

## 왜 필요한가

- 기존 ST-TR 검증 수치는 64프레임 window 단위 정확도임
- Error Type은 준비/복귀 window에서는 오류 특징이 약해 window 단위 90% 달성이 어려움
- 실제 웹캠 코치는 여러 window를 누적해서 판단하므로 sample/history 단위 학습이 더 적합함

## 변경한 점

- ST-TR 구조는 유지함
- 한 sample의 여러 sliding window를 한 번에 넣고, Exercise/Error는 phase-aware pooling 후 sample label로 학습함
- Phase는 기존처럼 window label로 학습함
- dropout, weight decay, label smoothing, focal loss, EMA, early stopping으로 과적합을 억제함

## 실행

```bash
cd ~/jung_hy/2026_deeplearning_project
source "$HOME/jung_hy/.venvs/crossfit-sttr/bin/activate"

python train_sttr_sample_supervised_from_code.py
```

## 결과 확인

- `runs/sttr_sample_supervised/train_summary.json`
- `best_record.calibration.sample_exercise_acc`
- `best_record.calibration.sample_error_acc`
- `best_record.holdout.sample_exercise_acc`
- `best_record.holdout.sample_error_acc`
- `overfitting_check.judgement`

## 발표 설명

기본 ST-TR은 window 단위 multi-task 학습을 수행함. 이후 실시간 코치 환경에 맞추기 위해 동일한 ST-TR backbone을 sample-supervised 방식으로 재학습함. 이때 Phase는 window 단위, Exercise/Error는 여러 window를 phase-aware pooling하여 sample 단위로 감독함.
