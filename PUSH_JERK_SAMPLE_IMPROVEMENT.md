# Push/Jerk Sample-Level Improvement

## 목적

- `푸쉬프레스`와 `저크프레스`는 팔을 머리 위로 밀어 올리는 동작이 비슷해 window 단위 예측에서 자주 혼동됨
- 기존 ST-TR의 window logits를 sample/history 단위로 모아 두 동작만 다시 구분하는 보조 head를 추가함
- 웹캠에서는 전체 운동 분류 이후 푸쉬/저크 후보일 때만 이 head를 적용함

## 과적합 방지

- Training sample은 학습에만 사용함
- 공식 Validation은 calibration/holdout으로 다시 분리함
- Calibration은 early stopping과 모델 선택에 사용하고, holdout은 선택에 사용하지 않는 점검 지표로만 사용함
- 선택 점수에 최소 클래스 정확도를 포함해 푸쉬 또는 저크 한쪽만 잘 맞추는 모델을 피함

## 실행

```bash
cd ~/jung_hy/2026_deeplearning_project
source "$HOME/jung_hy/.venvs/crossfit-sttr/bin/activate"

python check_push_jerk_split_from_code.py
python train_push_jerk_sample_head_from_code.py
```

## 확인 지표

- `calibration`의 `per_class`에서 푸쉬/저크가 모두 95% 이상인지 확인함
- `holdout`의 `per_class`도 95% 이상이면 발표용 안정성이 더 높음
- `overfitting_check`의 `judgement`가 `과적합 징후 작음`이면 사용 권장함
