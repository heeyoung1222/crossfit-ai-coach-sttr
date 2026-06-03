# 모델 성능 및 과적합 분석

## 1. 최종 성능

- 학습 epoch: `17`
- best epoch by validation loss: `12`
- final train loss: `2.2855`
- final validation loss: `2.8481`
- Exercise validation accuracy: `0.7755`
- Phase validation accuracy: `0.8985`
- Error validation accuracy: `0.5239`

## 2. 과적합 판단

- Exercise train-val gap: `0.0302` → 과적합 징후 작음
- Phase train-val gap: `0.0263` → 과적합 징후 작음
- Error train-val gap: `0.0788` → 과적합 징후 작음
- Validation loss - train loss: `0.5626`

## 3. 해석

- train accuracy가 validation accuracy보다 크게 높으면 과적합 가능성이 있음.
- validation loss가 후반에 계속 증가하면 과적합 또는 일반화 성능 저하 가능성이 있음.
- error classification은 클래스 수가 많고 동작별 오류 패턴이 유사해 가장 어려운 task임.

## 4. 다음 개선 방향

- error class imbalance 보정
- error loss weight 조정
- 운동별 오류 head 분리
- 웹캠 실제 테스트 기반 threshold 조정