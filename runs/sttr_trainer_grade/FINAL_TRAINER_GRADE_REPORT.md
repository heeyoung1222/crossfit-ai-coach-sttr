# Trainer Grade 모델 최종 리포트

## 1. 모델 정확도

- Exercise accuracy: `0.7609`
- Exercise macro F1: `0.7697`
- Phase accuracy: `0.9047`
- Phase macro F1: `0.9057`
- Error accuracy: `0.5375`
- Error macro F1: `0.4919`

## 2. 과적합 판단

- Exercise gap: `0.0502` → 과적합 징후 작음
- Phase gap: `0.0242` → 과적합 징후 작음
- Error gap: `0.0808` → 과적합 징후 작음
- Loss gap: `0.5569`

## 3. 적용한 개선

- 정상/오류 binary head 추가
- 세부 오류 21-class head 유지
- focal loss
- EMA
- gap-penalized validation score
- early stopping
- dropout / weight decay / label smoothing

## 4. 사용 판단

- 기존 모델, tuned v2, trainer-grade 모델의 리포트를 비교해 웹캠 데모에 사용할 checkpoint를 선택함.
- 웹캠 데모에서는 모델 예측만 단독 사용하지 않고 Coach 1~3 규칙 피드백과 함께 사용함.