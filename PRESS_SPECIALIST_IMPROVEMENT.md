# Press Specialist Improvement

## 목적
- `숄더프레스`, `푸쉬프레스`, `저크프레스`만 별도로 구분하는 보조 모델임
- 특히 `푸쉬프레스`와 `저크프레스`의 차이를 무릎 재굽힘, 고관절/무릎 이동, 손목 상승 타이밍으로 학습함
- 기존 ST-TR 전체 모델을 대체하지 않고, 웹캠 코치에서 프레스 계열 Exercise Class만 보정함

## 학습 파일
- `press_specialist.py`: 프레스 전용 특징 추출 함수와 MLP head 정의
- `train_press_specialist_from_code.py`: AI Hub Training/Validation 데이터에서 프레스 계열 execution window만 사용해 학습
- 저장 위치: `runs/press_specialist/best_model.pt`
- `train_push_jerk_specialist_from_code.py`: `푸쉬프레스`와 `저크프레스`만 따로 구분하는 이진 전문 모델 학습
- 저장 위치: `runs/push_jerk_specialist/best_model.pt`

## 웹캠 적용
- `web_coach_app.py`가 `runs/press_specialist/best_model.pt`를 발견하면 자동 로드함
- 프레스 계열 동작으로 판단될 때만 `숄더프레스/푸쉬프레스/저크프레스` 예측을 보정함
- `runs/push_jerk_specialist/best_model.pt`가 있으면 `푸쉬프레스/저크프레스` 후보에서 한 번 더 보정함
- 모델 파일이 없으면 기존 ST-TR + sample error head + 휴리스틱 방식으로 동작함
