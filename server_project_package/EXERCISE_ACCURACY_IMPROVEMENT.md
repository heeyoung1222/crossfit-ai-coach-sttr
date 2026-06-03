# Exercise Accuracy Improvement

## 목적
- `프런트스쿼트`, `오버헤드스쿼트`, `숄더프레스`, `푸쉬프레스`, `저크프레스`, `스모데드리프트하이풀`의 운동 종류 분류 안정성을 높이는 보완 단계임
- window 하나만 보고 판단하지 않고, 여러 window의 ST-TR logits를 모아 sample/history-level로 재판정함
- 과적합을 줄이기 위해 Validation을 calibration/holdout으로 나누고, holdout은 모델 선택에 사용하지 않음

## 추가 파일
- `exercise_expert.py`: sample/history-level exercise feature 생성과 MLP head 정의
- `train_sample_exercise_head_from_code.py`: 운동 종류 보정 head 학습
- 저장 위치: `runs/sample_exercise_head/best_model.pt`

## 웹캠 적용
- `web_coach_app.py`가 `runs/sample_exercise_head/best_model.pt`를 발견하면 자동 로드함
- 기본 ST-TR 예측 후 `sample_exercise_head`가 운동 종류를 보정함
- 프레스 계열은 이후 `press_specialist`, `push_jerk_specialist`가 추가로 정밀 보정함

## 해석 주의
- 95% 이상은 데이터 분포와 실제 웹캠 자세 품질에 따라 달라질 수 있음
- 최종 보고에는 calibration 성능보다 holdout 성능을 우선 확인해야 함
