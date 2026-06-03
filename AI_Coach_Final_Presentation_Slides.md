# AI Coach 최종 발표자료 슬라이드별 내용

## 1. Title
- 프로젝트 제목, 팀원, 웹캠 데모 대표 이미지

## 2. 연구 배경
- 홈트레이닝/크로스핏 문제 정의
- 제안서 목표

## 3. 목표와 구현 범위
- 제안서 대비 최종 구현 비교

## 4. Related Works
- LSTM, ST-GCN, ST-TR 비교

## 5. 데이터셋
- AI Hub 데이터, 9운동, 21오류, 샘플/윈도우 수

## 6. 라벨과 Task
- Exercise, Phase, Error 정의

## 7. 전처리
- Hip 정규화, 10각도, 64-window

## 8. 메인 모델
- Sample-Supervised ST-TR 정의와 holdout 성능

## 9. ST-TR Encoder
- Spatial/Temporal Attention, FFN, Pooling 정의

## 10. Multi-Task Head
- 3개 Head 정의와 활용

## 11. Sample-Level 판단
- window-level과 sample-level 비교

## 12. 보조 모델
- 각 보조 모델 정의와 성능
- 프레스 specialist 이유

## 13. 최종 시스템 흐름
- 웹캠부터 피드백까지 파이프라인

## 14. 실험 설정
- split, calibration, holdout 정의

## 15. 최종 성능 요약
- 정확한 최종 성능표

## 16. 운동 종류별 성능
- 전체 9개 운동 per-class 성능

## 17. 프레스 세부 구분
- Press Specialist와 Push-Jerk 성능

## 18. 웹캠 구현
- 실제 웹캠 영상 삽입 위치

## 19. 결론
- 핵심 성과 요약

## 20. How to Apply
- 사용 절차와 확장 방향

## 정확한 최종 성능
- Exercise Class: Accuracy 99.00%, Macro F1 98.80%
- Phase Class: Accuracy 91.72%, Macro F1 91.89%
- Error Type: Accuracy 86.57%, Macro F1 82.96%
- Push Press vs Jerk Press: Accuracy 94.87%, Macro F1 94.87%

## 영상/그림 삽입 위치
- Slide 5: AI Hub 데이터 예시 또는 대상 동작 이미지
- Slide 7: 전처리 흐름도 또는 64-window 시각화
- Slide 8 또는 9: 최종 모델 Figure
- Slide 13: 최종 시스템 파이프라인 Figure
- Slide 18: 실제 웹캠 시연 영상 또는 캡처
