# ST-TR 기반 CrossFit AI 코치

관절 keypoint 시계열에서 운동 종류, 동작 구간, 오류 유형을 함께 예측하는 딥러닝 프로젝트입니다.

[자료 안내](docs/guide/README.md) · [기존 상세 문서와 개발 이력](docs/guide/history.md)

## 프로젝트 요약

| 항목 | 내용 |
|---|---|
| 데이터 | AI Hub CrossFit keypoint CSV와 annotation |
| 주 모델 | ST-TR 기반 다중 작업 모델 |
| 출력 | 운동 종류 · 동작 구간 · 오류 유형 |
| 응용 | 로컬 웹캠·웹 코치와 보조 specialist 모듈 |

![모델 구조](<STTR_PaperStyle_Architecture_Editable_v2/preview.png>)

## 결과 확인 순서

1. 발표자료와 데모 영상으로 입력·출력을 확인합니다.
2. runs의 실험별 보고서에서 평가 조건과 실제 지표를 확인합니다.
3. presentation_visualizations의 그래프를 해당 설정·결과와 대조합니다.

발표용 LSTM·GCN 비교 수치 일부는 presentation_visualization_config.json의 수동 입력입니다. 실제 학습 결과와 같은 근거로 취급하지 않도록 그래프의 출처를 함께 확인해야 합니다.

## 실행과 구조

models.py에 주 모델, preprocessing_pipeline.py에 전처리, crossfit_dataset.py에 데이터 구성이 있습니다. train_*.py는 모델별 학습 진입점입니다. realtime_coach.py와 web_coach_app.py는 응용 진입점입니다.

학습과 실시간 실행의 의존성은 requirements.txt와 requirements_realtime.txt로 구분됩니다. 체크포인트는 별도로 준비해야 합니다. 실행 순서는 PROJECT_WORKFLOW.md를 따릅니다.

## 자료와 코드

| 바로가기 | 용도 |
|---|---|
| [deliverables/presentation/딥러닝 프로젝트 발표자료.pptx](<deliverables/presentation/딥러닝 프로젝트 발표자료.pptx>) | 프로젝트 발표자료 |
| [deliverables/videos](<deliverables/videos>) | 정상·오류 동작 데모 영상 |
| [PROJECT_CODE_INDEX.md](<PROJECT_CODE_INDEX.md>) | 코드별 역할 |
| [PROJECT_WORKFLOW.md](<PROJECT_WORKFLOW.md>) | 실행 흐름 |
| [preprocessing/PREPROCESSING_PIPELINE.md](<preprocessing/PREPROCESSING_PIPELINE.md>) | 전처리 |
| [SERVER_TRAINING_GUIDE.md](<SERVER_TRAINING_GUIDE.md>) | 학습 환경과 실행 |
| [runs](<runs>) | 실험별 결과 |
