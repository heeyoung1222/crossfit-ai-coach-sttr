# CrossFit AI Coach with ST-TR

AI Hub 크로스핏 관절 keypoint CSV 데이터를 기반으로 운동 종류, 동작 구간, 오류 유형을 예측하는 skeleton-based 딥러닝 프로젝트입니다.

## Overview

- 입력 데이터: AI Hub CrossFit keypoint CSV + annotation
- 메인 모델: ST-TR 기반 multi-task architecture
- 예측 task:
  - Exercise Class
  - Phase Class
  - Error Type
- 보조 모듈:
  - Sample-Level Refinement
  - Press Specialist
  - Push-Jerk Sample Head
  - Push-Jerk Specialist

## Project Structure

- `models.py`: ST-TR 및 파생 multi-task 모델 정의
- `preprocessing_pipeline.py`: 전처리, windowing, feature extraction
- `crossfit_dataset.py`: 학습용 dataset 구성
- `train_*.py`: 모델별 학습 스크립트
- `realtime_coach.py`: 로컬 webcam 기반 실시간 코치
- `web_coach_app.py`: 웹 기반 AI 코치 UI
- `presentation_visualizations/`: 발표용 그래프/시각화 산출물
- `deliverables/presentation/`: 최종 발표자료
- `deliverables/videos/`: 데모 영상

## Included Deliverables

- 최종 발표자료 (`deliverables/presentation`)
- 데모 영상 (`deliverables/videos`)
- 발표용 성능 시각화 생성 스크립트 (`generate_presentation_visuals.py`)

## Notes

- 대용량 학습 체크포인트(`.pt`)와 로컬 압축 산출물은 저장소 용량 관리를 위해 제외했습니다.
- 발표용 그래프 중 일부 baseline(LSTM, GCN)은 `presentation_visualization_config.json`의 수동 입력값을 사용합니다.

