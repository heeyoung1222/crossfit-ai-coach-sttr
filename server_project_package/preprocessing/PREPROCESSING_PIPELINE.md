# 전처리 파이프라인 확정안

## 1. 입력 스키마

- 데이터 루트: `D:\크로스핏_동작_데이터\02_라벨링데이터`
- 실제 관절 수: `26`개
- 좌표 피처 수: `78`개
- 입력 좌표 텐서: `[frames, 26, 3]`
- 관절 목록: `Nose, LEye, REye, LEar, REar, LShoulder, RShoulder, LElbow, RElbow, LWrist, RWrist, LHip, RHip, LKnee, RKnee, LAnkle, RAnkle, Head, Neck, Hip, LBigToe, RBigToe, LSmallToe, RSmallToe, LHeel, RHeel`

## 2. 라벨 정의

- Exercise label: `motion_category3` 사용
- Error label: `motion_category4` 사용, `정상`을 0번 클래스로 고정
- Phase label: `start_frame~end_frame`은 `수행`, 이전은 `준비`, 이후는 `복귀`
- Window phase label: window 내부 frame phase의 majority vote 사용

## 3. 좌표 전처리

- 결측값: forward-fill 후 backward-fill, 남은 결측은 0으로 대체
- 중심 정규화: `Hip` 좌표를 원점으로 이동
- scale 정규화: `Neck-Hip` 거리의 median을 기본 body scale로 사용
- 관절각도: 무릎, 팔꿈치, 고관절, 어깨, 발목 총 10개 angle feature 계산
- angle feature 단위: `angle / pi`, 범위는 대략 0~1

## 4. 슬라이딩 윈도우

- window_size: `64` frames
- stride: `16` frames
- 마지막 구간이 stride에 맞지 않으면 end-aligned window 추가
- 최종 좌표 입력: `[num_windows, 64, 26, 3]`
- 최종 각도 입력: `[num_windows, 64, 10]`

## 5. 모델 입력/출력 확정

- `x`: normalized 3D coordinates, shape `[B, T, J, 3]`
- `angles`: selected joint angle features, shape `[B, T, A]`
- `exercise_label`: sequence-level 9-class label
- `phase_label`: sequence-level 3-class label
- `phase_sequence`: frame-level phase label, auxiliary analysis용
- `error_label`: sequence-level normal/error-type label

## 6. 생성된 산출물

- manifest: `C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\preprocessing\dataset_manifest.csv`
- label maps: `C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\preprocessing\label_maps.json`
- config: `C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\preprocessing\preprocessing_config.json`
- sample npz: `C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\preprocessing\sample_preprocessed_windows.npz`

## 7. 현재 스캔 요약

- 전체 샘플 수: `3645`
- split별 샘플 수: `{'Training': 3240, 'Validation': 405}`
- exercise classes: `9`
- error classes: `21`
- sample processed shape: `{'sample_id': 'Training_데드리프트_가슴및고관절오류_고급_CA01_1', 'x_shape': [20, 64, 26, 3], 'angles_shape': [20, 64, 10], 'phase_sequence_shape': [20, 64], 'window_count': 20, 'joint_count': 26, 'coord_dim': 3, 'angle_count': 10, 'window_size': 64, 'stride': 16}`

## 8. 확정 사항

- 실제 데이터 기준으로 `36 joints`가 아니라 `26 joints`를 사용함.
- 전처리 코드는 고정 컬럼 수를 가정하지 않고 CSV header에서 관절 스키마를 자동 추출함.
- 첫 학습은 좌표 텐서 중심으로 진행하고, angle feature는 별도 입력 branch 또는 late fusion에 사용함.