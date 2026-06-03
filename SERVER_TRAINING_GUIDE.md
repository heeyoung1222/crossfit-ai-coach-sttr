# 서버 학습 실행 가이드

이 문서는 연구실 서버에서 ST-TR 모델을 학습하기 위한 실행 순서임.  
서버 전체를 사용하는 것이 아니라 **반드시 `~/jung_hy` 디렉토리 안에서만 작업하는 것**을 기준으로 함.

## 1. 확인된 서버 환경

서버 접속 계정 화면 기준:

```text
host: workstation
user: aibig25
workspace: /home/aibig25/jung_hy
OS: Ubuntu 22.04
GPU: NVIDIA GeForce RTX 4070 12GB
CUDA Driver: 12.3
Python: 3.11.7
Conda: 24.1.2
```

GPU가 있으므로 로컬 CPU보다 전체 Training 데이터 학습에 훨씬 적합함.

## 2. 서버 접속

로컬 PowerShell에서 접속:

```powershell
ssh aibig25@114.71.219.65
```

접속 후 서버에서 작업 디렉토리로 이동:

```bash
cd ~/jung_hy
pwd
```

출력이 아래처럼 나오면 맞음.

```text
/home/aibig25/jung_hy
```

## 3. 작업 디렉토리 구조

서버에서는 아래 구조로만 작업함.

```bash
cd ~/jung_hy
mkdir -p data
mkdir -p .venvs
mkdir -p .cache/pip
mkdir -p 2026_deeplearning_project
```

권장 구조:

```text
/home/aibig25/jung_hy
├── data
│   └── 02_라벨링데이터
│       ├── Training
│       └── Validation
├── .venvs
│   └── crossfit-sttr
├── .cache
│   └── pip
└── 2026_deeplearning_project
```

찾아야 하는 최종 데이터 루트는 아래처럼 `Training`과 `Validation`을 포함하는 폴더임.

```text
.../02_라벨링데이터
├── Training
└── Validation
```

데이터는 반드시 `~/jung_hy/data` 아래에 두는 것을 기준으로 함.

```bash
export CROSSFIT_DATA_ROOT="$HOME/jung_hy/data/02_라벨링데이터"
find "$CROSSFIT_DATA_ROOT" -maxdepth 2 -type d | head
find "$CROSSFIT_DATA_ROOT" -type f -name "3d_points.csv" | head
```

## 4. 프로젝트 코드 업로드

로컬 PowerShell에서 프로젝트 압축 파일을 서버의 `~/jung_hy`로 업로드함.

```powershell
scp "C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\server_project_package.zip" aibig25@114.71.219.65:~/jung_hy/
```

서버에서 압축 해제:

```bash
cd ~/jung_hy
unzip -o server_project_package.zip -d 2026_deeplearning_project
cd 2026_deeplearning_project
```

## 5. Python 가상환경 생성

`jung_hy` 디렉토리 안에서만 작업하기 위해 conda env 대신 `venv`를 `~/jung_hy/.venvs` 아래에 생성함.

```bash
cd ~/jung_hy/2026_deeplearning_project
export PIP_CACHE_DIR="$HOME/jung_hy/.cache/pip"
export XDG_CACHE_HOME="$HOME/jung_hy/.cache"
python -m venv "$HOME/jung_hy/.venvs/crossfit-sttr"
source "$HOME/jung_hy/.venvs/crossfit-sttr/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy pandas matplotlib scikit-learn opencv-python pillow seaborn tqdm
```

설치 확인:

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY
```

`cuda: True`가 나오면 GPU 학습 준비 완료임.

## 6. 데이터 검증과 전처리

데이터 루트 설정:

```bash
export CROSSFIT_DATA_ROOT="$HOME/jung_hy/data/02_라벨링데이터"
```

이 경로 아래에 `Training`, `Validation` 폴더가 있어야 함.

CSV-JSON 연결 검증:

```bash
python verify_sample_csv_json_pairs.py --data-root "$CROSSFIT_DATA_ROOT" --num-samples 10
```

전처리 산출물 생성:

```bash
python build_preprocessing_artifacts.py --data-root "$CROSSFIT_DATA_ROOT"
```

DataLoader 확인:

```bash
python check_dataloader.py
```

## 7. ST-TR 학습

먼저 smoke test:

```bash
python run_full_pipeline.py --smoke
```

전체 학습 시작:

```bash
python run_full_pipeline.py \
  --data-root "$CROSSFIT_DATA_ROOT" \
  --epochs 30 \
  --batch-size 16 \
  --lr 3e-4 \
  --hidden-dim 128 \
  --layers 3 \
  --heads 4 \
  --num-workers 2 \
  --output-dir runs/sttr
```

서버에서 장시간 실행할 때는 `tmux`를 권장함.

```bash
tmux new -s sttr_train
source "$HOME/jung_hy/.venvs/crossfit-sttr/bin/activate"
cd ~/jung_hy/2026_deeplearning_project
export PIP_CACHE_DIR="$HOME/jung_hy/.cache/pip"
export XDG_CACHE_HOME="$HOME/jung_hy/.cache"
export CROSSFIT_DATA_ROOT="$HOME/jung_hy/data/02_라벨링데이터"
python run_full_pipeline.py --data-root "$CROSSFIT_DATA_ROOT" --epochs 30 --batch-size 16 --lr 3e-4 --hidden-dim 128 --layers 3 --heads 4 --num-workers 2 --output-dir runs/sttr
```

학습 중 tmux에서 빠져나오기:

```text
Ctrl + B 누른 뒤 D
```

다시 들어가기:

```bash
tmux attach -t sttr_train
```

GPU 사용량 확인:

```bash
watch -n 1 nvidia-smi
```

## 8. Validation 평가

학습 완료 후 평가:

```bash
python evaluate_model.py \
  --checkpoint runs/sttr/best_model.pt \
  --output-json runs/sttr/eval.json
```

## 9. 결과 파일

서버에서 생성되는 핵심 결과:

```text
runs/sttr/best_model.pt
runs/sttr/history.json
runs/sttr/train_config.json
runs/sttr/eval.json
```

이 파일들을 로컬 PC로 가져오면 웹캠 실시간 AI 코치에 적용할 수 있음.

로컬 PowerShell에서 다운로드:

```powershell
scp aibig25@114.71.219.65:~/jung_hy/2026_deeplearning_project/runs/sttr/best_model.pt "C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\runs\sttr\"
scp aibig25@114.71.219.65:~/jung_hy/2026_deeplearning_project/runs/sttr/eval.json "C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트\runs\sttr\"
```

## 10. 로컬 웹캠 데모

서버에서 학습한 `best_model.pt`를 로컬로 가져온 뒤 실행:

```powershell
cd "C:\Users\jungheeyoung\Desktop\2026_딥러닝_프로젝트"
python .\realtime_coach.py --checkpoint .\runs\sttr\best_model.pt
```

흐름:

```text
서버 GPU 학습
-> best_model.pt 생성
-> 로컬 PC로 checkpoint 다운로드
-> 웹캠 실시간 AI 코치 실행
```
