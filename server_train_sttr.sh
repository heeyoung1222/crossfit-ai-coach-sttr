#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/jung_hy/2026_deeplearning_project}"
DATA_ROOT="${CROSSFIT_DATA_ROOT:-$HOME/jung_hy/data/02_라벨링데이터}"
RUN_DIR="${RUN_DIR:-runs/sttr}"

cd "$PROJECT_DIR"
export PIP_CACHE_DIR="$HOME/jung_hy/.cache/pip"
export XDG_CACHE_HOME="$HOME/jung_hy/.cache"
export CROSSFIT_DATA_ROOT="$DATA_ROOT"

echo "project=$PROJECT_DIR"
echo "data_root=$CROSSFIT_DATA_ROOT"
echo "run_dir=$RUN_DIR"
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY

python verify_sample_csv_json_pairs.py --data-root "$CROSSFIT_DATA_ROOT" --num-samples 10
python build_preprocessing_artifacts.py --data-root "$CROSSFIT_DATA_ROOT"
python check_dataloader.py
python train_sttr.py \
  --epochs 30 \
  --batch-size 16 \
  --lr 3e-4 \
  --hidden-dim 128 \
  --layers 3 \
  --heads 4 \
  --num-workers 2 \
  --output-dir "$RUN_DIR"
python evaluate_model.py --checkpoint "$RUN_DIR/best_model.pt" --output-json "$RUN_DIR/eval.json"
