@echo off
cd /d "%~dp0"
python train_sttr.py --smoke
python evaluate_model.py --checkpoint runs\sttr_smoke\best_model.pt --val-max-samples 6 --max-val-batches 2 --output-json runs\sttr_smoke\eval_smoke.json
python realtime_coach.py --synthetic
pause
