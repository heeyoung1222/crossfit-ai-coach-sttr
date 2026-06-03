# Group-Aux ST-TR Improvement

## Why This Version Was Added

The trainer-grade model was stable, while the first exercise-conditioned model
was unstable. This version keeps the stable trainer-grade encoder and adds a
small auxiliary error-group task instead of forcing the model through a hard
exercise mask.

## Main Changes

- Added `STTRGroupAuxMultiTaskModel`
- Kept the original 21-class error head
- Added an auxiliary error-group head
- Grouped detailed errors into normal, trunk/hip, foot, shoulder, overhead arm,
  elbow/shoulder, arm motion, and pull motion groups
- Kept focal loss, EMA, early stopping, label smoothing, and gap penalty

## Run Order

```bash
cd ~/jung_hy/2026_deeplearning_project
source "$HOME/jung_hy/.venvs/crossfit-sttr/bin/activate"
python train_group_aux_from_code.py
python final_analysis_group_aux_from_code.py
python select_best_model_from_code.py
```

## Output

- `runs/sttr_group_aux/best_model.pt`
- `runs/sttr_group_aux/history.json`
- `runs/sttr_group_aux/error_group_map.json`
- `runs/sttr_group_aux/validation_analysis/validation_report.json`
- `runs/sttr_group_aux/validation_analysis/error_per_class_metrics.csv`
- `runs/sttr_group_aux/overfitting_analysis/overfitting_report.json`
- `runs/sttr_group_aux/FINAL_GROUP_AUX_REPORT.md`
- `runs/selected/best_model.pt`
