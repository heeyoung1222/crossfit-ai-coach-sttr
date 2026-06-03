# Exercise-Conditioned ST-TR Improvement

## Why This Version Was Added

The previous trainer-grade model reduced overfitting, but detailed error type
classification was still weak. The hardest cases were similar hip and arm error
classes. A single 21-class error head had to compare all error types at once,
even when many of them were not natural candidates for the predicted exercise.

## Main Changes

- Added `STTRExerciseConditionedMultiTaskModel`
- Added per-exercise error heads
- Added an exercise-error candidate mask
- Added coordinate velocity and joint speed features inside the model
- Kept normal/error binary head, focal loss, EMA, early stopping, and gap penalty

## Expected Effect

The first exercise-conditioned experiment was unstable because masked logits,
label smoothing, and focal loss were mixed directly. The fixed version computes
the routed loss only over valid candidate classes, so smoothed probability is
not assigned to masked classes.

## Run Order

```bash
cd ~/jung_hy/2026_deeplearning_project
source "$HOME/jung_hy/.venvs/crossfit-sttr/bin/activate"
python train_exercise_conditioned_from_code.py
python final_analysis_exercise_conditioned_from_code.py
```

## Output

- `runs/sttr_exercise_conditioned_fixed/best_model.pt`
- `runs/sttr_exercise_conditioned_fixed/history.json`
- `runs/sttr_exercise_conditioned_fixed/validation_analysis/validation_report.json`
- `runs/sttr_exercise_conditioned_fixed/validation_analysis/error_per_class_metrics.csv`
- `runs/sttr_exercise_conditioned_fixed/overfitting_analysis/overfitting_report.json`
- `runs/sttr_exercise_conditioned_fixed/FINAL_EXERCISE_CONDITIONED_REPORT.md`
