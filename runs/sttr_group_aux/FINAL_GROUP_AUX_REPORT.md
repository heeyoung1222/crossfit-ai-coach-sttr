# Group-Aux ST-TR Final Report

## Validation Metrics

- Exercise accuracy: `0.7423`
- Exercise macro F1: `0.7507`
- Phase accuracy: `0.9020`
- Phase macro F1: `0.9028`
- Error accuracy: `0.5362`
- Error macro F1: `0.4860`

## Overfitting Check

- Exercise gap: `0.0302` / 과적합 징후 작음
- Phase gap: `0.0263` / 과적합 징후 작음
- Error gap: `0.0788` / 과적합 징후 작음
- Loss gap: `0.5626`

## Applied Improvements

- Stable trainer-grade encoder
- Auxiliary error group head
- Normal/error binary head
- Focal loss, EMA, early stopping
- Gap-penalized validation score