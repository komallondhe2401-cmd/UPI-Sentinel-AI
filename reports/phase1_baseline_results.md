# Phase 1 baseline results

## Dataset audit
- Rows: 10,000
- Original columns: 63
- Duplicate rows: 0
- Duplicate transaction IDs: 0
- Missing values: `failure_reason` has 9,642 missing values; this post-event field is excluded.
- Target: `is_suspicious` (9,500 zero / 500 one; 5% positive rate).
- Target status: synthetic suspicious indicator; not independently verified fraud ground truth.
- Time span: 2026-06-22 through 2026-09-19.

## Training setup
- Chronological split: first 80% train, last 20% test.
- Training rows: 8,000 (403 positive).
- Test rows: 2,000 (97 positive).
- Input features: 53.
- Excluded identifiers, target-derived risk fields, anomaly outputs and post-event transaction fields.
- Default decision threshold: 0.5.

## Results

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC (Average Precision) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.9583 | 0.9485 | 0.9534 | 0.9997 | 0.9950 | 1,899 | 4 | 5 | 92 |
| LightGBM | 0.9596 | 0.9794 | 0.9694 | 0.9996 | 0.9943 | 1,899 | 4 | 2 | 95 |

## Interpretation and limitation

These are strong results on the held-out chronological portion of this particular synthetic dataset. They must **not** be presented as real-world fraud detection accuracy. The `is_suspicious` label may be generated from synthetic rules and correlates with other engineered transaction attributes. The model is currently learning that dataset's suspiciousness pattern.

Before making real-world claims, we need independently verified fraud labels or a carefully sourced benchmark dataset, external validation, threshold analysis, and drift testing.

## Artifacts
- `Model/xgboost_proxy_label.joblib`
- `Model/lightgbm_proxy_label.joblib`
- `reports/dataset_audit.json`
- `reports/supervised_baseline_metrics.json`
