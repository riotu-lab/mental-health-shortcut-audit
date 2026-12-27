# Cue dropout against established debiasing methods

Macro-F1 in %, mean ± SD over seeds. Masked test: label words masked at test time. External: independent collection. Accuracy is on the 2,836 test posts that name no condition.

| Model | Training | Needs | Seeds | Unmodified test | Masked test | External | Accuracy, no condition named | Training time (min) |
|---|---|---|---|---|---|---|---|---|
| BERT | Plain | -- | 3 | 88.56 ± 0.06 | 76.98 ± 0.26 | 77.81 ± 1.03 | 78.50 ± 0.54 | 18.8 |
| BERT | Cue dropout | list of label words | 3 | 88.82 ± 0.18 | 80.66 ± 0.56 | 75.88 ± 1.99 | 79.50 ± 0.32 | 14.5 |
| BERT | Fully masked | list of label words | 3 | 87.45 ± 0.66 | 81.80 ± 0.44 | 70.60 ± 2.55 | 80.04 ± 0.61 | 14.9 |
| BERT | Product of experts | bias-only model | 3 | 87.13 ± 0.40 | 75.89 ± 0.38 | 74.27 ± 1.34 | 77.87 ± 0.53 | 16.9 |
| BERT | Group DRO | group label per post | 3 | 87.52 ± 0.57 | 76.48 ± 0.40 | 74.34 ± 0.49 | 78.14 ± 0.77 | 18.8 |
| BERT | Word dropout | -- | 3 | 89.40 ± 0.03 | 79.21 ± 0.42 | 76.72 ± 1.65 | 80.41 ± 0.29 | 17.7 |
| RoBERTa | Plain | -- | 3 | 89.33 ± 0.24 | 77.03 ± 0.58 | 77.07 ± 1.11 | 80.51 ± 0.36 | 21.2 |
| RoBERTa | Cue dropout | list of label words | 3 | 89.79 ± 0.20 | 82.41 ± 0.13 | 76.59 ± 0.62 | 81.09 ± 0.54 | 23.2 |
| RoBERTa | Fully masked | list of label words | 3 | 87.65 ± 0.29 | 82.74 ± 0.16 | 72.78 ± 0.77 | 81.17 ± 0.16 | 17.8 |
| RoBERTa | Product of experts | bias-only model | 3 | 88.66 ± 0.20 | 77.56 ± 0.65 | 74.40 ± 0.51 | 80.56 ± 0.19 | 18.0 |
| RoBERTa | Group DRO | group label per post | 3 | 87.71 ± 0.43 | 77.03 ± 0.74 | 74.47 ± 1.29 | 80.14 ± 0.75 | 18.6 |
| RoBERTa | Word dropout | -- | 3 | 90.24 ± 0.17 | 79.33 ± 0.37 | 77.21 ± 0.50 | 81.96 ± 0.33 | 16.1 |


## Paired comparisons

Positive differences favour cue dropout. Macro-F1 points on unmodified and masked posts, accuracy points on the posts that name no condition. 95% paired-bootstrap intervals; Holm correction within each test view.

| Test | Model | Cue dropout minus | Δ [95% CI] | p (Holm) |
|---|---|---|---|---|
| Unmodified test | BERT | Plain | +0.26 [-0.09, 0.60] | 0.133 |
| Unmodified test | BERT | Fully masked | +1.37 [0.94, 1.80] | 0.010 |
| Unmodified test | BERT | Product of experts | +1.69 [1.28, 2.10] | 0.010 |
| Unmodified test | BERT | Group DRO | +1.30 [0.88, 1.70] | 0.010 |
| Unmodified test | BERT | Word dropout | -0.59 [-0.94, -0.20] | 0.012 |
| Unmodified test | RoBERTa | Plain | +0.46 [0.13, 0.79] | 0.015 |
| Unmodified test | RoBERTa | Fully masked | +2.14 [1.69, 2.57] | 0.010 |
| Unmodified test | RoBERTa | Product of experts | +1.13 [0.73, 1.53] | 0.010 |
| Unmodified test | RoBERTa | Group DRO | +2.08 [1.64, 2.51] | 0.010 |
| Unmodified test | RoBERTa | Word dropout | -0.45 [-0.84, -0.10] | 0.022 |
| Masked test | BERT | Plain | +3.68 [3.11, 4.22] | 0.010 |
| Masked test | BERT | Fully masked | -1.15 [-1.60, -0.71] | 0.010 |
| Masked test | BERT | Product of experts | +4.77 [4.18, 5.33] | 0.010 |
| Masked test | BERT | Group DRO | +4.17 [3.61, 4.73] | 0.010 |
| Masked test | BERT | Word dropout | +1.44 [0.84, 2.01] | 0.010 |
| Masked test | RoBERTa | Plain | +5.38 [4.75, 5.98] | 0.010 |
| Masked test | RoBERTa | Fully masked | -0.33 [-0.75, 0.08] | 0.118 |
| Masked test | RoBERTa | Product of experts | +4.85 [4.21, 5.44] | 0.010 |
| Masked test | RoBERTa | Group DRO | +5.38 [4.72, 6.03] | 0.010 |
| Masked test | RoBERTa | Word dropout | +3.09 [2.46, 3.68] | 0.010 |
| No condition named (accuracy) | BERT | Plain | +1.00 [0.32, 1.72] | 0.064 |
| No condition named (accuracy) | BERT | Fully masked | -0.54 [-1.21, 0.12] | 0.352 |
| No condition named (accuracy) | BERT | Product of experts | +1.63 [0.93, 2.34] | 0.010 |
| No condition named (accuracy) | BERT | Group DRO | +1.36 [0.59, 2.10] | 0.010 |
| No condition named (accuracy) | BERT | Word dropout | -0.91 [-1.63, -0.15] | 0.098 |
| No condition named (accuracy) | RoBERTa | Plain | +0.58 [-0.07, 1.27] | 0.352 |
| No condition named (accuracy) | RoBERTa | Fully masked | -0.08 [-0.68, 0.54] | 0.759 |
| No condition named (accuracy) | RoBERTa | Product of experts | +0.53 [-0.19, 1.25] | 0.352 |
| No condition named (accuracy) | RoBERTa | Group DRO | +0.95 [0.18, 1.75] | 0.102 |
| No condition named (accuracy) | RoBERTa | Word dropout | -0.87 [-1.66, -0.09] | 0.140 |


## Checks

- data (posts.parquet): identical in all runs (a1859821e219a764)
- Transformers: identical in all runs (4.51.3)
- PyTorch: identical in all runs (2.11.0+cu130)
- test posts: identical in all runs (7685)
- seeds per cell: 3 in every cell
- largest validation consistency gap: 0.0002 (should be below 0.005)
