# Results summary

All scores are percentages; macro-F1 is the primary metric.

## Posts per class and split

| source | label | train | val | test | total | pct_of_source | median_words | mean_words |
|---|---|---|---|---|---|---|---|---|
| control_real | normal | 16001 | 2000 | 2000 | 20001 | 100.0 | 133.0 | 183.1 |
| control_synthetic | normal | 16000 | 2000 | 2000 | 20000 | 100.0 | 14.0 | 18.3 |
| mh | adhd | 14562 | 1821 | 1820 | 18203 | 23.69 | 158.0 | 211.0 |
| mh | aspergers | 8721 | 1090 | 1090 | 10901 | 14.18 | 121.0 | 178.0 |
| mh | depression | 9776 | 1222 | 1222 | 12220 | 15.9 | 124.0 | 179.8 |
| mh | ocd | 18847 | 2355 | 2356 | 23558 | 30.65 | 113.0 | 166.8 |
| mh | ptsd | 9575 | 1197 | 1197 | 11969 | 15.57 | 147.0 | 215.5 |

## Data flow: posts remaining after each processing step

| source | step | n | n_ocd | n_adhd | n_depression | n_ptsd | n_aspergers | n_normal |
|---|---|---|---|---|---|---|---|---|
| mh | loaded | 151288 | 42826 | 37109 | 24031 | 24028 | 23294 | 0 |
| mh | drop missing, empty, [removed] or [deleted] bodies | 87010 | 25578 | 20398 | 13884 | 13697 | 13453 | 0 |
| mh | drop bot accounts (AutoModerator, *bot) | 86918 | 25572 | 20338 | 13878 | 13685 | 13445 | 0 |
| mh | drop posts shorter than 50 characters after cleaning | 86589 | 25419 | 20338 | 13778 | 13654 | 13400 | 0 |
| mh | drop templated posts (same first 12 words in >= 20 posts) | 86545 | 25419 | 20338 | 13778 | 13654 | 13356 | 0 |
| mh | drop posts duplicated under different labels (cross-posts) | 86503 | 25404 | 20330 | 13772 | 13647 | 13350 | 0 |
| mh | drop remaining exact/normalised duplicates (keep earliest) | 86384 | 25332 | 20320 | 13753 | 13636 | 13343 | 0 |
| mh | drop near-duplicate clusters spanning labels (MinHash J>=0.9) | 86339 | 25319 | 20308 | 13745 | 13626 | 13341 | 0 |
| mh | drop remaining near-duplicates (MinHash J>=0.9) | 86210 | 25259 | 20294 | 13732 | 13621 | 13304 | 0 |
| mh | keep upvote_ratio >= 0.80 (base pool) | 76851 | 23558 | 18203 | 12220 | 11969 | 10901 | 0 |
| control_real | loaded | 539984 | 0 | 0 | 0 | 0 | 0 | 539984 |
| control_real | drop missing, empty, [removed] or [deleted] bodies | 539984 | 0 | 0 | 0 | 0 | 0 | 539984 |
| control_real | drop bot accounts (AutoModerator, *bot) | 539658 | 0 | 0 | 0 | 0 | 0 | 539658 |
| control_real | drop posts shorter than 50 characters after cleaning | 539216 | 0 | 0 | 0 | 0 | 0 | 539216 |
| control_real | drop templated posts (same first 12 words in >= 20 posts) | 539216 | 0 | 0 | 0 | 0 | 0 | 539216 |
| control_real | drop posts from mental-health subreddits | 539216 | 0 | 0 | 0 | 0 | 0 | 539216 |
| control_real | drop control posts that mention a condition term | 510427 | 0 | 0 | 0 | 0 | 0 | 510427 |
| control_real | drop posts duplicated under different labels (cross-posts) | 510427 | 0 | 0 | 0 | 0 | 0 | 510427 |
| control_real | drop remaining exact/normalised duplicates (keep earliest) | 473075 | 0 | 0 | 0 | 0 | 0 | 473075 |
| control_real | drop control posts identical to a mental-health post | 473075 | 0 | 0 | 0 | 0 | 0 | 473075 |
| control_real | length-matched sample of 20000 control posts | 20001 | 0 | 0 | 0 | 0 | 0 | 20001 |
| control_synthetic | loaded | 151000 | 0 | 0 | 0 | 0 | 0 | 151000 |
| control_synthetic | drop missing, empty, [removed] or [deleted] bodies | 150903 | 0 | 0 | 0 | 0 | 0 | 150903 |
| control_synthetic | drop posts shorter than 50 characters after cleaning | 143320 | 0 | 0 | 0 | 0 | 0 | 143320 |
| control_synthetic | drop templated posts (same first 12 words in >= 20 posts) | 120799 | 0 | 0 | 0 | 0 | 0 | 120799 |
| control_synthetic | drop control posts that mention a condition term | 120629 | 0 | 0 | 0 | 0 | 0 | 120629 |
| control_synthetic | drop posts duplicated under different labels (cross-posts) | 120629 | 0 | 0 | 0 | 0 | 0 | 120629 |
| control_synthetic | drop remaining exact/normalised duplicates (keep earliest) | 109579 | 0 | 0 | 0 | 0 | 0 | 109579 |
| control_synthetic | drop control posts identical to a mental-health post | 109578 | 0 | 0 | 0 | 0 | 0 | 109578 |
| control_synthetic | length-matched sample of 20000 control posts | 20000 | 0 | 0 | 0 | 0 | 0 | 20000 |

## Test results, condition mh5 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 89.33 ± 0.24 | [88.66, 90.01] | 89.31 | 89.36 | 90.47 | 90.47 | 0.878 | 0.987 |
| BERT | 3 | 88.56 ± 0.06 | [87.86, 89.27] | 88.75 | 88.46 | 89.80 | 89.80 | 0.869 | 0.986 |

## Test results, condition mh5-cuedrop0.50 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 89.79 ± 0.20 | [89.15, 90.43] | 89.67 | 89.92 | 90.87 | 90.89 | 0.883 | 0.987 |
| BERT | 3 | 88.82 ± 0.18 | [88.15, 89.50] | 88.99 | 88.71 | 89.99 | 89.99 | 0.872 | 0.987 |

## Test results, condition mh5-cuedrop1.00 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 87.65 ± 0.29 | [86.95, 88.36] | 87.56 | 87.76 | 88.88 | 88.90 | 0.858 | 0.983 |
| BERT | 3 | 87.45 ± 0.66 | [86.76, 88.14] | 87.44 | 87.52 | 88.84 | 88.84 | 0.857 | 0.983 |

## Test results, condition mh6-real (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 1 | 86.92 | [86.14, 87.61] | 86.83 | 87.12 | 88.48 | 88.53 | 0.860 | 0.985 |
| Length-only LR | 1 | 18.87 | [18.14, 19.65] | 21.32 | 23.53 | 22.59 | 18.74 | 0.083 | 0.584 |

## Test results, condition mh6-real-flat (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| DeBERTa-v3 | 3 | 88.52 ± 0.15 | [87.87, 89.12] | 88.43 | 88.64 | 90.02 | 90.05 | 0.878 | 0.988 |
| RoBERTa | 3 | 88.49 ± 0.12 | [87.85, 89.12] | 88.40 | 88.60 | 89.96 | 89.98 | 0.878 | 0.987 |
| MentalRoBERTa | 3 | 88.44 ± 0.19 | [87.80, 89.06] | 88.33 | 88.60 | 89.90 | 89.95 | 0.877 | 0.988 |
| MentalBERT | 3 | 87.58 ± 0.43 | [86.92, 88.21] | 87.51 | 87.79 | 89.12 | 89.19 | 0.868 | 0.987 |
| BERT | 3 | 87.39 ± 0.15 | [86.73, 88.03] | 87.54 | 87.31 | 89.00 | 88.98 | 0.866 | 0.985 |
| PsychBERT | 3 | 87.04 ± 0.37 | [86.37, 87.68] | 87.17 | 87.01 | 88.69 | 88.71 | 0.862 | 0.985 |
| ALBERT | 3 | 87.01 ± 0.10 | [86.33, 87.66] | 87.04 | 87.07 | 88.59 | 88.63 | 0.861 | 0.986 |
| PubMedBERT | 3 | 86.75 ± 0.47 | [86.07, 87.42] | 86.73 | 86.90 | 88.35 | 88.42 | 0.858 | 0.985 |
| DistilBERT | 3 | 86.58 ± 0.37 | [85.90, 87.25] | 86.45 | 86.85 | 88.13 | 88.22 | 0.856 | 0.986 |
| BioBERT | 3 | 86.31 ± 0.21 | [85.64, 86.98] | 86.14 | 86.57 | 87.97 | 88.04 | 0.854 | 0.984 |
| Bio_ClinicalBERT | 3 | 86.03 ± 0.04 | [85.32, 86.70] | 86.04 | 86.10 | 87.77 | 87.81 | 0.851 | 0.984 |
| ClinicalBERT (medicalai) | 3 | 85.68 ± 0.26 | [84.99, 86.35] | 85.58 | 85.80 | 87.42 | 87.46 | 0.847 | 0.983 |
| TF-IDF + LR | 1 | 83.74 | [82.96, 84.53] | 83.74 | 83.78 | 85.62 | 85.63 | 0.825 | 0.978 |
| Length-only LR | 1 | 24.89 | [24.09, 25.70] | 26.90 | 27.83 | 30.37 | 26.89 | 0.157 | 0.642 |

## Test results, condition mh6-real-flat-eramasked (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 87.97 ± 0.45 | [87.30, 88.60] | 87.85 | 88.19 | 89.46 | 89.52 | 0.872 | 0.987 |
| DistilBERT | 3 | 86.72 ± 0.10 | [86.02, 87.36] | 86.71 | 86.76 | 88.38 | 88.41 | 0.858 | 0.985 |

## Test results, condition mh6-synthetic (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 1 | 87.34 | [86.62, 88.05] | 87.13 | 87.67 | 88.88 | 89.00 | 0.865 | 0.987 |
| Length-only LR | 1 | 34.14 | [33.36, 34.96] | 35.48 | 37.70 | 40.17 | 36.87 | 0.289 | 0.731 |

## Test results, condition mh6-synthetic-flat (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 88.43 ± 0.22 | [87.80, 89.05] | 88.39 | 88.54 | 89.95 | 89.98 | 0.877 | 0.988 |
| MentalRoBERTa | 3 | 88.42 ± 0.26 | [87.78, 89.03] | 88.46 | 88.49 | 89.90 | 89.93 | 0.877 | 0.988 |
| DistilBERT | 3 | 86.30 ± 0.14 | [85.60, 86.96] | 86.12 | 86.54 | 87.99 | 88.07 | 0.854 | 0.985 |
| TF-IDF + LR | 1 | 84.10 | [83.33, 84.87] | 83.89 | 84.41 | 85.89 | 86.03 | 0.828 | 0.980 |
| Length-only LR | 1 | 35.18 | [34.35, 36.02] | 36.96 | 38.39 | 40.97 | 38.07 | 0.300 | 0.737 |

## Per-class F1 (%), condition mh5, mean over seeds

| Model | ADHD | Asperger's | Depression | OCD | PTSD | macro |
|---|---|---|---|---|---|---|
| RoBERTa | 92.76 | 84.99 | 85.33 | 94.77 | 88.79 | 89.33 |
| BERT | 92.30 | 83.47 | 84.31 | 94.39 | 88.32 | 88.56 |
| Support (test posts) | 1820 | 1090 | 1222 | 2356 | 1197 |  |

## Per-class F1 (%), condition mh6-real, mean over seeds

| Model | ADHD | Asperger's | Depression | OCD | PTSD | Normal | macro |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 89.92 | 78.73 | 80.59 | 92.58 | 84.76 | 94.95 | 86.92 |
| Length-only LR | 34.20 | 17.86 | 27.77 | 20.02 | 9.94 | 3.42 | 18.87 |
| Support (test posts) | 1820 | 1090 | 1222 | 2356 | 1197 | 2000 |  |

## Per-class F1 (%), condition mh6-synthetic, mean over seeds

| Model | ADHD | Asperger's | Depression | OCD | PTSD | Normal | macro |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 90.14 | 79.11 | 80.67 | 92.32 | 84.78 | 97.04 | 87.34 |
| Length-only LR | 39.54 | 19.77 | 31.12 | 15.41 | 10.84 | 88.15 | 34.14 |
| Support (test posts) | 1820 | 1090 | 1222 | 2356 | 1197 | 2000 |  |

## Paired comparisons of macro-F1 between models

| Condition | Family | A | B | ΔF1 (A−B) | 95% CI | p (bootstrap, Holm) | p (McNemar, Holm) |
|---|---|---|---|---|---|---|---|
| mh5 | vs best | RoBERTa | BERT | 0.77 | [0.33, 1.23] | 0.002 | <0.001 |
| mh5-cuedrop0.50 | vs best | RoBERTa | BERT | 0.97 | [0.51, 1.44] | <0.001 | 0.002 |
| mh5-cuedrop1.00 | vs best | RoBERTa | BERT | 0.20 | [-0.33, 0.74] | 0.442 | 0.895 |
| mh6-real | vs best | TF-IDF + LR | Length-only LR | 68.06 | [67.04, 69.08] | <0.001 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | RoBERTa | 0.03 | [-0.35, 0.42] | 1.000 | 1.000 |
| mh6-real-flat | vs best | DeBERTa-v3 | MentalRoBERTa | 0.08 | [-0.29, 0.46] | 1.000 | 1.000 |
| mh6-real-flat | vs best | DeBERTa-v3 | MentalBERT | 0.94 | [0.53, 1.34] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | BERT | 1.13 | [0.69, 1.58] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | PsychBERT | 1.47 | [1.05, 1.89] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | ALBERT | 1.50 | [1.06, 1.91] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | PubMedBERT | 1.77 | [1.30, 2.21] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | DistilBERT | 1.94 | [1.49, 2.36] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | BioBERT | 2.21 | [1.76, 2.66] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | Bio_ClinicalBERT | 2.49 | [2.01, 2.94] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | ClinicalBERT (medicalai) | 2.83 | [2.31, 3.33] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | TF-IDF + LR | 4.78 | [4.13, 5.44] | 0.013 | <0.001 |
| mh6-real-flat | vs best | DeBERTa-v3 | Length-only LR | 63.62 | [62.60, 64.66] | 0.013 | <0.001 |
| mh6-real-flat | general vs domain | RoBERTa | MentalRoBERTa | 0.05 | [-0.27, 0.35] | 0.716 | 1.000 |
| mh6-real-flat | general vs domain | BERT | MentalBERT | -0.19 | [-0.56, 0.19] | 0.716 | 1.000 |
| mh6-real-flat | general vs domain | BERT | BioBERT | 1.08 | [0.64, 1.54] | 0.007 | 0.033 |
| mh6-real-flat | general vs domain | BERT | PubMedBERT | 0.64 | [0.17, 1.07] | 0.044 | 0.090 |
| mh6-real-flat | general vs domain | BERT | Bio_ClinicalBERT | 1.36 | [0.89, 1.80] | 0.007 | <0.001 |
| mh6-real-flat | general vs domain | DistilBERT | ClinicalBERT (medicalai) | 0.89 | [0.45, 1.34] | 0.007 | 0.156 |
| mh6-real-flat | general vs domain | BERT | PsychBERT | 0.35 | [-0.03, 0.74] | 0.234 | 1.000 |
| mh6-real-flat-eramasked | vs best | RoBERTa | DistilBERT | 1.25 | [0.78, 1.71] | <0.001 | <0.001 |
| mh6-synthetic | vs best | TF-IDF + LR | Length-only LR | 53.21 | [52.17, 54.23] | <0.001 | <0.001 |
| mh6-synthetic-flat | vs best | RoBERTa | MentalRoBERTa | 0.02 | [-0.30, 0.33] | 0.895 | 0.142 |
| mh6-synthetic-flat | vs best | RoBERTa | DistilBERT | 2.13 | [1.70, 2.59] | 0.004 | <0.001 |
| mh6-synthetic-flat | vs best | RoBERTa | TF-IDF + LR | 4.34 | [3.69, 4.99] | 0.004 | <0.001 |
| mh6-synthetic-flat | vs best | RoBERTa | Length-only LR | 53.25 | [52.23, 54.33] | 0.004 | <0.001 |
| mh6-synthetic-flat | general vs domain | RoBERTa | MentalRoBERTa | 0.02 | [-0.30, 0.33] | 0.895 | 0.142 |

## Normal class: in-distribution F1, recall on the OTHER control type, and control-vs-MH AUC (length-only baseline exposes length shortcuts)

| Trained with | Model | Normal F1 | Avg F1, 5 MH classes | Macro-F1 (6) | Normal recall, other control type | Macro-F1, other control type | Control-vs-MH AUC | Control-vs-MH AUC, other type |
|---|---|---|---|---|---|---|---|---|
| mh6-real | Length-only LR | 3.42 | 21.96 | 18.87 | 0.15 | 18.92 | 0.505 | 0.151 |
| mh6-real | TF-IDF + LR | 94.95 | 85.32 | 86.92 | 54.55 | 78.57 | 0.996 | 0.966 |
| mh6-real-flat | ALBERT | 97.87 | 84.84 | 87.01 | 12.73 | 67.04 |  |  |
| mh6-real-flat | BERT | 98.07 | 85.25 | 87.39 | 18.68 | 68.93 |  |  |
| mh6-real-flat | DistilBERT | 97.49 | 84.40 | 86.58 | 10.75 | 65.82 |  |  |
| mh6-real-flat | BioBERT | 97.57 | 84.06 | 86.31 | 12.58 | 66.28 |  |  |
| mh6-real-flat | Bio_ClinicalBERT | 97.33 | 83.77 | 86.03 | 11.67 | 65.86 |  |  |
| mh6-real-flat | Length-only LR | 48.35 | 20.20 | 24.89 | 29.00 | 21.13 | 0.765 | 0.663 |
| mh6-real-flat | ClinicalBERT (medicalai) | 96.93 | 83.43 | 85.68 | 10.58 | 64.99 |  |  |
| mh6-real-flat | MentalBERT | 98.37 | 85.42 | 87.58 | 24.75 | 70.98 |  |  |
| mh6-real-flat | MentalRoBERTa | 98.66 | 86.40 | 88.44 | 10.28 | 67.50 |  |  |
| mh6-real-flat | PubMedBERT | 97.75 | 84.55 | 86.75 | 14.72 | 67.30 |  |  |
| mh6-real-flat | DeBERTa-v3 | 98.64 | 86.50 | 88.52 | 14.23 | 68.81 |  |  |
| mh6-real-flat | PsychBERT | 97.85 | 84.88 | 87.04 | 13.62 | 67.00 |  |  |
| mh6-real-flat | RoBERTa | 98.60 | 86.47 | 88.49 | 10.88 | 67.47 |  |  |
| mh6-real-flat | TF-IDF + LR | 94.18 | 81.66 | 83.74 | 14.05 | 65.54 | 0.996 | 0.930 |
| mh6-real-flat-eramasked | DistilBERT | 97.61 | 84.54 | 86.72 | 9.00 | 65.38 |  |  |
| mh6-real-flat-eramasked | RoBERTa | 98.56 | 85.86 | 87.97 | 13.63 | 67.98 |  |  |
| mh6-synthetic | Length-only LR | 88.15 | 23.34 | 34.14 | 3.85 | 18.34 | 0.974 | 0.492 |
| mh6-synthetic | TF-IDF + LR | 97.04 | 85.40 | 87.34 | 21.90 | 70.56 | 0.998 | 0.950 |
| mh6-synthetic-flat | DistilBERT | 97.26 | 84.11 | 86.30 | 22.55 | 69.70 |  |  |
| mh6-synthetic-flat | Length-only LR | 90.12 | 24.20 | 35.18 | 7.30 | 20.18 | 0.983 | 0.634 |
| mh6-synthetic-flat | MentalRoBERTa | 99.41 | 86.22 | 88.42 | 1.77 | 64.12 |  |  |
| mh6-synthetic-flat | RoBERTa | 99.13 | 86.29 | 88.43 | 1.75 | 64.12 |  |  |
| mh6-synthetic-flat | TF-IDF + LR | 95.70 | 81.78 | 84.10 | 15.85 | 66.10 | 0.997 | 0.934 |

## Efficiency (mh5): parameters (M), training time (min), epochs, inference throughput (posts/s), batch-1 latency (ms), peak training memory (GB)

| Model | params_m | params_nonemb_m | train_time_min | epochs_run | best_epoch | posts_per_s | latency_ms | peak_train_mem_gb | macro_f1 |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 124.6 | 86.0 | 21.2 | 5.0 | 4.3 | 1464.6 | 10.7 | 8.6 | 89.33 |
| BERT | 109.5 | 86.0 | 18.8 | 5.0 | 3.3 | 1505.1 | 10.1 | 8.4 | 88.56 |

## External validation: macro-F1 on an independent dataset vs. in-domain test

| condition | Model | external_f1 | sd | n | in_domain_f1 |
|---|---|---|---|---|---|
| mh5 | BERT | 77.81 | 1.03 | 168910.0 | 88.56 |
| mh5 | RoBERTa | 77.07 | 1.11 | 168910.0 | 89.33 |
| mh5-cuedrop0.50 | BERT | 75.88 | 1.99 | 168910.0 | 88.82 |
| mh5-cuedrop0.50 | RoBERTa | 76.59 | 0.62 | 168910.0 | 89.79 |
| mh5-cuedrop1.00 | BERT | 70.60 | 2.55 | 168910.0 | 87.45 |
| mh5-cuedrop1.00 | RoBERTa | 72.78 | 0.77 | 168910.0 | 87.65 |
| mh6-real-flat | ALBERT | 74.44 | 1.03 | 168906.0 | 87.01 |
| mh6-real-flat | BERT | 75.25 | 2.22 | 168906.0 | 87.39 |
| mh6-real-flat | DistilBERT | 75.87 | 1.68 | 168906.0 | 86.58 |
| mh6-real-flat | BioBERT | 72.83 | 0.96 | 168906.0 | 86.31 |
| mh6-real-flat | Bio_ClinicalBERT | 74.13 | 2.02 | 168906.0 | 86.03 |
| mh6-real-flat | ClinicalBERT (medicalai) | 72.22 | 0.31 | 168906.0 | 85.68 |
| mh6-real-flat | MentalBERT | 75.44 | 1.03 | 168906.0 | 87.58 |
| mh6-real-flat | MentalRoBERTa | 76.38 | 1.93 | 168906.0 | 88.44 |
| mh6-real-flat | PubMedBERT | 75.09 | 1.97 | 168906.0 | 86.75 |
| mh6-real-flat | DeBERTa-v3 | 75.72 | 1.84 | 168906.0 | 88.52 |
| mh6-real-flat | PsychBERT | 75.65 | 2.24 | 168906.0 | 87.04 |
| mh6-real-flat | RoBERTa | 75.22 | 1.72 | 168906.0 | 88.49 |
| mh6-real-flat-eramasked | DistilBERT | 74.75 | 1.92 | 168906.0 | 86.72 |
| mh6-real-flat-eramasked | RoBERTa | 76.26 | 1.25 | 168906.0 | 87.97 |
