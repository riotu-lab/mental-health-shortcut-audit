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
| DeBERTa-v3 | 3 | 89.58 ± 0.49 | [88.94, 90.23] | 89.46 | 89.75 | 90.70 | 90.73 | 0.881 | 0.988 |
| MentalRoBERTa | 3 | 89.40 ± 0.26 | [88.74, 90.07] | 89.32 | 89.54 | 90.51 | 90.55 | 0.879 | 0.988 |
| RoBERTa | 3 | 89.17 ± 0.35 | [88.54, 89.84] | 89.27 | 89.17 | 90.31 | 90.30 | 0.876 | 0.987 |
| BERT | 3 | 88.81 ± 0.08 | [88.15, 89.49] | 88.74 | 88.99 | 89.96 | 90.01 | 0.872 | 0.987 |
| MentalBERT | 3 | 88.81 ± 0.11 | [88.14, 89.50] | 88.80 | 88.94 | 89.93 | 89.97 | 0.871 | 0.987 |
| ALBERT | 3 | 88.36 ± 0.51 | [87.68, 89.03] | 88.31 | 88.50 | 89.58 | 89.62 | 0.867 | 0.986 |
| PsychBERT | 3 | 88.36 ± 0.34 | [87.69, 89.04] | 88.50 | 88.25 | 89.58 | 89.58 | 0.866 | 0.985 |
| DistilBERT | 3 | 88.30 ± 0.32 | [87.61, 89.00] | 88.22 | 88.42 | 89.55 | 89.58 | 0.866 | 0.986 |
| BioBERT | 3 | 88.14 ± 0.09 | [87.41, 88.81] | 87.99 | 88.35 | 89.33 | 89.39 | 0.864 | 0.985 |
| PubMedBERT | 3 | 87.78 ± 0.17 | [87.07, 88.48] | 87.64 | 88.02 | 89.02 | 89.08 | 0.860 | 0.986 |
| Bio_ClinicalBERT | 3 | 87.60 ± 0.35 | [86.90, 88.31] | 87.55 | 87.73 | 88.87 | 88.91 | 0.858 | 0.985 |
| ClinicalBERT (medicalai) | 3 | 87.11 ± 0.24 | [86.39, 87.81] | 87.18 | 87.13 | 88.41 | 88.42 | 0.852 | 0.984 |
| TF-IDF + LR | 1 | 86.10 | [85.28, 86.86] | 85.94 | 86.35 | 87.40 | 87.49 | 0.839 | 0.981 |
| Length-only LR | 1 | 25.09 | [24.12, 26.05] | 27.42 | 28.33 | 28.48 | 25.83 | 0.107 | 0.606 |

## Test results, condition mh5-masked (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 83.04 ± 0.50 | [82.25, 83.83] | 83.06 | 83.09 | 84.30 | 84.32 | 0.799 | 0.972 |
| RoBERTa | 3 | 82.76 ± 0.24 | [81.96, 83.58] | 82.72 | 82.81 | 84.04 | 84.05 | 0.796 | 0.971 |
| BERT | 3 | 81.93 ± 0.27 | [81.10, 82.74] | 81.85 | 82.09 | 83.26 | 83.30 | 0.786 | 0.969 |
| TF-IDF + LR | 1 | 77.62 | [76.68, 78.57] | 77.53 | 77.74 | 79.09 | 79.14 | 0.732 | 0.952 |

## Test results, condition mh5-matched0.85 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 89.65 ± 0.28 | [88.99, 90.32] | 89.70 | 89.62 | 90.79 | 90.79 | 0.882 | 0.986 |
| RoBERTa | 3 | 89.50 ± 0.31 | [88.86, 90.16] | 89.49 | 89.54 | 90.62 | 90.62 | 0.880 | 0.986 |
| DistilBERT | 3 | 88.32 ± 0.21 | [87.66, 89.00] | 88.50 | 88.18 | 89.54 | 89.52 | 0.866 | 0.986 |
| BioBERT | 3 | 87.97 ± 0.23 | [87.25, 88.65] | 87.80 | 88.28 | 89.11 | 89.20 | 0.861 | 0.985 |
| Bio_ClinicalBERT | 3 | 87.27 ± 0.20 | [86.56, 87.96] | 87.28 | 87.35 | 88.58 | 88.59 | 0.854 | 0.984 |
| TF-IDF + LR | 3 | 85.86 ± 0.09 | [85.05, 86.67] | 85.68 | 86.15 | 87.20 | 87.29 | 0.837 | 0.981 |

## Test results, condition mh5-matched0.90 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 89.66 ± 0.08 | [89.02, 90.33] | 89.63 | 89.74 | 90.78 | 90.80 | 0.882 | 0.987 |
| RoBERTa | 3 | 88.98 ± 0.12 | [88.35, 89.69] | 89.03 | 88.98 | 90.13 | 90.13 | 0.874 | 0.986 |
| DistilBERT | 3 | 88.05 ± 0.34 | [87.35, 88.74] | 88.16 | 88.03 | 89.28 | 89.29 | 0.863 | 0.986 |
| BioBERT | 3 | 87.57 ± 0.26 | [86.86, 88.27] | 87.47 | 87.76 | 88.80 | 88.85 | 0.857 | 0.985 |
| Bio_ClinicalBERT | 3 | 87.26 ± 0.10 | [86.56, 87.95] | 87.23 | 87.37 | 88.51 | 88.55 | 0.853 | 0.984 |
| TF-IDF + LR | 3 | 85.84 ± 0.23 | [85.08, 86.60] | 85.84 | 85.94 | 87.20 | 87.25 | 0.836 | 0.981 |

## Test results, condition mh5-matched0.95 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 89.31 ± 0.28 | [88.68, 89.96] | 89.44 | 89.28 | 90.42 | 90.43 | 0.877 | 0.986 |
| RoBERTa | 3 | 89.25 ± 0.33 | [88.63, 89.93] | 89.32 | 89.28 | 90.34 | 90.35 | 0.876 | 0.986 |
| DistilBERT | 3 | 87.73 ± 0.20 | [87.04, 88.43] | 87.96 | 87.59 | 88.97 | 88.96 | 0.859 | 0.985 |
| BioBERT | 3 | 87.53 ± 0.07 | [86.82, 88.21] | 87.53 | 87.58 | 88.81 | 88.82 | 0.857 | 0.984 |
| Bio_ClinicalBERT | 3 | 86.97 ± 0.13 | [86.24, 87.70] | 87.04 | 87.00 | 88.35 | 88.36 | 0.851 | 0.983 |
| TF-IDF + LR | 3 | 85.85 ± 0.07 | [85.09, 86.59] | 85.97 | 85.92 | 87.22 | 87.27 | 0.837 | 0.980 |

## Test results, condition mh5-upvote0.85 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 89.61 ± 0.25 | [88.96, 90.28] | 89.51 | 89.72 | 90.74 | 90.77 | 0.881 | 0.987 |
| RoBERTa | 3 | 89.34 ± 0.29 | [88.70, 89.98] | 89.25 | 89.45 | 90.44 | 90.46 | 0.878 | 0.987 |
| DistilBERT | 3 | 88.18 ± 0.41 | [87.49, 88.88] | 88.04 | 88.37 | 89.40 | 89.44 | 0.864 | 0.986 |
| BioBERT | 3 | 87.84 ± 0.32 | [87.13, 88.54] | 87.67 | 88.11 | 89.02 | 89.09 | 0.860 | 0.986 |
| Bio_ClinicalBERT | 3 | 87.55 ± 0.08 | [86.84, 88.26] | 87.28 | 87.96 | 88.74 | 88.84 | 0.856 | 0.985 |
| TF-IDF + LR | 1 | 85.98 | [85.20, 86.76] | 85.92 | 86.14 | 87.31 | 87.37 | 0.838 | 0.981 |

## Test results, condition mh5-upvote0.90 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 89.45 ± 0.17 | [88.81, 90.14] | 89.37 | 89.58 | 90.53 | 90.55 | 0.879 | 0.987 |
| MentalRoBERTa | 3 | 89.35 ± 0.08 | [88.69, 90.01] | 89.39 | 89.33 | 90.53 | 90.53 | 0.879 | 0.985 |
| DistilBERT | 3 | 87.97 ± 0.19 | [87.27, 88.68] | 87.90 | 88.13 | 89.22 | 89.27 | 0.862 | 0.985 |
| BioBERT | 3 | 87.84 ± 0.22 | [87.11, 88.51] | 87.78 | 87.94 | 89.07 | 89.09 | 0.860 | 0.984 |
| Bio_ClinicalBERT | 3 | 87.43 ± 0.28 | [86.73, 88.13] | 87.41 | 87.51 | 88.71 | 88.74 | 0.856 | 0.984 |
| TF-IDF + LR | 1 | 85.80 | [85.00, 86.62] | 85.71 | 86.04 | 87.14 | 87.23 | 0.836 | 0.981 |

## Test results, condition mh5-upvote0.95 (mean ± SD over seeds; 95% bootstrap CI; n = 7,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 89.29 ± 0.32 | [88.65, 89.95] | 89.34 | 89.29 | 90.44 | 90.45 | 0.878 | 0.987 |
| RoBERTa | 3 | 89.10 ± 0.11 | [88.45, 89.79] | 89.17 | 89.09 | 90.30 | 90.30 | 0.876 | 0.986 |
| DistilBERT | 3 | 87.95 ± 0.19 | [87.24, 88.66] | 88.25 | 87.84 | 89.21 | 89.19 | 0.862 | 0.985 |
| BioBERT | 3 | 87.29 ± 0.17 | [86.53, 87.94] | 87.28 | 87.35 | 88.58 | 88.61 | 0.854 | 0.984 |
| Bio_ClinicalBERT | 3 | 87.28 ± 0.18 | [86.58, 87.98] | 87.58 | 87.12 | 88.65 | 88.61 | 0.855 | 0.984 |
| TF-IDF + LR | 1 | 85.62 | [84.81, 86.41] | 85.79 | 85.65 | 87.01 | 87.05 | 0.834 | 0.980 |

## Test results, condition mh6-real (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 3 | 90.92 ± 0.10 | [90.32, 91.47] | 90.84 | 91.02 | 92.19 | 92.21 | 0.905 | 0.991 |
| DeBERTa-v3 | 3 | 90.78 ± 0.19 | [90.19, 91.34] | 90.67 | 90.91 | 92.03 | 92.05 | 0.903 | 0.991 |
| MentalRoBERTa | 3 | 90.73 ± 0.11 | [90.12, 91.28] | 90.72 | 90.75 | 92.09 | 92.09 | 0.903 | 0.991 |
| MentalBERT | 3 | 90.11 ± 0.06 | [89.51, 90.70] | 89.99 | 90.29 | 91.42 | 91.47 | 0.895 | 0.990 |
| BERT | 3 | 89.77 ± 0.15 | [89.16, 90.35] | 89.85 | 89.73 | 91.09 | 91.08 | 0.891 | 0.989 |
| PsychBERT | 3 | 89.43 ± 0.49 | [88.82, 90.00] | 89.38 | 89.58 | 90.76 | 90.81 | 0.887 | 0.989 |
| DistilBERT | 3 | 89.26 ± 0.21 | [88.64, 89.86] | 89.14 | 89.45 | 90.62 | 90.67 | 0.886 | 0.990 |
| ALBERT | 3 | 89.23 ± 0.10 | [88.61, 89.82] | 89.22 | 89.30 | 90.61 | 90.63 | 0.886 | 0.989 |
| PubMedBERT | 3 | 89.06 ± 0.19 | [88.44, 89.66] | 89.01 | 89.19 | 90.43 | 90.48 | 0.883 | 0.989 |
| BioBERT | 3 | 88.88 ± 0.11 | [88.24, 89.50] | 88.85 | 89.00 | 90.27 | 90.30 | 0.881 | 0.989 |
| Bio_ClinicalBERT | 3 | 88.61 ± 0.15 | [87.98, 89.22] | 88.47 | 88.83 | 90.03 | 90.08 | 0.879 | 0.989 |
| ClinicalBERT (medicalai) | 3 | 88.23 ± 0.28 | [87.59, 88.84] | 88.32 | 88.20 | 89.70 | 89.69 | 0.874 | 0.987 |
| TF-IDF + LR | 1 | 86.99 | [86.22, 87.70] | 86.90 | 87.19 | 88.53 | 88.58 | 0.860 | 0.985 |
| Length-only LR | 1 | 18.87 | [18.14, 19.65] | 21.32 | 23.53 | 22.59 | 18.74 | 0.083 | 0.584 |

## Test results, condition mh6-synthetic (mean ± SD over seeds; 95% bootstrap CI; n = 9,685 test posts)

| Model | Seeds | Macro-F1 | 95% CI | Macro-P | Macro-R | Accuracy | Weighted-F1 | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 3 | 91.13 ± 0.09 | [90.55, 91.66] | 91.07 | 91.29 | 92.39 | 92.44 | 0.907 | 0.992 |
| RoBERTa | 3 | 90.91 ± 0.44 | [90.31, 91.46] | 90.71 | 91.15 | 92.19 | 92.23 | 0.905 | 0.992 |
| DistilBERT | 3 | 89.65 ± 0.09 | [89.03, 90.24] | 89.55 | 89.79 | 91.06 | 91.10 | 0.891 | 0.990 |
| TF-IDF + LR | 1 | 87.34 | [86.62, 88.04] | 87.13 | 87.66 | 88.88 | 89.00 | 0.865 | 0.987 |
| Length-only LR | 1 | 34.19 | [33.41, 35.01] | 35.52 | 37.73 | 40.21 | 36.93 | 0.289 | 0.731 |

## Per-class F1 (%), condition mh5, mean over seeds

| Model | ADHD | Asperger's | Depression | OCD | PTSD | macro |
|---|---|---|---|---|---|---|
| DeBERTa-v3 | 93.12 | 85.01 | 85.58 | 94.95 | 89.25 | 89.58 |
| MentalRoBERTa | 93.06 | 85.35 | 85.10 | 94.75 | 88.74 | 89.40 |
| RoBERTa | 92.91 | 84.42 | 85.30 | 94.34 | 88.86 | 89.17 |
| BERT | 92.31 | 84.43 | 83.94 | 94.60 | 88.78 | 88.81 |
| MentalBERT | 92.55 | 83.97 | 84.58 | 94.15 | 88.81 | 88.81 |
| ALBERT | 92.33 | 83.65 | 83.91 | 94.25 | 87.67 | 88.36 |
| PsychBERT | 92.31 | 83.34 | 83.64 | 93.95 | 88.54 | 88.36 |
| DistilBERT | 92.48 | 82.86 | 84.17 | 94.10 | 87.90 | 88.30 |
| BioBERT | 92.30 | 82.75 | 83.74 | 93.80 | 88.09 | 88.14 |
| PubMedBERT | 92.29 | 82.70 | 83.09 | 93.62 | 87.21 | 87.78 |
| Bio_ClinicalBERT | 92.43 | 81.88 | 83.07 | 93.25 | 87.35 | 87.60 |
| ClinicalBERT (medicalai) | 91.95 | 82.00 | 82.31 | 92.85 | 86.42 | 87.11 |
| TF-IDF + LR | 90.22 | 80.77 | 81.32 | 92.70 | 85.48 | 86.10 |
| Length-only LR | 39.55 | 20.79 | 32.66 | 21.68 | 10.78 | 25.09 |
| Support (test posts) | 1820 | 1090 | 1222 | 2356 | 1197 |  |

## Per-class F1 (%), condition mh6-real, mean over seeds

| Model | ADHD | Asperger's | Depression | OCD | PTSD | Normal | macro |
|---|---|---|---|---|---|---|---|
| RoBERTa | 92.98 | 84.92 | 85.43 | 94.45 | 88.64 | 99.11 | 90.92 |
| DeBERTa-v3 | 93.22 | 84.68 | 85.16 | 95.03 | 89.13 | 97.46 | 90.78 |
| MentalRoBERTa | 93.00 | 84.48 | 84.76 | 94.71 | 88.35 | 99.07 | 90.73 |
| MentalBERT | 92.39 | 83.45 | 84.25 | 94.65 | 88.50 | 97.45 | 90.11 |
| BERT | 91.92 | 83.53 | 84.09 | 94.22 | 88.06 | 96.81 | 89.77 |
| PsychBERT | 91.64 | 83.03 | 82.99 | 94.01 | 87.93 | 97.01 | 89.43 |
| DistilBERT | 91.87 | 82.23 | 83.29 | 94.11 | 87.53 | 96.49 | 89.26 |
| ALBERT | 91.50 | 82.25 | 83.28 | 93.98 | 87.60 | 96.76 | 89.23 |
| PubMedBERT | 91.94 | 81.80 | 82.99 | 93.76 | 87.47 | 96.38 | 89.06 |
| BioBERT | 92.08 | 81.95 | 82.53 | 93.43 | 86.98 | 96.30 | 88.88 |
| Bio_ClinicalBERT | 91.91 | 82.06 | 82.38 | 93.49 | 85.72 | 96.09 | 88.61 |
| ClinicalBERT (medicalai) | 91.71 | 80.80 | 82.01 | 92.89 | 86.29 | 95.67 | 88.23 |
| TF-IDF + LR | 89.94 | 78.97 | 80.56 | 92.56 | 84.92 | 95.00 | 86.99 |
| Length-only LR | 34.20 | 17.86 | 27.77 | 20.02 | 9.94 | 3.42 | 18.87 |
| Support (test posts) | 1820 | 1090 | 1222 | 2356 | 1197 | 2000 |  |

## Per-class F1 (%), condition mh6-synthetic, mean over seeds

| Model | ADHD | Asperger's | Depression | OCD | PTSD | Normal | macro |
|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 92.61 | 84.81 | 85.19 | 94.74 | 89.44 | 99.97 | 91.13 |
| RoBERTa | 92.72 | 84.80 | 85.18 | 94.29 | 88.49 | 99.97 | 90.91 |
| DistilBERT | 92.43 | 82.60 | 83.58 | 93.80 | 87.29 | 98.22 | 89.65 |
| TF-IDF + LR | 90.14 | 78.95 | 80.73 | 92.36 | 84.85 | 96.99 | 87.34 |
| Length-only LR | 39.55 | 19.87 | 31.13 | 15.56 | 10.83 | 88.19 | 34.19 |
| Support (test posts) | 1820 | 1090 | 1222 | 2356 | 1197 | 2000 |  |

## Paired comparisons of macro-F1 between models

| Condition | Family | A | B | ΔF1 (A−B) | 95% CI | p (bootstrap, Holm) | p (McNemar, Holm) |
|---|---|---|---|---|---|---|---|
| mh5 | vs best | DeBERTa-v3 | MentalRoBERTa | 0.18 | [-0.22, 0.63] | 0.391 | 0.352 |
| mh5 | vs best | DeBERTa-v3 | RoBERTa | 0.41 | [-0.00, 0.83] | 0.104 | 0.117 |
| mh5 | vs best | DeBERTa-v3 | BERT | 0.77 | [0.33, 1.22] | 0.013 | 0.023 |
| mh5 | vs best | DeBERTa-v3 | MentalBERT | 0.77 | [0.32, 1.21] | 0.013 | 0.003 |
| mh5 | vs best | DeBERTa-v3 | ALBERT | 1.22 | [0.80, 1.69] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | PsychBERT | 1.22 | [0.78, 1.73] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | DistilBERT | 1.28 | [0.82, 1.75] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | BioBERT | 1.45 | [0.98, 1.96] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | PubMedBERT | 1.80 | [1.34, 2.27] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | Bio_ClinicalBERT | 1.98 | [1.52, 2.51] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | ClinicalBERT (medicalai) | 2.47 | [1.98, 3.01] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | TF-IDF + LR | 3.48 | [2.79, 4.20] | 0.013 | <0.001 |
| mh5 | vs best | DeBERTa-v3 | Length-only LR | 64.49 | [63.34, 65.68] | 0.013 | <0.001 |
| mh5 | general vs domain | RoBERTa | MentalRoBERTa | -0.24 | [-0.56, 0.12] | 0.380 | 0.633 |
| mh5 | general vs domain | BERT | MentalBERT | 0.00 | [-0.36, 0.36] | 0.980 | 0.633 |
| mh5 | general vs domain | BERT | BioBERT | 0.68 | [0.21, 1.13] | 0.016 | 0.002 |
| mh5 | general vs domain | BERT | PubMedBERT | 1.03 | [0.60, 1.48] | 0.007 | <0.001 |
| mh5 | general vs domain | BERT | Bio_ClinicalBERT | 1.22 | [0.78, 1.67] | 0.007 | <0.001 |
| mh5 | general vs domain | DistilBERT | ClinicalBERT (medicalai) | 1.19 | [0.72, 1.66] | 0.007 | <0.001 |
| mh5 | general vs domain | BERT | PsychBERT | 0.46 | [0.06, 0.86] | 0.090 | 0.040 |
| mh5-masked | vs best | MentalRoBERTa | RoBERTa | 0.28 | [-0.15, 0.72] | 0.202 | 0.925 |
| mh5-masked | vs best | MentalRoBERTa | BERT | 1.11 | [0.56, 1.68] | 0.003 | 0.007 |
| mh5-masked | vs best | MentalRoBERTa | TF-IDF + LR | 5.42 | [4.52, 6.27] | 0.003 | <0.001 |
| mh5-masked | general vs domain | RoBERTa | MentalRoBERTa | -0.28 | [-0.72, 0.15] | 0.202 | 0.925 |
| mh6-real | vs best | RoBERTa | DeBERTa-v3 | 0.14 | [-0.25, 0.50] | 0.505 | 0.087 |
| mh6-real | vs best | RoBERTa | MentalRoBERTa | 0.19 | [-0.12, 0.50] | 0.418 | 0.324 |
| mh6-real | vs best | RoBERTa | MentalBERT | 0.81 | [0.42, 1.20] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | BERT | 1.15 | [0.73, 1.56] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | PsychBERT | 1.49 | [1.10, 1.90] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | DistilBERT | 1.66 | [1.23, 2.09] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | ALBERT | 1.69 | [1.29, 2.10] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | PubMedBERT | 1.86 | [1.42, 2.28] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | BioBERT | 2.04 | [1.61, 2.48] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | Bio_ClinicalBERT | 2.31 | [1.86, 2.76] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | ClinicalBERT (medicalai) | 2.69 | [2.22, 3.14] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | TF-IDF + LR | 3.93 | [3.30, 4.56] | 0.013 | <0.001 |
| mh6-real | vs best | RoBERTa | Length-only LR | 72.05 | [71.10, 72.96] | 0.013 | <0.001 |
| mh6-real | general vs domain | RoBERTa | MentalRoBERTa | 0.19 | [-0.12, 0.50] | 0.209 | 0.461 |
| mh6-real | general vs domain | BERT | MentalBERT | -0.34 | [-0.67, -0.02] | 0.108 | 0.415 |
| mh6-real | general vs domain | BERT | BioBERT | 0.89 | [0.47, 1.30] | 0.007 | 0.071 |
| mh6-real | general vs domain | BERT | PubMedBERT | 0.72 | [0.29, 1.11] | 0.007 | 0.060 |
| mh6-real | general vs domain | BERT | Bio_ClinicalBERT | 1.16 | [0.73, 1.56] | 0.007 | <0.001 |
| mh6-real | general vs domain | DistilBERT | ClinicalBERT (medicalai) | 1.03 | [0.61, 1.48] | 0.007 | 0.002 |
| mh6-real | general vs domain | BERT | PsychBERT | 0.34 | [-0.02, 0.67] | 0.124 | 0.461 |
| mh6-synthetic | vs best | MentalRoBERTa | RoBERTa | 0.22 | [-0.04, 0.48] | 0.115 | 0.014 |
| mh6-synthetic | vs best | MentalRoBERTa | DistilBERT | 1.47 | [1.07, 1.87] | 0.004 | <0.001 |
| mh6-synthetic | vs best | MentalRoBERTa | TF-IDF + LR | 3.79 | [3.19, 4.38] | 0.004 | <0.001 |
| mh6-synthetic | vs best | MentalRoBERTa | Length-only LR | 56.94 | [55.95, 57.88] | 0.004 | <0.001 |
| mh6-synthetic | general vs domain | RoBERTa | MentalRoBERTa | -0.22 | [-0.48, 0.04] | 0.115 | 0.014 |

## Upvote-ratio filtering of training data vs. size- and class-matched random subsamples (fixed test set)

| Model | τ | Train posts | Retained | Filtered F1 | Random same-size F1 | Δ filt−random [CI] | p (Holm) | Δ filt−τ0.80 [CI] | p (Holm)  |
|---|---|---|---|---|---|---|---|---|---|
| DistilBERT | 0.80 | 61,481 | 100.0 | 88.30 ± 0.32 |  |  |  |  |  |
| DistilBERT | 0.85 | 57,141 | 92.9 | 88.18 ± 0.41 | 88.32 ± 0.21 | -0.15 [-0.47, 0.17] | 1.000 | -0.12 [-0.44, 0.20] | 1.000 |
| DistilBERT | 0.90 | 53,629 | 87.2 | 87.97 ± 0.19 | 88.05 ± 0.34 | -0.08 [-0.44, 0.25] | 1.000 | -0.33 [-0.66, -0.02] | 0.663 |
| DistilBERT | 0.95 | 49,140 | 79.9 | 87.95 ± 0.19 | 87.73 ± 0.20 | 0.21 [-0.13, 0.58] | 1.000 | -0.35 [-0.76, 0.03] | 1.000 |
| BioBERT | 0.80 | 61,481 | 100.0 | 88.14 ± 0.09 |  |  |  |  |  |
| BioBERT | 0.85 | 57,141 | 92.9 | 87.84 ± 0.32 | 87.97 ± 0.23 | -0.12 [-0.46, 0.20] | 1.000 | -0.29 [-0.65, 0.07] | 1.000 |
| BioBERT | 0.90 | 53,629 | 87.2 | 87.84 ± 0.22 | 87.57 ± 0.26 | 0.27 [-0.10, 0.61] | 1.000 | -0.30 [-0.63, 0.05] | 1.000 |
| BioBERT | 0.95 | 49,140 | 79.9 | 87.29 ± 0.17 | 87.53 ± 0.07 | -0.24 [-0.57, 0.08] | 1.000 | -0.85 [-1.19, -0.50] | 0.018 |
| Bio_ClinicalBERT | 0.80 | 61,481 | 100.0 | 87.60 ± 0.35 |  |  |  |  |  |
| Bio_ClinicalBERT | 0.85 | 57,141 | 92.9 | 87.55 ± 0.08 | 87.27 ± 0.20 | 0.28 [-0.09, 0.66] | 1.000 | -0.04 [-0.38, 0.30] | 1.000 |
| Bio_ClinicalBERT | 0.90 | 53,629 | 87.2 | 87.43 ± 0.28 | 87.26 ± 0.10 | 0.17 [-0.21, 0.52] | 1.000 | -0.17 [-0.52, 0.18] | 1.000 |
| Bio_ClinicalBERT | 0.95 | 49,140 | 79.9 | 87.28 ± 0.18 | 86.97 ± 0.13 | 0.32 [-0.02, 0.68] | 1.000 | -0.31 [-0.67, 0.05] | 1.000 |
| MentalRoBERTa | 0.80 | 61,481 | 100.0 | 89.40 ± 0.26 |  |  |  |  |  |
| MentalRoBERTa | 0.85 | 57,141 | 92.9 | 89.61 ± 0.25 | 89.65 ± 0.28 | -0.04 [-0.34, 0.28] | 1.000 | 0.21 [-0.11, 0.54] | 1.000 |
| MentalRoBERTa | 0.90 | 53,629 | 87.2 | 89.35 ± 0.08 | 89.66 ± 0.08 | -0.31 [-0.64, -0.00] | 0.816 | -0.05 [-0.37, 0.29] | 1.000 |
| MentalRoBERTa | 0.95 | 49,140 | 79.9 | 89.29 ± 0.32 | 89.31 ± 0.28 | -0.02 [-0.36, 0.31] | 1.000 | -0.11 [-0.45, 0.21] | 1.000 |
| RoBERTa | 0.80 | 61,481 | 100.0 | 89.17 ± 0.35 |  |  |  |  |  |
| RoBERTa | 0.85 | 57,141 | 92.9 | 89.34 ± 0.29 | 89.50 ± 0.31 | -0.17 [-0.48, 0.15] | 1.000 | 0.17 [-0.20, 0.51] | 1.000 |
| RoBERTa | 0.90 | 53,629 | 87.2 | 89.45 ± 0.17 | 88.98 ± 0.12 | 0.48 [0.14, 0.80] | 0.162 | 0.29 [-0.03, 0.62] | 1.000 |
| RoBERTa | 0.95 | 49,140 | 79.9 | 89.10 ± 0.11 | 89.25 ± 0.33 | -0.14 [-0.48, 0.20] | 1.000 | -0.06 [-0.41, 0.26] | 1.000 |
| TF-IDF + LR | 0.80 | 61,481 | 100.0 | 86.10 |  |  |  |  |  |
| TF-IDF + LR | 0.85 | 57,141 | 92.9 | 85.98 | 85.86 ± 0.09 | 0.12 [-0.18, 0.44] | 1.000 | -0.12 [-0.44, 0.22] | 1.000 |
| TF-IDF + LR | 0.90 | 53,629 | 87.2 | 85.80 | 85.84 ± 0.23 | -0.04 [-0.40, 0.34] | 1.000 | -0.30 [-0.71, 0.12] | 1.000 |
| TF-IDF + LR | 0.95 | 49,140 | 79.9 | 85.62 | 85.85 ± 0.07 | -0.22 [-0.60, 0.17] | 1.000 | -0.47 [-0.94, -0.01] | 0.784 |

## Effect of masking condition names, medications and subreddit mentions

| Model | Unmasked F1 | Masked F1 | Δ | 95% CI | p (Holm) |
|---|---|---|---|---|---|
| BERT | 88.81 | 81.93 | 6.88 | [6.21, 7.55] | 0.004 |
| MentalRoBERTa | 89.40 | 83.04 | 6.36 | [5.71, 6.97] | 0.004 |
| RoBERTa | 89.17 | 82.76 | 6.41 | [5.74, 7.04] | 0.004 |
| TF-IDF + LR | 86.10 | 77.62 | 8.48 | [7.67, 9.28] | 0.004 |

## Normal class: in-distribution F1, recall on the OTHER control type, and control-vs-MH AUC (length-only baseline exposes length shortcuts)

| Trained with | Model | Normal F1 | Avg F1, 5 MH classes | Macro-F1 (6) | Normal recall, other control type | Macro-F1, other control type | Control-vs-MH AUC | Control-vs-MH AUC, other type |
|---|---|---|---|---|---|---|---|---|
| mh6-real | ALBERT | 96.76 | 87.72 | 89.23 | 16.70 | 70.58 |  |  |
| mh6-real | BERT | 96.81 | 88.37 | 89.77 | 18.08 | 70.87 |  |  |
| mh6-real | DistilBERT | 96.49 | 87.81 | 89.26 | 14.92 | 69.95 |  |  |
| mh6-real | BioBERT | 96.30 | 87.39 | 88.88 | 26.97 | 73.25 |  |  |
| mh6-real | Bio_ClinicalBERT | 96.09 | 87.11 | 88.61 | 11.30 | 68.16 |  |  |
| mh6-real | Length-only LR | 3.42 | 21.96 | 18.87 | 0.15 | 18.92 | 0.505 | 0.151 |
| mh6-real | ClinicalBERT (medicalai) | 95.67 | 86.74 | 88.23 | 19.58 | 70.79 |  |  |
| mh6-real | MentalBERT | 97.45 | 88.65 | 90.11 | 19.37 | 72.06 |  |  |
| mh6-real | MentalRoBERTa | 99.07 | 89.06 | 90.73 | 94.38 | 89.89 |  |  |
| mh6-real | PubMedBERT | 96.38 | 87.59 | 89.06 | 16.47 | 70.06 |  |  |
| mh6-real | DeBERTa-v3 | 97.46 | 89.44 | 90.78 | 36.85 | 77.46 |  |  |
| mh6-real | PsychBERT | 97.01 | 87.92 | 89.43 | 13.63 | 69.48 |  |  |
| mh6-real | RoBERTa | 99.11 | 89.28 | 90.92 | 97.27 | 90.62 |  |  |
| mh6-real | TF-IDF + LR | 95.00 | 85.39 | 86.99 | 53.70 | 78.46 | 0.996 | 0.966 |
| mh6-synthetic | DistilBERT | 98.22 | 87.94 | 89.65 | 16.50 | 70.55 |  |  |
| mh6-synthetic | Length-only LR | 88.19 | 23.39 | 34.19 | 3.80 | 18.37 | 0.974 | 0.492 |
| mh6-synthetic | MentalRoBERTa | 99.97 | 89.36 | 91.13 | 6.62 | 68.04 |  |  |
| mh6-synthetic | RoBERTa | 99.97 | 89.10 | 90.91 | 8.08 | 68.33 |  |  |
| mh6-synthetic | TF-IDF + LR | 96.99 | 85.41 | 87.34 | 21.95 | 70.57 | 0.998 | 0.948 |

## Efficiency (mh5): parameters (M), training time (min), epochs, inference throughput (posts/s), batch-1 latency (ms), peak training memory (GB)

| Model | params_m | params_nonemb_m | train_time_min | epochs_run | best_epoch | posts_per_s | latency_ms | peak_train_mem_gb | macro_f1 |
|---|---|---|---|---|---|---|---|---|---|
| DeBERTa-v3 | 184.4 | 86.0 | 62.3 | 4.7 | 3.7 | 445.1 | 24.0 | 24.3 | 89.58 |
| MentalRoBERTa | 124.6 | 86.0 | 22.6 | 5.0 | 3.3 | 1294.2 | 11.2 | 8.6 | 89.40 |
| RoBERTa | 124.6 | 86.0 | 20.9 | 5.0 | 3.7 | 1384.4 | 10.3 | 8.6 | 89.17 |
| BERT | 109.5 | 86.0 | 21.0 | 4.7 | 2.7 | 905.3 | 12.5 | 8.4 | 88.81 |
| MentalBERT | 109.5 | 86.0 | 20.2 | 4.7 | 3.0 | 935.9 | 10.9 | 8.4 | 88.81 |
| ALBERT | 11.7 | 7.8 | 23.9 | 5.0 | 3.3 | 966.4 | 11.2 | 14.2 | 88.36 |
| PsychBERT | 108.3 | 86.0 | 36.7 | 5.0 | 4.0 | 587.4 | 17.3 | 8.4 | 88.36 |
| DistilBERT | 67.0 | 43.5 | 9.7 | 5.0 | 3.0 | 1750.7 | 8.7 | 4.4 | 88.30 |
| BioBERT | 108.3 | 86.0 | 19.5 | 5.0 | 3.3 | 1204.4 | 12.0 | 8.4 | 88.14 |
| PubMedBERT | 109.5 | 86.0 | 16.5 | 4.7 | 3.0 | 994.6 | 11.6 | 8.4 | 87.78 |
| Bio_ClinicalBERT | 108.3 | 86.0 | 17.9 | 5.0 | 3.3 | 1017.0 | 11.8 | 8.4 | 87.60 |
| ClinicalBERT (medicalai) | 135.3 | 43.5 | 12.9 | 5.0 | 3.3 | 3280.5 | 7.0 | 5.2 | 87.11 |

## External validation: macro-F1 on an independent dataset vs. in-domain test

| condition | Model | external_f1 | sd | n | in_domain_f1 |
|---|---|---|---|---|---|
| mh5 | ALBERT | 76.05 | 0.79 | 168910.0 | 88.36 |
| mh5 | BERT | 77.67 | 1.59 | 168910.0 | 88.81 |
| mh5 | DistilBERT | 74.37 | 1.85 | 168910.0 | 88.30 |
| mh5 | BioBERT | 74.95 | 1.57 | 168910.0 | 88.14 |
| mh5 | Bio_ClinicalBERT | 74.34 | 2.82 | 168910.0 | 87.60 |
| mh5 | ClinicalBERT (medicalai) | 74.32 | 2.84 | 168910.0 | 87.11 |
| mh5 | MentalBERT | 78.58 | 0.94 | 168910.0 | 88.81 |
| mh5 | MentalRoBERTa | 78.70 | 0.53 | 168910.0 | 89.40 |
| mh5 | PubMedBERT | 75.42 | 1.19 | 168910.0 | 87.78 |
| mh5 | DeBERTa-v3 | 76.56 | 0.71 | 168910.0 | 89.58 |
| mh5 | PsychBERT | 75.58 | 0.89 | 168910.0 | 88.36 |
| mh5 | RoBERTa | 78.22 | 2.17 | 168910.0 | 89.17 |
| mh6-real | ALBERT | 75.19 | 2.15 | 168910.0 | 89.23 |
| mh6-real | BERT | 76.28 | 1.07 | 168910.0 | 89.77 |
| mh6-real | DistilBERT | 75.55 | 2.86 | 168910.0 | 89.26 |
| mh6-real | BioBERT | 75.57 | 2.49 | 168910.0 | 88.88 |
| mh6-real | Bio_ClinicalBERT | 75.03 | 1.01 | 168910.0 | 88.61 |
| mh6-real | ClinicalBERT (medicalai) | 74.73 | 3.17 | 168910.0 | 88.23 |
| mh6-real | MentalBERT | 77.20 | 0.82 | 168910.0 | 90.11 |
| mh6-real | MentalRoBERTa | 68.92 | 3.60 | 168910.0 | 90.73 |
| mh6-real | PubMedBERT | 75.51 | 2.81 | 168910.0 | 89.06 |
| mh6-real | DeBERTa-v3 | 75.00 | 0.50 | 168910.0 | 90.78 |
| mh6-real | PsychBERT | 76.31 | 0.73 | 168910.0 | 89.43 |
| mh6-real | RoBERTa | 67.63 | 4.14 | 168910.0 | 90.92 |
