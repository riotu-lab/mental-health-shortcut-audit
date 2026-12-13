# Shortcut and reliability audit

All scores are percentages unless stated.

## 1. Accuracy by explicit condition mention (5-class test set)

Posts are grouped by whether their text names their own condition (name, jargon or medication), only another condition, or none. A large gap between the first and last column means the classifier leans on self-labelling rather than on how the experience is described.

| Model | All test posts | names own condition (n=4,651, 61%) | names only another condition (n=198, 3%) | names no condition (n=2,836, 37%) |
|---|---|---|---|---|
| DeBERTa-v3 | 90.70 | 98.14 | 57.58 | 80.82 |
| MentalRoBERTa | 90.51 | 98.13 | 55.89 | 80.43 |
| RoBERTa | 90.31 | 98.15 | 57.07 | 79.76 |
| BERT | 89.96 | 98.12 | 56.06 | 78.96 |
| MentalBERT | 89.93 | 98.09 | 55.72 | 78.94 |
| ALBERT | 89.58 | 97.91 | 53.20 | 78.46 |
| PsychBERT | 89.58 | 97.91 | 57.07 | 78.19 |
| DistilBERT | 89.55 | 98.13 | 55.72 | 77.83 |
| BioBERT | 89.33 | 98.26 | 57.58 | 76.92 |
| PubMedBERT | 89.02 | 98.06 | 55.39 | 76.53 |
| Bio_ClinicalBERT | 88.87 | 98.10 | 53.37 | 76.20 |
| ClinicalBERT (medicalai) | 88.41 | 97.81 | 52.86 | 75.48 |
| TF-IDF + LR | 87.40 | 96.65 | 51.01 | 74.79 |
| Length-only LR | 28.48 | 27.59 | 22.22 | 30.39 |
| MentalRoBERTa (trained and tested masked) | 84.30 | 87.06 | 64.14 | 81.17 |
| RoBERTa (trained and tested masked) | 84.04 | 86.79 | 61.11 | 81.12 |
| BERT (trained and tested masked) | 83.26 | 85.90 | 64.98 | 80.22 |
| TF-IDF + LR (trained and tested masked) | 79.09 | 81.57 | 67.68 | 75.81 |

## 2. Calibration and selective prediction, mh5

ECE = expected calibration error (15 bins). 'Acc @80% cov.' = accuracy when the model answers only its 80% most confident posts. External = independent Reddit collection (no OCD class).

| Model | Data | Accuracy | Mean confidence | ECE | Brier | NLL | Acc @90% cov. | Acc @80% cov. | Acc @50% cov. | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| DeBERTa-v3 | in-domain | 90.70 | 95.83 | 5.16 | 0.150 | 0.356 | 95.05 | 97.59 | 99.69 | 0.0146 |
| MentalRoBERTa | in-domain | 90.51 | 96.50 | 6.03 | 0.155 | 0.367 | 94.96 | 97.41 | 99.77 | 0.0145 |
| RoBERTa | in-domain | 90.31 | 96.55 | 6.27 | 0.160 | 0.387 | 94.65 | 97.15 | 99.67 | 0.0158 |
| BERT | in-domain | 89.96 | 94.72 | 4.77 | 0.156 | 0.336 | 94.41 | 97.21 | 99.76 | 0.0154 |
| MentalBERT | in-domain | 89.93 | 95.76 | 5.90 | 0.162 | 0.386 | 94.42 | 97.20 | 99.73 | 0.0157 |
| ALBERT | in-domain | 89.58 | 94.03 | 4.56 | 0.160 | 0.345 | 94.22 | 97.02 | 99.69 | 0.0168 |
| PsychBERT | in-domain | 89.58 | 97.13 | 7.57 | 0.178 | 0.485 | 94.07 | 96.89 | 99.53 | 0.0183 |
| DistilBERT | in-domain | 89.55 | 94.69 | 5.14 | 0.162 | 0.349 | 94.06 | 96.94 | 99.75 | 0.0166 |
| BioBERT | in-domain | 89.33 | 95.22 | 5.90 | 0.170 | 0.384 | 93.81 | 96.87 | 99.65 | 0.0175 |
| PubMedBERT | in-domain | 89.02 | 94.13 | 5.14 | 0.168 | 0.359 | 93.74 | 97.01 | 99.80 | 0.0168 |
| Bio_ClinicalBERT | in-domain | 88.87 | 95.10 | 6.27 | 0.176 | 0.394 | 93.49 | 96.70 | 99.67 | 0.0185 |
| ClinicalBERT (medicalai) | in-domain | 88.41 | 93.81 | 5.40 | 0.176 | 0.375 | 93.18 | 96.54 | 99.59 | 0.0191 |
| TF-IDF + LR | in-domain | 87.40 | 88.87 | 1.74 | 0.181 | 0.364 | 92.09 | 95.32 | 99.35 | 0.0234 |
| Length-only LR | in-domain | 28.48 | 29.28 | 1.66 | 0.779 | 1.547 | 29.15 | 29.81 | 30.97 | 0.6937 |
| MentalRoBERTa | external | 87.86 | 95.10 | 7.24 | 0.198 | 0.508 | 92.47 | 95.31 | 97.25 | 0.0351 |
| MentalBERT | external | 87.55 | 93.95 | 6.40 | 0.202 | 0.515 | 92.07 | 94.88 | 97.11 | 0.0367 |
| BERT | external | 87.21 | 92.63 | 5.42 | 0.200 | 0.463 | 91.70 | 94.74 | 97.84 | 0.0341 |
| RoBERTa | external | 86.85 | 94.94 | 8.10 | 0.217 | 0.565 | 91.43 | 94.45 | 96.41 | 0.0428 |
| DeBERTa-v3 | external | 86.58 | 93.71 | 7.13 | 0.215 | 0.550 | 91.45 | 94.74 | 96.95 | 0.0406 |
| ALBERT | external | 85.57 | 91.13 | 5.56 | 0.221 | 0.513 | 90.32 | 93.88 | 98.17 | 0.0356 |
| PubMedBERT | external | 85.36 | 91.13 | 5.76 | 0.226 | 0.527 | 90.07 | 93.51 | 97.13 | 0.0428 |
| BioBERT | external | 84.87 | 93.04 | 8.17 | 0.242 | 0.599 | 89.54 | 92.96 | 96.17 | 0.0487 |
| PsychBERT | external | 84.71 | 95.64 | 10.93 | 0.261 | 0.760 | 89.31 | 92.72 | 95.75 | 0.0544 |
| DistilBERT | external | 84.38 | 91.71 | 7.33 | 0.244 | 0.566 | 88.96 | 92.48 | 96.73 | 0.0476 |
| Bio_ClinicalBERT | external | 84.15 | 92.60 | 8.45 | 0.253 | 0.623 | 88.71 | 92.25 | 96.62 | 0.0498 |
| ClinicalBERT (medicalai) | external | 83.82 | 90.54 | 6.72 | 0.250 | 0.581 | 88.40 | 91.97 | 96.58 | 0.0507 |

## 2. Calibration and selective prediction, mh6-real

ECE = expected calibration error (15 bins). 'Acc @80% cov.' = accuracy when the model answers only its 80% most confident posts. External = independent Reddit collection (no OCD class).

| Model | Data | Accuracy | Mean confidence | ECE | Brier | NLL | Acc @90% cov. | Acc @80% cov. | Acc @50% cov. | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | in-domain | 92.19 | 97.81 | 5.64 | 0.132 | 0.346 | 96.47 | 98.27 | 99.81 | 0.0103 |
| MentalRoBERTa | in-domain | 92.09 | 98.35 | 6.28 | 0.138 | 0.394 | 96.44 | 98.18 | 99.86 | 0.0105 |
| DeBERTa-v3 | in-domain | 92.03 | 97.22 | 5.21 | 0.133 | 0.337 | 96.23 | 98.27 | 99.76 | 0.0113 |
| MentalBERT | in-domain | 91.42 | 95.99 | 4.67 | 0.139 | 0.336 | 95.66 | 98.01 | 99.90 | 0.0114 |
| BERT | in-domain | 91.09 | 96.70 | 5.63 | 0.146 | 0.371 | 95.52 | 97.87 | 99.77 | 0.0127 |
| PsychBERT | in-domain | 90.76 | 95.98 | 5.24 | 0.150 | 0.381 | 95.15 | 97.82 | 99.75 | 0.0136 |
| DistilBERT | in-domain | 90.62 | 95.45 | 4.86 | 0.147 | 0.327 | 95.16 | 97.81 | 99.75 | 0.0135 |
| ALBERT | in-domain | 90.61 | 96.22 | 5.62 | 0.152 | 0.372 | 95.12 | 97.74 | 99.81 | 0.0134 |
| PubMedBERT | in-domain | 90.43 | 95.94 | 5.52 | 0.152 | 0.363 | 95.12 | 97.78 | 99.79 | 0.0136 |
| BioBERT | in-domain | 90.27 | 95.36 | 5.09 | 0.150 | 0.335 | 94.95 | 97.85 | 99.72 | 0.0138 |
| Bio_ClinicalBERT | in-domain | 90.03 | 93.94 | 3.95 | 0.151 | 0.324 | 94.75 | 97.68 | 99.80 | 0.0141 |
| ClinicalBERT (medicalai) | in-domain | 89.70 | 96.01 | 6.32 | 0.168 | 0.410 | 94.37 | 97.38 | 99.71 | 0.0159 |
| TF-IDF + LR | in-domain | 88.53 | 84.99 | 3.54 | 0.172 | 0.357 | 93.09 | 96.14 | 99.42 | 0.0207 |
| Length-only LR | in-domain | 22.59 | 24.30 | 1.71 | 0.820 | 1.743 | 23.19 | 23.63 | 24.66 | 0.7543 |
| MentalBERT | external | 85.50 | 93.01 | 7.51 | 0.237 | 0.629 | 89.85 | 92.66 | 94.32 | 0.0820 |
| PsychBERT | external | 84.75 | 93.50 | 8.75 | 0.252 | 0.716 | 89.28 | 92.54 | 95.03 | 0.0795 |
| BERT | external | 84.18 | 94.01 | 9.83 | 0.264 | 0.725 | 88.57 | 91.68 | 94.12 | 0.0778 |
| DistilBERT | external | 83.82 | 92.13 | 8.31 | 0.260 | 0.643 | 88.09 | 91.09 | 93.86 | 0.1010 |
| Bio_ClinicalBERT | external | 83.74 | 89.97 | 6.23 | 0.253 | 0.609 | 88.27 | 91.54 | 95.30 | 0.0812 |
| DeBERTa-v3 | external | 83.49 | 94.22 | 10.73 | 0.278 | 0.842 | 88.19 | 91.12 | 92.02 | 0.1262 |
| BioBERT | external | 83.33 | 91.90 | 8.58 | 0.268 | 0.689 | 87.79 | 90.95 | 94.01 | 0.0946 |
| PubMedBERT | external | 83.14 | 93.00 | 9.86 | 0.277 | 0.756 | 87.59 | 90.76 | 93.29 | 0.1048 |
| ALBERT | external | 82.81 | 93.19 | 10.38 | 0.283 | 0.769 | 87.29 | 90.79 | 94.64 | 0.0770 |
| ClinicalBERT (medicalai) | external | 81.84 | 93.30 | 11.46 | 0.303 | 0.862 | 86.22 | 89.48 | 92.44 | 0.1184 |
| MentalRoBERTa | external | 52.92 | 96.04 | 43.12 | 0.890 | 3.737 | 53.95 | 54.61 | 45.56 | 0.6367 |
| RoBERTa | external | 50.90 | 95.70 | 44.80 | 0.926 | 3.715 | 51.75 | 52.13 | 41.88 | 0.6560 |

## 2. Calibration and selective prediction, mh6-real-flat

ECE = expected calibration error (15 bins). 'Acc @80% cov.' = accuracy when the model answers only its 80% most confident posts. External = independent Reddit collection (no OCD class).

| Model | Data | Accuracy | Mean confidence | ECE | Brier | NLL | Acc @90% cov. | Acc @80% cov. | Acc @50% cov. | AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| DeBERTa-v3 | in-domain | 90.02 | 96.39 | 6.37 | 0.162 | 0.392 | 94.85 | 97.71 | 99.77 | 0.0144 |
| RoBERTa | in-domain | 89.96 | 96.48 | 6.55 | 0.166 | 0.422 | 94.52 | 97.33 | 99.70 | 0.0154 |
| MentalRoBERTa | in-domain | 89.90 | 95.61 | 5.72 | 0.160 | 0.370 | 94.58 | 97.58 | 99.79 | 0.0145 |
| MentalBERT | in-domain | 89.12 | 95.13 | 6.01 | 0.172 | 0.421 | 93.98 | 97.23 | 99.79 | 0.0160 |
| BERT | in-domain | 89.00 | 97.12 | 8.14 | 0.188 | 0.509 | 93.67 | 96.90 | 99.67 | 0.0176 |
| PsychBERT | in-domain | 88.69 | 96.49 | 7.83 | 0.189 | 0.496 | 93.43 | 96.78 | 99.72 | 0.0180 |
| ALBERT | in-domain | 88.59 | 93.85 | 5.27 | 0.175 | 0.402 | 93.41 | 96.83 | 99.78 | 0.0175 |
| PubMedBERT | in-domain | 88.35 | 94.31 | 6.01 | 0.182 | 0.416 | 93.16 | 96.64 | 99.72 | 0.0184 |
| DistilBERT | in-domain | 88.13 | 92.74 | 4.66 | 0.177 | 0.383 | 93.15 | 96.72 | 99.77 | 0.0181 |
| BioBERT | in-domain | 87.97 | 94.86 | 6.93 | 0.193 | 0.485 | 92.85 | 96.56 | 99.61 | 0.0197 |
| Bio_ClinicalBERT | in-domain | 87.77 | 94.42 | 6.68 | 0.191 | 0.442 | 92.77 | 96.57 | 99.69 | 0.0193 |
| ClinicalBERT (medicalai) | in-domain | 87.42 | 94.97 | 7.57 | 0.200 | 0.472 | 92.31 | 96.12 | 99.74 | 0.0208 |
| TF-IDF + LR | in-domain | 85.62 | 87.55 | 2.10 | 0.203 | 0.424 | 90.63 | 94.64 | 99.11 | 0.0278 |
| Length-only LR | in-domain | 30.37 | 27.57 | 2.84 | 0.788 | 1.665 | 31.51 | 32.52 | 37.09 | 0.5976 |
| DistilBERT | external | 81.90 | 90.35 | 8.45 | 0.294 | 0.759 | 86.05 | 89.01 | 91.25 | 0.1427 |
| MentalBERT | external | 79.67 | 93.40 | 13.73 | 0.348 | 1.041 | 83.65 | 86.52 | 88.14 | 0.1922 |
| Bio_ClinicalBERT | external | 79.57 | 92.26 | 12.69 | 0.341 | 0.962 | 83.68 | 86.90 | 89.81 | 0.1714 |
| PubMedBERT | external | 78.90 | 92.00 | 13.10 | 0.352 | 0.986 | 82.84 | 85.80 | 88.51 | 0.1905 |
| MentalRoBERTa | external | 78.03 | 93.81 | 15.79 | 0.381 | 1.145 | 81.61 | 84.13 | 83.89 | 0.2435 |
| BERT | external | 77.98 | 95.37 | 17.39 | 0.389 | 1.255 | 81.90 | 84.93 | 86.18 | 0.2157 |
| PsychBERT | external | 77.33 | 95.01 | 17.67 | 0.400 | 1.327 | 81.18 | 84.06 | 85.24 | 0.2396 |
| ALBERT | external | 77.26 | 90.67 | 13.40 | 0.374 | 1.001 | 81.24 | 84.42 | 88.92 | 0.1659 |
| ClinicalBERT (medicalai) | external | 77.20 | 92.80 | 15.60 | 0.385 | 1.130 | 81.28 | 84.63 | 87.75 | 0.1982 |
| RoBERTa | external | 75.75 | 94.75 | 19.01 | 0.431 | 1.455 | 79.31 | 81.90 | 81.20 | 0.2887 |
| BioBERT | external | 75.33 | 93.05 | 17.73 | 0.429 | 1.372 | 79.10 | 81.99 | 83.31 | 0.2595 |
| DeBERTa-v3 | external | 73.75 | 94.51 | 20.76 | 0.467 | 1.611 | 77.34 | 79.87 | 77.61 | 0.3185 |

## 3. Ensembles and complementarity (5-class test set)

n = 7,685 test posts. Best single system accuracy 91.54; oracle (at least one transformer correct) 96.46; every transformer wrong on 3.54 of posts; mean pairwise Jaccard overlap of error sets 0.55. The best domain model corrects 24.31 of the best general model's errors; the reverse figure is 26.35.

| System | Macro-F1 | Δ vs reference [95% CI] | p |
|---|---|---|---|
| DeBERTa-v3: single model (mean of seeds) | 89.58 |  |  |
| DeBERTa-v3: seed ensemble [reference] | 90.49 |  |  |
| General models (5) | 90.59 | 0.09 [-0.36, 0.53] | 0.683 |
| Domain models (7) | 90.14 | -0.35 [-0.90, 0.15] | 0.174 |
| DeBERTa-v3 + MentalRoBERTa (best general + best domain) | 91.05 | 0.55 [0.18, 0.93] | 0.003 |
| All transformers (12) | 90.46 | -0.03 [-0.52, 0.44] | 0.900 |
| DeBERTa-v3 + TF-IDF | 90.40 | -0.09 [-0.52, 0.34] | 0.667 |
| All transformers + TF-IDF (13) | 90.44 | -0.05 [-0.56, 0.43] | 0.811 |

## 3b. Jaccard overlap of error sets between systems



|  | TF-IDF + LR | ALBERT | BERT | DistilBERT | BioBERT | Bio_ClinicalBERT | ClinicalBERT (medicalai) | MentalBERT | MentalRoBERTa | PubMedBERT | DeBERTa-v3 | PsychBERT | RoBERTa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 1.0 | 0.455 | 0.421 | 0.44 | 0.432 | 0.443 | 0.455 | 0.426 | 0.379 | 0.456 | 0.397 | 0.424 | 0.398 |
| ALBERT | 0.455 | 1.0 | 0.617 | 0.609 | 0.576 | 0.579 | 0.57 | 0.62 | 0.563 | 0.61 | 0.567 | 0.597 | 0.571 |
| BERT | 0.421 | 0.617 | 1.0 | 0.653 | 0.571 | 0.573 | 0.545 | 0.678 | 0.591 | 0.581 | 0.574 | 0.629 | 0.585 |
| DistilBERT | 0.44 | 0.609 | 0.653 | 1.0 | 0.581 | 0.594 | 0.58 | 0.621 | 0.539 | 0.593 | 0.52 | 0.607 | 0.547 |
| BioBERT | 0.432 | 0.576 | 0.571 | 0.581 | 1.0 | 0.604 | 0.561 | 0.56 | 0.541 | 0.63 | 0.522 | 0.562 | 0.548 |
| Bio_ClinicalBERT | 0.443 | 0.579 | 0.573 | 0.594 | 0.604 | 1.0 | 0.611 | 0.556 | 0.514 | 0.607 | 0.511 | 0.582 | 0.546 |
| ClinicalBERT (medicalai) | 0.455 | 0.57 | 0.545 | 0.58 | 0.561 | 0.611 | 1.0 | 0.538 | 0.479 | 0.595 | 0.5 | 0.532 | 0.512 |
| MentalBERT | 0.426 | 0.62 | 0.678 | 0.621 | 0.56 | 0.556 | 0.538 | 1.0 | 0.604 | 0.559 | 0.562 | 0.604 | 0.58 |
| MentalRoBERTa | 0.379 | 0.563 | 0.591 | 0.539 | 0.541 | 0.514 | 0.479 | 0.604 | 1.0 | 0.526 | 0.596 | 0.546 | 0.683 |
| PubMedBERT | 0.456 | 0.61 | 0.581 | 0.593 | 0.63 | 0.607 | 0.595 | 0.559 | 0.526 | 1.0 | 0.535 | 0.553 | 0.551 |
| DeBERTa-v3 | 0.397 | 0.567 | 0.574 | 0.52 | 0.522 | 0.511 | 0.5 | 0.562 | 0.596 | 0.535 | 1.0 | 0.528 | 0.61 |
| PsychBERT | 0.424 | 0.597 | 0.629 | 0.607 | 0.562 | 0.582 | 0.532 | 0.604 | 0.546 | 0.553 | 0.528 | 1.0 | 0.573 |
| RoBERTa | 0.398 | 0.571 | 0.585 | 0.547 | 0.548 | 0.546 | 0.512 | 0.58 | 0.683 | 0.551 | 0.61 | 0.573 | 1.0 |

## 4. Per-class F1: in-domain vs external data (5-class models)

External 'Asperger's' posts come from r/autism, a different community from the training subreddit.

| Model | ADHD: in-domain | ADHD: external (n=41,354) | Asperger's: in-domain | Asperger's: external (n=7,746) | Depression: in-domain | Depression: external (n=113,539) | PTSD: in-domain | PTSD: external (n=6,271) |
|---|---|---|---|---|---|---|---|---|
| MentalRoBERTa | 93.06 | 90.22 | 85.35 | 66.35 | 85.10 | 92.77 | 88.74 | 65.44 |
| MentalBERT | 92.55 | 89.36 | 83.97 | 64.91 | 84.58 | 92.57 | 88.81 | 67.49 |
| RoBERTa | 92.91 | 89.99 | 84.42 | 67.48 | 85.30 | 92.01 | 88.86 | 63.42 |
| BERT | 92.31 | 89.17 | 84.43 | 62.83 | 83.94 | 92.23 | 88.78 | 66.45 |
| DeBERTa-v3 | 93.12 | 88.59 | 85.01 | 62.77 | 85.58 | 92.09 | 89.25 | 62.80 |
| ALBERT | 92.33 | 88.20 | 83.65 | 58.74 | 83.91 | 91.27 | 87.67 | 66.01 |
| PsychBERT | 92.31 | 87.92 | 83.34 | 59.32 | 83.64 | 90.56 | 88.54 | 64.52 |
| PubMedBERT | 92.29 | 88.64 | 82.70 | 57.30 | 83.09 | 90.99 | 87.21 | 64.74 |
| BioBERT | 92.30 | 88.04 | 82.75 | 56.68 | 83.74 | 90.55 | 88.09 | 64.51 |
| DistilBERT | 92.48 | 88.69 | 82.86 | 56.38 | 84.17 | 90.20 | 87.90 | 62.23 |
| Bio_ClinicalBERT | 92.43 | 87.74 | 81.88 | 56.17 | 83.07 | 90.14 | 87.35 | 63.29 |
| ClinicalBERT (medicalai) | 91.95 | 87.21 | 82.00 | 58.61 | 82.31 | 89.71 | 86.42 | 61.74 |

## 4b. Where external posts are sent (MentalRoBERTa; rows = true class, % of row)



|  | ADHD | Asperger's | Depression | OCD | PTSD |
|---|---|---|---|---|---|
| ADHD | 86.7 | 5.2 | 3.5 | 3.1 | 1.5 |
| Asperger's | 3.3 | 89.7 | 2.3 | 2.4 | 2.3 |
| Depression | 1.7 | 3.5 | 88.0 | 2.6 | 4.1 |
| PTSD | 0.6 | 1.6 | 4.5 | 2.1 | 91.2 |

## 4c. Six-class models on external mental-health posts, mh6-real

A model trained with a Normal class can send unfamiliar mental-health posts to Normal. '-flat' = titles dropped and whitespace flattened in every source.

| Model | External MH posts labelled Normal (%) | External macro-F1 |
|---|---|---|
| ALBERT | 3.32 ± 0.04 | 75.19 ± 2.15 |
| BERT | 3.00 ± 0.78 | 76.28 ± 1.07 |
| DistilBERT | 3.32 ± 0.70 | 75.55 ± 2.86 |
| BioBERT | 3.49 ± 0.61 | 75.57 ± 2.49 |
| Bio_ClinicalBERT | 2.85 ± 0.51 | 75.03 ± 1.01 |
| ClinicalBERT (medicalai) | 4.06 ± 0.41 | 74.73 ± 3.17 |
| MentalBERT | 2.57 ± 0.70 | 77.20 ± 0.82 |
| MentalRoBERTa | 42.42 ± 2.45 | 68.92 ± 3.60 |
| PubMedBERT | 3.72 ± 0.92 | 75.51 ± 2.81 |
| DeBERTa-v3 | 3.45 ± 0.39 | 75.00 ± 0.50 |
| PsychBERT | 2.76 ± 0.67 | 76.31 ± 0.73 |
| RoBERTa | 44.36 ± 8.17 | 67.63 ± 4.14 |

## 4c. Six-class models on external mental-health posts, mh6-real-flat

A model trained with a Normal class can send unfamiliar mental-health posts to Normal. '-flat' = titles dropped and whitespace flattened in every source.

| Model | External MH posts labelled Normal (%) | External macro-F1 |
|---|---|---|
| ALBERT | 11.81 ± 1.49 | 74.44 ± 1.03 |
| BERT | 11.31 ± 1.42 | 75.25 ± 2.22 |
| DistilBERT | 7.37 ± 1.73 | 75.87 ± 1.68 |
| BioBERT | 14.37 ± 1.83 | 72.83 ± 0.96 |
| Bio_ClinicalBERT | 8.29 ± 0.76 | 74.13 ± 2.02 |
| ClinicalBERT (medicalai) | 9.04 ± 0.38 | 72.22 ± 0.31 |
| MentalBERT | 10.53 ± 1.50 | 75.44 ± 1.03 |
| MentalRoBERTa | 12.89 ± 1.97 | 76.38 ± 1.93 |
| PubMedBERT | 10.52 ± 1.25 | 75.09 ± 1.97 |
| DeBERTa-v3 | 17.51 ± 0.55 | 75.72 ± 1.84 |
| PsychBERT | 13.15 ± 1.96 | 75.65 ± 2.24 |
| RoBERTa | 14.59 ± 0.67 | 75.22 ± 1.72 |

## 5. Accuracy by upvote ratio of the test post (all transformers, 5-class)

If upvote ratio measured label quality, accuracy should rise with it.

| upvote bin | n | accuracy | median_words |
|---|---|---|---|
| 0.80-0.85 | 599 | 88.03 | 135.0 |
| 0.85-0.90 | 537 | 89.18 | 127.0 |
| 0.90-0.95 | 613 | 88.06 | 125.0 |
| 0.95-1.00 | 5936 | 90.02 | 131.0 |

## 5b. Accuracy by post length



| length quartile | n | accuracy | median_words |
|---|---|---|---|
| Q1 (shortest) | 1968 | 86.15 | 49.0 |
| Q2 | 1875 | 89.30 | 102.0 |
| Q3 | 1925 | 90.82 | 169.0 |
| Q4 (longest) | 1917 | 92.40 | 331.0 |

## 6. Pandemic / year vocabulary in the test posts

Controls end in April 2020; mental-health posts run to the end of 2021.

| Source | Posts with an era term (%) | Test posts |
|---|---|---|
| control_real | 8.8 | 2000 |
| control_synthetic | 0.1 | 2000 |
| mh | 5.6 | 7685 |

## 6b. Normal-class errors by presence of an era term (mh6-real-flat)



| Model | MH → Normal, post has era term | MH → Normal, no era term | Normal → MH, post has era term | Normal → MH, no era term |
|---|---|---|---|---|
| ALBERT | 0.70 | 0.51 | 1.33 | 2.32 |
| BERT | 0.93 | 0.50 | 0.76 | 1.97 |
| DistilBERT | 0.47 | 0.59 | 1.33 | 2.89 |
| BioBERT | 0.62 | 0.63 | 1.52 | 2.52 |
| Bio_ClinicalBERT | 1.09 | 0.59 | 1.33 | 3.11 |
| ClinicalBERT (medicalai) | 0.93 | 0.87 | 1.70 | 2.89 |
| MentalBERT | 0.70 | 0.35 | 1.33 | 1.88 |
| MentalRoBERTa | 0.39 | 0.28 | 0.57 | 1.66 |
| PubMedBERT | 1.01 | 0.55 | 0.95 | 2.43 |
| DeBERTa-v3 | 0.62 | 0.39 | 0.95 | 1.21 |
| PsychBERT | 0.85 | 0.59 | 1.14 | 2.07 |
| RoBERTa | 0.39 | 0.32 | 0.76 | 1.64 |

## 9. Formatting differences between sources (test posts)

Mental-health posts are stored as title + blank line + body; controls and external posts have no title.

| Source | Posts with a line break (%) | Posts with a blank line (%) | Line breaks per post (mean) | Test posts |
|---|---|---|---|---|
| control_real | 68.8 | 65.3 | 5.81 | 2000 |
| control_synthetic | 0.0 | 0.0 | 0.00 | 2000 |
| mh | 99.8 | 99.8 | 6.26 | 7685 |

## 7. Cue dropout: training with condition terms masked in a fraction of posts

Macro-F1, mean ± SD over seeds. Plain test = unmodified posts; Masked test = condition terms removed at test time; External = independent collection. Δ is relative to plain training (paired bootstrap).

| Model | Training | Seeds | Plain test | Masked test | External | Δ plain [CI], p | Δ masked [CI], p | Δ external |
|---|---|---|---|---|---|---|---|---|
| BERT | Plain | 3 | 88.56 ± 0.06 | 76.98 ± 0.26 | 77.81 ± 1.03 |  |  |  |
| BERT | Cue dropout p=0.50 | 3 | 88.82 ± 0.18 | 80.66 ± 0.56 | 75.88 ± 1.99 | 0.26 [-0.09, 0.60], 0.133 | 3.68 [3.11, 4.22], <0.001 | -1.93 |
| BERT | Fully masked | 3 | 87.45 ± 0.66 | 81.80 ± 0.44 | 70.60 ± 2.55 | -1.11 [-1.58, -0.65], <0.001 | 4.83 [4.21, 5.41], <0.001 | -7.21 |
| RoBERTa | Plain | 3 | 89.33 ± 0.24 | 77.03 ± 0.58 | 77.07 ± 1.11 |  |  |  |
| RoBERTa | Cue dropout p=0.50 | 3 | 89.79 ± 0.20 | 82.41 ± 0.13 | 76.59 ± 0.62 | 0.46 [0.13, 0.79], 0.005 | 5.38 [4.75, 5.98], <0.001 | -0.48 |
| RoBERTa | Fully masked | 3 | 87.65 ± 0.29 | 82.74 ± 0.16 | 72.78 ± 0.77 | -1.68 [-2.13, -1.22], <0.001 | 5.71 [5.06, 6.37], <0.001 | -4.29 |

## 8. Era masking (6-class, real controls)

If Normal-class scores survive masking pandemic vocabulary and years, the date gap is not what separates controls from mental-health posts.

| Model | Training | Test | Seeds | Macro-F1 (6) | Normal F1 | Normal precision | Normal recall |
|---|---|---|---|---|---|---|---|
| DistilBERT | Era terms masked | as trained | 3 | 86.72 ± 0.10 | 97.61 ± 0.05 | 97.78 ± 0.39 | 97.45 ± 0.28 |
| DistilBERT | Plain | as trained | 3 | 86.72 ± 0.22 | 97.41 ± 0.18 | 96.95 ± 0.84 | 97.88 ± 0.51 |
| DistilBERT | Plain | era terms masked | 3 | 86.65 ± 0.13 | 97.25 ± 0.23 | 96.64 ± 0.94 | 97.88 ± 0.51 |
| RoBERTa | Era terms masked | as trained | 3 | 87.97 ± 0.45 | 98.56 ± 0.19 | 98.84 ± 0.10 | 98.28 ± 0.34 |
| RoBERTa | Plain | as trained | 3 | 88.41 ± 0.28 | 98.46 ± 0.19 | 98.63 ± 0.33 | 98.30 ± 0.28 |
| RoBERTa | Plain | era terms masked | 3 | 88.38 ± 0.26 | 98.46 ± 0.19 | 98.61 ± 0.31 | 98.30 ± 0.31 |
