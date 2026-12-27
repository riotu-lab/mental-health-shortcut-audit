# Results used in the paper

These are the outputs of `src/analyze.py`, `src/audit_analysis.py` and `src/debias_analysis.py` for the runs reported in the paper. They contain metrics only, no post text. The trained models and per-post predictions are not included.

| Folder | Produced by | Runs it summarises |
|---|---|---|
| `main/` | `analyze.py --results_dir runs/main` | Five-class, six-class (real and synthetic controls), masking and upvote experiments, with TF-IDF and length-only baselines (199 runs) |
| `extra/` | `analyze.py --results_dir runs/extra` | Format-neutral six-class runs, era masking and cue dropout (77 runs) |
| `audit/` | `audit_analysis.py --results_dir runs/main --robust_dir runs/extra` | Condition-mention strata, calibration and selective prediction, ensembles, external breakdown, external Normal rate, era vocabulary, formatting statistics |
| `debias/` | `debias_analysis.py --robust_dir runs/extra --debias_dir runs/debias` | Cue dropout against plain training, full masking, product of experts, group DRO and word dropout (18 debiasing runs and the 18 cue-dropout runs of `extra/`) |

When these files were produced, `runs/main`, `runs/extra` and `runs/debias` were called `results_v2`, `results_robust` and `results_debias`; the `dir` column of `all_runs.csv` still shows the old names.

## Where each result of the paper comes from

| Result in the paper | File |
|---|---|
| Data-flow and split tables | `main/tables/data_flow.csv`, `main/tables/split_summary.csv` |
| Five-class results (in-domain and external macro-F1) | `main/tables/results_mh5.csv`, `main/tables/external.csv` |
| General-purpose vs domain-adapted encoders | `main/tables/model_comparisons.csv` (five-class, six-class), `extra/tables/model_comparisons.csv` (format-neutral) |
| Per-class F1 | `main/tables/perclass_mh5.csv`, `main/tables/perclass_mh6-real.csv` |
| Model size and cost | `main/tables/efficiency.csv` |
| Masking | `main/tables/masking.csv`, `main/tables/results_mh5-masked.csv` |
| Cue dropout and the other training methods | `debias/debias_table.csv` (scores), `debias/debias_comparisons.csv` (paired tests, Holm-corrected), `debias/debias_runs.csv` (one row per run); `audit/cue_dropout.csv` holds the same cue-dropout scores with uncorrected p-values |
| Accuracy by condition mention | `audit/cue_strata.csv` |
| Normal class under real and synthetic controls | `main/tables/control_shortcut.csv` |
| Title-format shortcut (original vs format-neutral) | `main/tables/results_mh6-real.csv`, `extra/tables/results_mh6-real-flat.csv`, `main/tables/control_shortcut.csv`, `extra/tables/control_shortcut.csv`, `audit/external_normal_rate_mh6-real.csv`, `audit/external_normal_rate_mh6-real-flat.csv`, `audit/calibration_mh6-real.csv`, `audit/calibration_mh6-real-flat.csv`, `audit/format_by_source.csv` |
| Era vocabulary and era masking | `audit/era_term_share.csv`, `audit/era_errors.csv`, `audit/era_masking.csv` |
| External validity by class | `audit/external_per_class.csv`, `audit/external_destination.csv` |
| Transfer gap at equal class proportions | `audit/external_destination.csv`, `audit/external_per_class.csv`, through `src/transfer_analysis.py` |
| Agreement of in-domain and external rankings | `main/tables/external.csv`, `extra/tables/control_shortcut.csv`, `audit/external_normal_rate_mh6-real-flat.csv`, through `src/transfer_analysis.py` |
| Calibration and selective prediction | `audit/calibration_mh5.csv` |
| Ensembles and error overlap | `audit/ensembles.csv`, `audit/error_jaccard.csv`, `audit/complementarity.json` |
| Upvote filtering | `main/tables/upvote.csv`, `main/figures/upvote_curve.pdf`, `audit/accuracy_by_upvote.csv` |
| Accuracy by post length | `audit/accuracy_by_length.csv` |
| Statistical methods paragraph | `main/stats_methods.txt` |

Each `summary.md` collects all tables of its folder in one Markdown file. The LaTeX versions of the tables are in `tables/*.tex`.

## Software versions

The main grid, the PsychBERT runs and the format-neutral grid ran with Python 3.11, PyTorch 2.15 (CUDA 13.2) and Transformers 4.57.6. The era-masking, cue-dropout and debiasing runs ran with PyTorch 2.11 (CUDA 13.0) and Transformers 4.51.3; they are compared only with models trained in that same environment.
