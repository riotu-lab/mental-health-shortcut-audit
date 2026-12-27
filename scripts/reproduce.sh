#!/usr/bin/env bash
# End-to-end reproduction of the paper's experiments. Run from the repository root.
# Each step is resumable: rerunning skips finished runs. Adjust GPUS to your machine.
set -euo pipefail
GPUS=${GPUS:-0,1,2,3}
JOBS_PER_GPU=${JOBS_PER_GPU:-2}
EXT=(--external_csv "data/raw/external/*.csv" --external_text_col post --external_label_col subreddit)

# 1. Control and external posts (Low et al., 2020)
bash scripts/download_low2020.sh

# 2. Dataset: cleaning, deduplication, author-disjoint splits, length-matched controls.
#    Synthetic controls are optional; set SYNTHETIC=/path/to/file.csv to include them.
SYN=()
if [[ -n "${SYNTHETIC:-}" ]]; then SYN=(--control_synthetic "$SYNTHETIC" ${SYNTHETIC_FILTER:+--synthetic_filter "$SYNTHETIC_FILTER"}); fi
python src/prepare_data.py --raw solomonk/reddit_mental_health_posts \
  --control_real "data/raw/controls/*.csv" "${SYN[@]}" --out_dir data/processed

# 3. PsychBERT has Flax weights only: convert once (needs flax and jax for this step)
[[ -d models_local/mnaylor_psychbert-cased ]] || python scripts/convert_psychbert.py

# 4. Main grid: five-class, six-class, upvote filtering, masking (171 runs; 180 with synthetic controls)
RUN_GROUPS=main,control,upvote,mask
[[ -n "${SYNTHETIC:-}" ]] && RUN_GROUPS=$RUN_GROUPS,control_synthetic
python src/run_grid.py --gpus "$GPUS" --jobs_per_gpu "$JOBS_PER_GPU" --groups "$RUN_GROUPS" \
  --results_dir runs/main "${EXT[@]}"

# 5. Extra grid: format-neutral view, era masking, cue dropout
RUN_GROUPS=control_flat,era,robust
[[ -n "${SYNTHETIC:-}" ]] && RUN_GROUPS=$RUN_GROUPS,control_synthetic_flat
python src/run_grid.py --gpus "$GPUS" --jobs_per_gpu "$JOBS_PER_GPU" --groups "$RUN_GROUPS" \
  --results_dir runs/extra "${EXT[@]}"

# 6. Debiasing methods compared with cue dropout: product of experts, group DRO, word dropout (18 runs)
python src/run_grid.py --gpus "$GPUS" --jobs_per_gpu "$JOBS_PER_GPU" --groups debias \
  --results_dir runs/debias "${EXT[@]}"

# 7. TF-IDF and length-only baselines (CPU)
python src/baselines.py --data_dir data/processed --out_dir runs/main --conditions all
python src/baselines.py --data_dir data/processed --out_dir runs/extra --conditions control

# 8. Tables, figures and the tests of the framework
python src/analyze.py --results_dir runs/main --data_dir data/processed --out_dir analysis/main
python src/analyze.py --results_dir runs/extra --data_dir data/processed --out_dir analysis/extra
python src/audit_analysis.py --results_dir runs/main --robust_dir runs/extra --data_dir data/processed \
  --out_dir analysis/audit
python src/transfer_analysis.py --results results --results_dir runs/main --out_csv analysis/audit/prevalence_gap.csv
python src/debias_analysis.py --robust_dir runs/extra --debias_dir runs/debias --data_dir data/processed \
  --out_dir analysis/debias
python scripts/check_tokenizers.py
echo "done: see analysis/main/summary.md, analysis/extra/summary.md, analysis/audit/audit_summary.md and analysis/debias/debias_summary.md"
