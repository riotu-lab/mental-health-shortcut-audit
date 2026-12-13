#!/usr/bin/env bash
# Download the control and external posts from the Reddit Mental Health Dataset
# (Low et al., 2020; Zenodo record 3941387; Public Domain Dedication and License).
#
#   data/raw/controls/   10 non-mental-health subreddits  -> real "Normal" class
#   data/raw/external/   r/adhd, r/autism, r/depression, r/ptsd -> external test collection
#
# Each subreddit has four files (2018, 2019, pre, post). Downloads resume if interrupted.
# Usage:  bash scripts/download_low2020.sh            # download
#         bash scripts/download_low2020.sh --check    # only report which files are complete
set -euo pipefail

BASE="https://zenodo.org/records/3941387/files"
CONTROLS="conspiracy divorce fitness guns legaladvice meditation parenting personalfinance relationships teaching"
EXTERNAL="adhd autism depression ptsd"
PERIODS="2018 2019 pre post"
CHECK=0; [[ "${1:-}" == "--check" ]] && CHECK=1

fetch() {  # $1 = subreddit, $2 = output directory
  local sub=$1 dir=$2
  mkdir -p "$dir"
  for p in $PERIODS; do
    local remote="${sub}_${p}_features_tfidf_256.csv" local_file="$dir/${sub}_${p}.csv"
    local size_remote
    size_remote=$(curl -sIL "$BASE/$remote?download=1" | awk 'tolower($1)=="content-length:" {v=$2} END {gsub("\r","",v); print v+0}')
    local size_local=0; [[ -f "$local_file" ]] && size_local=$(stat -c %s "$local_file")
    if [[ "$size_remote" -gt 0 && "$size_local" -eq "$size_remote" ]]; then
      printf '%-45s OK      %6d MB\n' "$local_file" $((size_local / 1048576)); continue
    fi
    if [[ $CHECK -eq 1 ]]; then
      printf '%-45s MISSING %6d / %d MB\n' "$local_file" $((size_local / 1048576)) $((size_remote / 1048576)); continue
    fi
    printf '%-45s downloading\n' "$local_file"
    curl -L --fail --retry 5 --retry-delay 5 -C - -o "$local_file" "$BASE/$remote?download=1"
  done
}

for s in $CONTROLS; do fetch "$s" data/raw/controls; done
for s in $EXTERNAL; do fetch "$s" data/raw/external; done
echo "done"
