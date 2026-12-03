#!/usr/bin/env bash
# Experiment II, step 2: run the authors' suppression protocol on the fine-tuned models (+ ImageNet).
# Only the setups needed for Fig. 4 (shape = Patch Shuffle, texture = bilateral, color = grayscale);
# the authors' script runs 12 setups (69 test runs per dataset).
#
# Usage (from the repo root, environment activated, DATA_ROOT set):
#   bash exp2/run_protocol.sh
#   DATASETS="flowers102" bash exp2/run_protocol.sh
#   SETUPS="no_suppression patch_shuffle patch_rotation bilateral gaussianblur2 grayscale channel_shuffle" bash exp2/run_protocol.sh
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT first}"

DATASETS="${DATASETS:-imagenet caltech101 flowers102 oxfordiiitpet stl10}"
SETUPS="${SETUPS:-no_suppression patch_shuffle bilateral grayscale}"
WORKERS="${WORKERS:-8}"
BATCH="${BATCH:-64}"
LOG_DIR="${LOG_DIR:-$DATA_ROOT/logs/exp2}"

cd "$(dirname "$0")/../feature-reliance"
python reliance_protocol.py \
  -d $DATASETS \
  -m resnet50 \
  --pretrained \
  -l "$LOG_DIR" \
  --setups $SETUPS \
  --extra params.num_workers="$WORKERS" params.batch_size="$BATCH"
echo "Done. Collect the results with: python exp2/collect_results.py"
