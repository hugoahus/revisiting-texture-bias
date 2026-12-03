#!/usr/bin/env bash
# Experiment II, step 1: fine-tune the ImageNet ResNet-50 on the four CV datasets.
# Hyperparameters follow the training example in the authors' README (the paper's supplement, which
# has the exact values, is not in our copy of the paper; check and adjust EPOCHS/LR if you find it).
#
# Usage (from the repo root, environment activated, DATA_ROOT set):
#   bash exp2/run_finetune.sh                       # all four datasets
#   DATASETS="flowers102" EPOCHS=10 bash exp2/run_finetune.sh   # quick test
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT first}"

DATASETS="${DATASETS:-caltech101 flowers102 oxfordiiitpet stl10}"
EPOCHS="${EPOCHS:-300}"          # params.max_epochs, as in the authors' README (also sets the LR schedule)
TRAIN_EPOCHS="${TRAIN_EPOCHS:-}" # optional: stop after this many epochs, LR schedule unchanged (see RUN.md)
LR="${LR:-0.001}"
WORKERS="${WORKERS:-8}"
BATCH="${BATCH:-32}"
LOG_DIR="${LOG_DIR:-$DATA_ROOT/logs/exp2}"
CKPT="$DATA_ROOT/checkpoints/tv_resnet50_imagenet1k_v1.ckpt"
[ -f "$CKPT" ] || { echo "Missing $CKPT. Run: python exp2/make_imagenet_ckpt.py"; exit 1; }

cd "$(dirname "$0")/../feature-reliance"   # the authors' scripts read conf/ relative to this folder
for ds in $DATASETS; do
  if [ -d "$LOG_DIR/$ds/resnet50/pretrained/version_0" ]; then
    echo "== $ds: already trained ($LOG_DIR/$ds/resnet50/pretrained/version_0), skipping"
    continue
  fi
  echo "== Fine-tuning ResNet-50 on $ds (max_epochs=$EPOCHS${TRAIN_EPOCHS:+, stopping after $TRAIN_EPOCHS})"
  python training.py \
    logging.exp_dir="$LOG_DIR" \
    params.dataset="$ds" \
    params.max_epochs="$EPOCHS" \
    ${TRAIN_EPOCHS:+params.trainer_epochs=$TRAIN_EPOCHS} \
    params.batch_size="$BATCH" \
    params.num_workers="$WORKERS" \
    model.name=resnet50 \
    model.pretrained=true \
    model.pretrained_ckpt="$CKPT" \
    optimizer.optimizer_name=adam_w \
    optimizer.lr="$LR" \
    optimizer.weight_decay=0.01 \
    optimizer.scheduler_name=step_lr \
    dataaug.train_augmentations=randomresizedcrop_horizontalflip \
    dataaug.test_augmentations=resizecrop \
    logging.save_checkpoint=true
done
echo "Done. Checkpoints: $LOG_DIR/<dataset>/resnet50/pretrained/version_0/checkpoints/best_model.ckpt"
