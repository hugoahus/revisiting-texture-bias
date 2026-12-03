#!/usr/bin/env bash
# Experiment II, step 1: fine-tune the ImageNet ResNet-50 on the four CV datasets.
# Hyperparameters from the paper's supplement, Table 12, "Computer Vision (Pretrained)":
#   100 epochs, batch 64, AdamW, LR 1e-5, weight decay 0.001, CosineAnnealingWarmRestarts
#   (T0 = 10, Tmult = 1 for fine-tuning, eta_min = 1e-6; Sec. K.2), RandomResizedCrop(0.3, 1) + flip.
# (The README's example, 300 epochs / LR 1e-3 / StepLR, matches Table 12's from-scratch rows instead.)
# Note: base.py steps the scheduler after every batch, so T0 = 10 means 10 batches, not 10 epochs.
#
# Usage (from the repo root, environment activated, DATA_ROOT set):
#   bash exp2/run_finetune.sh                       # all four datasets
#   DATASETS="flowers102" EPOCHS=2 bash exp2/run_finetune.sh    # quick test
#   BATCH=32 bash exp2/run_finetune.sh                           # if batch 64 does not fit in GPU memory
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT first}"

DATASETS="${DATASETS:-caltech101 flowers102 oxfordiiitpet stl10}"
EPOCHS="${EPOCHS:-100}"          # Table 12
TRAIN_EPOCHS="${TRAIN_EPOCHS:-}" # optional: stop after this many epochs
LR="${LR:-0.00001}"              # Table 12: 1e-5
WD="${WD:-0.001}"                # Table 12
WORKERS="${WORKERS:-8}"
BATCH="${BATCH:-64}"             # Table 12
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
    optimizer.weight_decay="$WD" \
    optimizer.scheduler_name=cos_anneal_warm_restart \
    optimizer.t_0=10 \
    optimizer.t_mult=1 \
    optimizer.eta_min=0.000001 \
    dataaug.train_augmentations=randomresizedcrop_horizontalflip \
    dataaug.test_augmentations=resizecrop \
    logging.save_checkpoint=true
done
echo "Done. Checkpoints: $LOG_DIR/<dataset>/resnet50/pretrained/version_0/checkpoints/best_model.ckpt"
