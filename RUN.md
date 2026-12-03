# How to run everything

All commands are run from the repo root. Times are rough estimates for one consumer NVIDIA GPU (8+ GB).
Linux or WSL2 is assumed (the authors' code uses Lightning/Hydra and bash scripts).

## 0. Once: environment and data

```bash
bash setup.sh                              # venv in ~/venvs/texture, torch 2.4 + authors' requirements (~10 min)
source ~/venvs/texture/bin/activate        # every new terminal
export DATA_ROOT=~/data/texture            # every new terminal; all data, logs and checkpoints go here
```

ImageNet validation set: download `ILSVRC2012_img_val.tar` (6.4 GB) and `ILSVRC2012_devkit_t12.tar.gz`
from image-net.org and put both in `$DATA_ROOT/imagenet/`. Then:

```bash
python scripts/prepare_data.py             # unpacks ImageNet val, downloads Caltech101, Flowers102, OxfordPet, STL10 (~30 min)
```

If image-net.org does not work, take ImageNet val from Hugging Face instead (accept the terms on
huggingface.co/datasets/ILSVRC/imagenet-1k first, then `hf auth login` with a read token):

```bash
hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation-*" --local-dir $DATA_ROOT/imagenet/hf
pip install "pyarrow==17.0.0"              # newer pyarrow needs NumPy 2; the project pins 1.26.4
python scripts/prepare_imagenet_hf.py      # -> same layout as the official tar + devkit
python scripts/prepare_data.py --only imagenet
```

Caltech101: torchvision's download link returns 404. Get the same zip from Hugging Face:

```bash
hf download HuggingFaceM4/Caltech-101 caltech-101.zip --repo-type dataset --local-dir /tmp/caltech
mkdir -p $DATA_ROOT/datasets/caltech101 && cd $DATA_ROOT/datasets/caltech101
python -m zipfile -e /tmp/caltech/caltech-101.zip . && tar xzf caltech-101/101_ObjectCategories.tar.gz
```

## 1. Experiment I: humans vs. models (Table 3, Fig. 3), ~30 min

```bash
python exp1/select_imagenet16.py           # build the 800-image ImageNet16 set 'confident' (~5 min)
python exp1/evaluate.py                    # 12 models x 5 conditions, saves per-image predictions (~20 min)
python exp1/table2_metrics.py              # Table 2 on the same 800 images (~10 min, CPU)
python analysis/table3.py                  # Table 3 with 95% bootstrap CIs, compared with the paper
```

Results: `results/exp1/confident/table3_threshold_authors.md`, `results/table2/table2_confident.md`.
The suppressed images are in `$DATA_ROOT/imagenet16/confident/<condition>/` (useful for slides).

## 2. Experiment II: domain reliance, CV only (Fig. 4a-c)

```bash
python exp2/make_imagenet_ckpt.py          # torchvision ResNet-50 -> checkpoint for the authors' code (1 min)
bash exp2/run_finetune.sh                  # fine-tune on 4 datasets, settings of supplement Table 12 (several hours, run overnight)
bash exp2/run_protocol.sh                  # suppression protocol on ImageNet + 4 datasets, 20 test runs each (~2-3 h)
python exp2/collect_results.py             # -> results/exp2/fig4_cv_test_accmic.png and curves_test_accmic.csv
```

Fine-tuning settings are those of the supplement, Table 12 (pretrained CV): 100 epochs, batch 64, AdamW,
LR 1e-5, weight decay 0.001, CosineAnnealingWarmRestarts (T0=10, Tmult=1). If batch 64 does not fit in
8 GB, use `BATCH=32 bash exp2/run_finetune.sh` and say so. (Earlier versions of this script used the authors'
README example, 300 epochs / LR 1e-3 / StepLR, which are Table 12's from-scratch settings.)

Quick test that everything runs: `DATASETS=flowers102 EPOCHS=2 TRAIN_EPOCHS=1 bash exp2/run_finetune.sh`
(delete `$DATA_ROOT/logs/exp2/flowers102` afterwards, otherwise the real run skips it).

## 3. Best-practice analyses (all reuse the code above)

```bash
# Selection bias: random images instead of the most confident ones (5 seeds)
for s in 0 1 2 3 4; do python exp1/select_imagenet16.py --mode random --seed $s && python exp1/evaluate.py --set random_s$s; done
# Suppression strength: extra grid sizes and bilateral settings (sweep, same 800 images)
python exp1/evaluate.py --variants local_shape:grid_size=4 local_shape:grid_size=8 local_shape:grid_size=12 \
                                   texture:bilateral_d=6,sigma_color=80 texture:bilateral_d=14,sigma_color=200
# Normalisation: each model's own mean/std instead of ImageNet statistics for all models
python exp1/evaluate.py --norm native
# Model weights: the weights the paper's supplement describes, where timm's defaults differ (see exp1/common.py)
python exp1/evaluate.py --paper-weights
for s in 0 1 2 3 4; do python analysis/table3.py --set random_s$s; done
python analysis/table3.py --rule argmax     # decision rule: argmax instead of summed softmax > 0.5
python analysis/table3.py --norm native
```

Every run is resumable: models/conditions that are already in the predictions file are skipped.

## What we changed in the authors' code (`feature-reliance/`, all marked `[repro]`)

| File | Change | Why |
|---|---|---|
| `conf/datasets.yaml`, `conf/config.yaml`, `imagenet16.py` | paths from `$DATA_ROOT` | hard-coded `/data/tomburgert/...` |
| `conf/config.yaml`, `reliance_protocol.py` | GPU 0 instead of 5, 8 data workers instead of 1 | single-GPU machine; speed |
| `reliance_protocol.py` | `--setups` and `--extra` options, stop on error | run only the 4 setups needed for Fig. 4 (20 instead of 69 runs per dataset) |
| `test.py` | build only the test split | otherwise it also loads the ImageNet train set (not needed, 140 GB) |
| `base.py` | deterministic mode off while computing metrics | torchmetrics otherwise allocates an 8 GB tensor for 1000 classes (out of memory) |
| `training.py`, `config.py` | `model.pretrained_ckpt` and `params.trainer_epochs` | start from our ImageNet checkpoint; optional early stop |
| `imagenet16.py` | sorted file list | deterministic order |

## Notes for the presentation (found while preparing the code)

- **LR schedule is stepped per batch, not per epoch.** `base.py` calls `lr_scheduler.step()` in `optimizer_step`,
  so `StepLR(step_size=max_epochs/4)` divides the LR by 10 every 75 *batches* (for 300 epochs; affects the
  from-scratch settings). With the fine-tuning settings, the cosine schedule restarts every 10 batches
  instead of every 10 epochs. Verified in a test run.
- **Texture/Shape in Table 2:** the main text says harmonic mean, the supplement (Eqs. 9-10) says arithmetic
  mean; the published numbers are the arithmetic mean, which `table2_metrics.py` now uses.
- **Edge-SSIM:** the supplement says Sobel with kernel size 11 (OpenCV supports at most 7); we use a 3x3
  Sobel. Our ESSIM is clearly lower than the paper's. **Local Variance:** the supplement says non-overlapping
  windows; the authors' code uses overlapping ones (our LV matches the paper, so the code was used).
- **Model weights differ from the supplement** for ConvNeXt, EfficientNet, Swin and CLIP ViT (timm 1.0.9
  defaults load ImageNet-12k/22k or LAION weights). See `PAPER_WEIGHTS` in `exp1/common.py`.
- **Metric step needs ~8 GB per 1000 images on ImageNet** (deterministic torchmetrics); see table above.
- **Table 2 uses bilateral d=11, Experiment I uses d=12** (both stated in the paper; we report both rows).
- **EfficientNetV2:** Table 3 lists 24.0M parameters (efficientnetv2_rw_s), the code's model list only has
  efficientnetv2_rw_t (13.6M). We run the code's model; add `--models efficientnetv2_rw_s` to compare.
- **ImageNet16 images are not published.** We rebuild the set from the description; airplane, knife and oven
  are filled with less confident ImageNet images instead of the authors' manually added non-ImageNet images.
- **Evaluation squashes images to 224x224** (no center crop), while fine-tuning validates with resize + crop.
- **All models are normalised with ImageNet mean/std**, also those trained with other statistics (CLIP, ViT).
- **Patch Shuffle on 224 px** only swaps equal-sized tiles (224 is not divisible by 3 or 6), so fewer pixels move
  than the grid size suggests. **Patch Rotation** resizes 224 -> 228 -> 224, which slightly blurs the image.
- **ImageNet val is both validation and test set** in the authors' ImageNet loader.
