# Revisiting Texture Bias

Reproducibility study of Burgert et al., "ImageNet-trained CNNs are not biased towards texture: Revisiting
feature reliance through controlled suppression" (NeurIPS 2025). Course project, DD2610 Deep Learning,
Advanced Course, KTH. Hugo Larsson Wilhelmsson and Erik Smit.

**How to run everything: see [RUN.md](RUN.md).**

## Layout

- `feature-reliance/` the authors' code from github.com/tomburgert/feature-reliance at commit `bdb101b`,
  added unmodified in its own commit; our changes are marked `[repro]` and listed in RUN.md
- `exp1/` Experiment I (humans vs. models, Table 3) and Table 2; not included in the authors' code
- `exp2/` Experiment II (domain reliance, CV datasets, Fig. 4a-c) using the authors' training and protocol
- `analysis/` tables with bootstrap confidence intervals
- `scripts/` data preparation
- `results/` small result files (predictions, tables, figures); data and checkpoints live in `$DATA_ROOT`

The 16-category mapping in `exp1/common.py` is taken from bethgelab/model-vs-human (MIT License).
