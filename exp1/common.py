"""Shared definitions for Experiment I (humans vs. models on ImageNet16).

The authors' repository does not contain the Experiment I pipeline (image list, category mapping,
decision rule), so it is implemented here. Everything that does exist in their code is reused:
the suppression transforms (feature-reliance/transform.py) and the model list (feature-reliance/network.py).
"""
import os
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'feature-reliance'))

from config import DataAugmentationParameter  # noqa: E402  (authors' code)
from transform import get_transform  # noqa: E402  (authors' code)


def data_root() -> Path:
    root = os.environ.get('DATA_ROOT')
    if not root:
        sys.exit('Set DATA_ROOT first, e.g.  export DATA_ROOT=~/data/texture')
    return Path(root).expanduser()


def set_dir(set_name: str) -> Path:
    """Folder with one sub-folder per condition: $DATA_ROOT/imagenet16/<set>/<condition>/."""
    return data_root() / 'imagenet16' / set_name


def results_dir(set_name: str) -> Path:
    d = REPO / 'results' / 'exp1' / set_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def seed_everything(seed: int = 1):
    random.seed(seed)       # albumentations (RandomGridShuffle) uses Python's random module
    np.random.seed(seed)    # the authors' own transforms use NumPy


# --- The 16 entry-level categories --------------------------------------------------------------
# ImageNet class indices per category, from Geirhos et al. ("16-class-ImageNet"), as listed in
# bethgelab/model-vs-human, modelvshuman/helper/human_categories.py (MIT License, Robert Geirhos).
# The paper refers to the same categories ([34] Geirhos et al.).
CATEGORY_INDICES = {
    'airplane': [404],
    'bear': [294, 295, 296, 297],
    'bicycle': [444, 671],
    'bird': [8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92, 93,
             94, 95, 96, 98, 99, 100, 127, 128, 129, 130, 131, 132, 133, 135, 136, 137, 138, 139, 140, 141, 142,
             143, 144, 145],
    'boat': [472, 554, 625, 814, 914],
    'bottle': [440, 720, 737, 898, 899, 901, 907],
    'car': [436, 511, 817],
    'cat': [281, 282, 283, 284, 285, 286],
    'chair': [423, 559, 765, 857],
    'clock': [409, 530, 892],
    'dog': [152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
            172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
            193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 205, 206, 207, 208, 209, 210, 211, 212, 213,
            214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 228, 229, 230, 231, 232, 233, 234,
            235, 236, 237, 238, 239, 240, 241, 243, 244, 245, 246, 247, 248, 249, 250, 252, 253, 254, 255, 256,
            257, 259, 261, 262, 263, 265, 266, 267, 268],
    'elephant': [385, 386],
    'keyboard': [508, 878],
    'knife': [499],
    'oven': [766],
    'truck': [555, 569, 656, 675, 717, 734, 864, 867],
}
CATEGORIES = sorted(CATEGORY_INDICES)                      # alphabetical, as in the human interface
INDEX_TO_CATEGORY = {i: c for c, idx in CATEGORY_INDICES.items() for i in idx}


def category_probs(probs_1000: np.ndarray) -> np.ndarray:
    """Sum the softmax over all ImageNet subclasses of each category -> (N, 16), columns in CATEGORIES order."""
    return np.stack([probs_1000[:, CATEGORY_INDICES[c]].sum(axis=1) for c in CATEGORIES], axis=1)


# --- Suppression conditions of Experiment I (paper Sec. 5.1) ------------------------------------
# Same names/parameters as the authors' get_transform(); 'resize' first, as in their protocol.
CONDITIONS = {
    'original':     dict(test_augmentations='resize'),
    'global_shape': dict(test_augmentations='resize_patchshuffle', grid_size=3),
    'local_shape':  dict(test_augmentations='resize_patchshuffle', grid_size=6),
    'texture':      dict(test_augmentations='resize_bilateral', bilateral_d=12, sigma_color=170, sigma_space=75),
    'color':        dict(test_augmentations='resize_grayscale', gray_alpha=1.0),
}


def suppression_transform(condition: str, **overrides):
    """The authors' transform pipeline for one condition, WITHOUT ToTensor/Normalize.

    Returns a callable: uint8 HxWx3 numpy image -> uint8 224x224x3 numpy image.
    `overrides` lets the best-practice analyses change e.g. grid_size or bilateral_d.
    """
    params = dict(vars(DataAugmentationParameter()))
    params.update(CONDITIONS[condition])
    params.update(overrides)
    compose = get_transform(**params, split='test', dataset='imagenet16')
    steps = compose.transforms[:-2]   # drop ToTensor() and Normalize(); we normalise per model later

    def apply(img):
        for t in steps:
            img = t(img)
        return img
    return apply


# --- Models of Table 3 ---------------------------------------------------------------------------
# (paper name, timm name; 'tv_resnet50' = our stand-in for ResNet50-standard)
# The paper does not name the exact variants. They are chosen so that the parameter counts match the
# #Params column of Table 3 (checked with timm 1.0.9), e.g. Swin 87.8M = swin_base, not swin_tiny (28.3M).
# Exception: EfficientNetV2 has 24.0M in Table 3, which is efficientnetv2_rw_s (23.9M), but the authors'
# network.py only lists efficientnetv2_rw_t (13.6M). We follow the code by default; run the paper's
# variant as well with  --models efficientnetv2_rw_s  (discussion point: paper vs. code).
MODELS = [
    ('ResNet50-standard', 'tv_resnet50'),
    ('ResNet50-sota', 'resnet50_sota'),
    ('ConvNeXt', 'convnext_tiny'),
    ('ConvNeXtV2', 'convnextv2_tiny'),
    ('EfficientNet', 'efficientnet_b5'),
    ('EfficientNetV2', 'efficientnetv2_rw_t'),
    ('MobileNetV3', 'mobilenetv3_large_100'),
    ('ConvMixer', 'convmixer_768_32'),
    ('ViT', 'vit_base_patch16_224'),
    ('DeiT', 'deit_base_patch16_224'),
    ('Swin', 'swin_base_patch4_window7_224'),
    ('CLIP ViT', 'vit_base_patch16_clip_224'),
]

# Weights matching the paper's description (supplement, Tables 9-10) where timm 1.0.9's default weights
# for the code's model names differ. Run with:  python exp1/evaluate.py --paper-weights
# Rows are named '<paper name> [<weights>]' and compared with the same row of the paper's Table 3.
#   ConvNeXt:      paper = ImageNet-1k only, 82.1%       default = convnext_tiny.in12k_ft_in1k
#   EfficientNet:  paper = Noisy Student (JFT-300M)     default = efficientnet_b5.sw_in12k_ft_in1k
#   EfficientNetV2: Table 3 = 24.0M params (rw_s)       code = efficientnetv2_rw_t (13.6M)
#   Swin:          paper = no extra pretraining          default = swin_base...ms_in22k_ft_in1k
#   CLIP ViT:      paper = OpenAI CLIP (400M pairs)      default = ...clip_224.laion2b_ft_in12k_in1k
#                  (a 1000-class head needs ImageNet fine-tuning, so 'openai_ft_in1k' is the closest match;
#                   the paper's "0-shot" CLIP cannot be what the code evaluates)
PAPER_WEIGHTS = [
    ('ConvNeXt [fb_in1k]', 'convnext_tiny.fb_in1k'),
    ('EfficientNet [ns_jft_in1k]', 'tf_efficientnet_b5.ns_jft_in1k'),
    ('EfficientNetV2 [rw_s]', 'efficientnetv2_rw_s.ra2_in1k'),
    ('Swin [ms_in1k]', 'swin_base_patch4_window7_224.ms_in1k'),
    ('CLIP ViT [openai_ft_in1k]', 'vit_base_patch16_clip_224.openai_ft_in1k'),
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_model(arch: str, pretrained: bool = True):
    """Returns (model, (mean, std)). The authors normalise every model with ImageNet statistics;
    the second value is the model's own normalisation, used only with --norm native."""
    import torch  # noqa: F401
    if arch == 'tv_resnet50':
        import torchvision
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        return torchvision.models.resnet50(weights=weights), (IMAGENET_MEAN, IMAGENET_STD)
    from network import get_network, valid_model_names  # authors' code
    import timm
    if arch in valid_model_names:
        model = get_network(arch, num_channels=3, num_classes=1000, timm_pretrained=pretrained)
    else:  # a model the authors' list does not contain (e.g. efficientnetv2_rw_s)
        model = timm.create_model(arch, num_classes=1000, pretrained=pretrained)
    cfg = timm.data.resolve_data_config({}, model=model)
    return model, (tuple(cfg['mean']), tuple(cfg['std']))
