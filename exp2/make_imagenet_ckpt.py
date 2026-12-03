"""Turn torchvision's ImageNet ResNet-50 (IMAGENET1K_V1) into a checkpoint the authors' code can load.

The paper's Experiment II starts fine-tuning from the authors' own ResNet50-standard, which is not
published. torchvision's IMAGENET1K_V1 weights are also trained with a basic recipe, so we use them
instead (deviation, see README). timm's resnet50 and torchvision's resnet50 use the same parameter
names, so the weights only need the "model." prefix of the authors' LightningModule.

Writes:
  $DATA_ROOT/checkpoints/tv_resnet50_imagenet1k_v1.ckpt                -> model.pretrained_ckpt for fine-tuning
  <log dir>/imagenet/resnet50/pretrained/version_0/checkpoints/best_model.ckpt
                                                                         -> where reliance_protocol.py looks for
                                                                            the ImageNet model (--pretrained)
Usage:
    python exp2/make_imagenet_ckpt.py
"""
import argparse
import os
import shutil
from pathlib import Path

import timm
import torch
import torchvision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log-dir', default=None, help='default: $DATA_ROOT/logs/exp2')
    ap.add_argument('--no-pretrained', action='store_true', help='random weights; only for testing the code')
    args = ap.parse_args()

    root = Path(os.environ['DATA_ROOT']).expanduser()
    log_dir = Path(args.log_dir) if args.log_dir else root / 'logs' / 'exp2'

    weights = None if args.no_pretrained else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    tv = torchvision.models.resnet50(weights=weights)
    sd = tv.state_dict()

    # Check that the names and shapes match the timm model used by the authors' code.
    timm_model = timm.create_model('resnet50', num_classes=1000, pretrained=False)
    timm_model.load_state_dict(sd, strict=True)
    with torch.no_grad():
        x = torch.randn(2, 3, 224, 224)
        assert torch.allclose(tv.eval()(x), timm_model.eval()(x), atol=1e-4), 'torchvision and timm outputs differ'

    ckpt = {'state_dict': {f'model.{k}': v for k, v in sd.items()}}
    out = root / 'checkpoints' / 'tv_resnet50_imagenet1k_v1.ckpt'
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    print(f'Wrote {out}')

    proto = log_dir / 'imagenet' / 'resnet50' / 'pretrained' / 'version_0' / 'checkpoints' / 'best_model.ckpt'
    proto.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, proto)
    print(f'Copied to {proto} (ImageNet model for the suppression protocol)')


if __name__ == '__main__':
    main()
