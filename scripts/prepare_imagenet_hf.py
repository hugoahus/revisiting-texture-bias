"""Prepare the ImageNet validation set from the Hugging Face copy instead of image-net.org.

Use this when image-net.org is not reachable. The Hugging Face dataset ILSVRC/imagenet-1k contains the same
50,000 validation images as ILSVRC2012_img_val.tar. It is stored as Parquet files data/validation-*.parquet
(column image = JPEG bytes + original file name, column label = class index 0-999 in the standard order).
Older versions of the dataset had one file data/val_images.tar.gz instead; both are supported.

This script builds exactly the layout that torchvision.datasets.ImageNet(root, split='val') creates from the
official tar + devkit, so all other scripts (exp1/, the authors' code) work unchanged:
    $DATA_ROOT/imagenet/val/<wnid>/ILSVRC2012_val_<number>.JPEG   (original file names)
    $DATA_ROOT/imagenet/meta.bin                                 (wnid -> class names, built from timm's
                                                                  ImageNet class list instead of the devkit)

Usage:
    1. Accept the terms on https://huggingface.co/datasets/ILSVRC/imagenet-1k (needs a Hugging Face account)
    2. hf auth login            (paste a read token from https://huggingface.co/settings/tokens)
    3. hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/validation-*" --local-dir $DATA_ROOT/imagenet/hf
    4. pip install pyarrow && python scripts/prepare_imagenet_hf.py
    5. python scripts/prepare_data.py --only imagenet     (checks that 50,000 images are found)
"""
import argparse
import os
import re
import sys
import tarfile
from glob import glob
from collections import Counter
from pathlib import Path

import torch
from timm.data import ImageNetInfo

NAME = re.compile(r'(ILSVRC2012_val_\d{8})_(n\d{8})\.JPEG$', re.IGNORECASE)
STEM = re.compile(r'(ILSVRC2012_val_\d{8})', re.IGNORECASE)


def main():
    root_env = os.environ.get('DATA_ROOT')
    if not root_env:
        sys.exit('Set DATA_ROOT first, e.g.  export DATA_ROOT=~/data/texture')
    root = Path(root_env).expanduser() / 'imagenet'

    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=str(root / 'hf' / 'data'),
                    help='folder with validation-*.parquet (or val_images.tar.gz) from the Hugging Face dataset')
    args = ap.parse_args()
    src = Path(args.src).expanduser()

    # Class names in the same format torchvision builds from the devkit: wnid -> tuple of names
    info = ImageNetInfo()
    wnids = [info.index_to_label_name(i) for i in range(info.num_classes())]
    wnid_to_classes = {w: tuple(s.strip() for s in info.index_to_description(i).split(','))
                       for i, w in enumerate(wnids)}

    val_dir = root / 'val'
    per_image = {}

    def save(stem, wnid, data):
        out = val_dir / wnid / f'{stem}.JPEG'
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.write_bytes(data)
        if stem in per_image:
            sys.exit(f'Duplicate image {stem}')
        per_image[stem] = wnid
        if len(per_image) % 5000 == 0:
            print(f'  {len(per_image)} images')

    parquets = sorted(glob(str(src / 'validation-*.parquet')))
    tar_path = src / 'val_images.tar.gz'
    if parquets:
        import pyarrow.parquet as pq
        print(f'Reading {len(parquets)} Parquet files from {src} into {val_dir} (a few minutes)...')
        for f in parquets:
            table = pq.read_table(f, columns=['image', 'label'])
            for img, label in zip(table.column('image').to_pylist(), table.column('label').to_pylist()):
                m = STEM.search(os.path.basename(img.get('path') or ''))
                if m:
                    stem = m.group(1)
                else:  # no original file name stored: number the images in file order instead
                    stem = f'ILSVRC2012_val_{len(per_image) + 1:08d}'
                    if not per_image:
                        print('  note: no original file names in the Parquet files, numbering images in order')
                if not 0 <= label < 1000:
                    sys.exit(f'Unexpected label {label} in {f}')
                save(stem, wnids[label], img['bytes'])
    elif tar_path.exists():
        print(f'Unpacking {tar_path} into {val_dir} (a few minutes)...')
        with tarfile.open(tar_path, 'r:*') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                m = NAME.search(os.path.basename(member.name))
                if not m:
                    continue
                if m.group(2) not in wnid_to_classes:
                    sys.exit(f'Unknown class {m.group(2)} in {member.name}')
                with tar.extractfile(member) as fh:
                    save(m.group(1), m.group(2), fh.read())
    else:
        sys.exit(f'No validation-*.parquet or val_images.tar.gz in {src}\nDownload first (see the top of this file).')

    counts = Counter(per_image.values())
    print(f'{len(per_image)} images in {len(counts)} classes')
    if len(per_image) != 50000 or len(counts) != 1000 or set(counts.values()) != {50}:
        sys.exit('Expected 50,000 images, 50 per class in 1000 classes. Is the download complete?')

    # meta.bin: (wnid -> class names, wnid of every val image in file order), as torchvision writes it
    val_wnids = [per_image[k] for k in sorted(per_image)]
    torch.save((wnid_to_classes, val_wnids), root / 'meta.bin')
    print(f'Wrote {root / "meta.bin"}')
    print('Done. You can delete the download to save ~6.7 GB:  rm -r', src.parent)


if __name__ == '__main__':
    main()
