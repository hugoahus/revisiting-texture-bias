"""Download and check all data needed for the experiments.

Usage:
    export DATA_ROOT=~/data/texture      # same value for every script
    python scripts/prepare_data.py               # everything
    python scripts/prepare_data.py --only imagenet

Layout created under $DATA_ROOT (matches feature-reliance/conf/datasets.yaml):
    datasets/caltech101, datasets/flowers-102, datasets/oxford-iiit-pet, datasets/stl10_binary
    imagenet/   <- put ILSVRC2012_img_val.tar and ILSVRC2012_devkit_t12.tar.gz here yourself
                   (from image-net.org); this script unpacks and checks them.

The authors' data loaders do not download anything (download=False), so this has to run first.
"""
import argparse
import os
import sys

from torchvision import datasets


def data_root():
    root = os.environ.get('DATA_ROOT')
    if not root:
        sys.exit('Set DATA_ROOT first, e.g.  export DATA_ROOT=~/data/texture')
    return os.path.expanduser(root)


def prepare_cv_datasets(root):
    root = os.path.join(root, 'datasets')
    os.makedirs(root, exist_ok=True)
    jobs = {
        'caltech101': lambda: datasets.Caltech101(root, download=True),
        'flowers102': lambda: [datasets.Flowers102(root, split=s, download=True) for s in ('train', 'val', 'test')],
        'oxfordiiitpet': lambda: [datasets.OxfordIIITPet(root, split=s, download=True) for s in ('trainval', 'test')],
        'stl10': lambda: [datasets.STL10(root, split=s, download=True) for s in ('train', 'test')],
    }
    failed = []
    for name, job in jobs.items():
        print(f'--- {name}')
        try:
            job()
            print(f'{name}: OK')
        except Exception as e:  # e.g. Google Drive quota for Caltech101
            print(f'{name}: FAILED ({e})')
            failed.append(name)
    if 'caltech101' in failed:
        print('\nCaltech101 can be downloaded by hand from https://data.caltech.edu/records/mzrjq-6wc02 ;\n'
              f'unpack it so that {root}/caltech101/101_ObjectCategories exists, then run this script again.')
    return failed


def prepare_imagenet(root):
    root = os.path.join(root, 'imagenet')
    os.makedirs(root, exist_ok=True)
    print('--- imagenet (validation set)')
    already_parsed = os.path.exists(os.path.join(root, 'meta.bin')) and os.path.isdir(os.path.join(root, 'val'))
    have_tars = all(os.path.exists(os.path.join(root, f))
                    for f in ['ILSVRC2012_img_val.tar', 'ILSVRC2012_devkit_t12.tar.gz'])
    if not (already_parsed or have_tars):
        print(f'imagenet: MISSING. Put ILSVRC2012_img_val.tar and ILSVRC2012_devkit_t12.tar.gz in {root}')
        return ['imagenet']
    # The first time, torchvision unpacks the tar and sorts the 50,000 images into one folder per class.
    val = datasets.ImageNet(root, split='val')
    assert len(val) == 50000, f'expected 50000 validation images, found {len(val)}'
    print(f'imagenet: OK ({len(val)} validation images, {len(val.classes)} classes)')
    return []


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=['cv', 'imagenet'], default=None)
    args = parser.parse_args()

    root = data_root()
    failed = []
    if args.only in (None, 'imagenet'):
        failed += prepare_imagenet(root)
    if args.only in (None, 'cv'):
        failed += prepare_cv_datasets(root)
    print('\nAll data ready.' if not failed else f'\nNot ready: {failed}')
    sys.exit(1 if failed else 0)
