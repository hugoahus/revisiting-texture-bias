"""Experiment I: run all models on all suppression conditions of an ImageNet16 set.

Step 1 creates the suppressed images once (authors' transforms, fixed seed) and stores them as PNG, so
every model sees exactly the same images:  $DATA_ROOT/imagenet16/<set>/<condition>/*.png
Step 2 runs every model and stores, per image, the softmax summed per category (16 columns) and the
top-1 ImageNet class. That is all the analyses need (threshold rule, argmax rule, bootstrap).

Usage:
    python exp1/evaluate.py                          # set 'confident', all models, all conditions
    python exp1/evaluate.py --set random_s0
    python exp1/evaluate.py --models tv_resnet50 resnet50_sota
    python exp1/evaluate.py --variants local_shape:grid_size=8 texture:bilateral_d=6,sigma_color=50
    python exp1/evaluate.py --norm native            # each model's own normalisation (authors: ImageNet stats)

Output: results/exp1/<set>/predictions_<norm>.csv.gz  (finished model/condition pairs are skipped on re-runs)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from common import (CATEGORIES, CONDITIONS, INDEX_TO_CATEGORY, IMAGENET_MEAN, IMAGENET_STD, MODELS, PAPER_WEIGHTS,
                    category_probs, load_model, results_dir, seed_everything, set_dir, suppression_transform)


def parse_variant(spec):
    """'local_shape:grid_size=8' -> ('local_shape@grid_size=8', 'local_shape', {'grid_size': 8})"""
    base, _, kv = spec.partition(':')
    assert base in CONDITIONS, f'unknown condition {base}'
    overrides = {}
    for item in filter(None, kv.split(',')):
        k, v = item.split('=')
        overrides[k] = float(v) if '.' in v else int(v)
    return f'{base}@{kv}' if kv else base, base, overrides


def make_condition_images(set_name, cond_name, base, overrides, files, regen=False):
    src, dst = set_dir(set_name) / 'original', set_dir(set_name) / cond_name
    if dst.exists() and len(list(dst.glob('*.png'))) == len(files) and not regen:
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    transform = suppression_transform(base, **overrides)
    seed_everything(1)  # same seed as the authors' protocol (params.seed=1); files in sorted order
    for f in files:
        img = np.array(Image.open(src / f).convert('RGB'))
        Image.fromarray(transform(img)).save(dst / (f + '.png'))
    print(f'  created {len(files)} images in {dst}')
    return dst


class Images(torch.utils.data.Dataset):
    def __init__(self, folder, files, mean, std):
        self.paths = [folder / (f + '.png') for f in files]
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.to_tensor(Image.open(self.paths[i]).convert('RGB'))


@torch.no_grad()
def predict(model, loader, device):
    out = []
    for x in loader:
        out.append(torch.softmax(model(x.to(device)).float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='confident')
    ap.add_argument('--models', nargs='+', default=[arch for _, arch in MODELS])
    ap.add_argument('--conditions', nargs='+', default=list(CONDITIONS))
    ap.add_argument('--variants', nargs='*', default=[], help='extra conditions with changed parameters')
    ap.add_argument('--norm', choices=['authors', 'native'], default='authors')
    ap.add_argument('--batch-size', type=int, default=50)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--regen', action='store_true', help='re-create the suppressed images')
    ap.add_argument('--no-pretrained', action='store_true', help='random weights; only for testing the code')
    ap.add_argument('--paper-weights', action='store_true',
                    help='evaluate the weights described in the paper\'s supplement instead (see PAPER_WEIGHTS)')
    args = ap.parse_args()
    if args.paper_weights:
        args.models = [arch for _, arch in PAPER_WEIGHTS]

    sel = pd.read_csv(results_dir(args.set) / 'selection.csv').sort_values('filename')
    files = sel['filename'].tolist()
    true_cat = sel['category'].tolist()

    conditions = [(c, c, {}) for c in args.conditions] + [parse_variant(v) for v in args.variants]
    print('Preparing suppressed images')
    folders = {name: make_condition_images(args.set, name, base, ov, files, args.regen)
               for name, base, ov in conditions}

    out_path = results_dir(args.set) / f'predictions_{args.norm}.csv.gz'
    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path, usecols=['model', 'condition'])
        done = set(map(tuple, prev.drop_duplicates().values))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    paper_name = {arch: name for name, arch in MODELS + PAPER_WEIGHTS}
    for arch in args.models:
        todo = [c for c, _, _ in conditions if (arch, c) not in done]
        if not todo:
            print(f'{arch}: already done')
            continue
        print(f'{arch}: {len(todo)} conditions')
        model, native = load_model(arch, pretrained=not args.no_pretrained)
        model = model.to(device).eval()
        mean, std = native if args.norm == 'native' else (IMAGENET_MEAN, IMAGENET_STD)
        rows = []
        for cond in todo:
            loader = torch.utils.data.DataLoader(Images(folders[cond], files, mean, std),
                                                 batch_size=args.batch_size, num_workers=args.workers)
            p = predict(model, loader, device)
            cp = category_probs(p)
            top1 = p.argmax(axis=1)
            df = pd.DataFrame(cp, columns=[f'p_{c}' for c in CATEGORIES])
            df.insert(0, 'model', arch)
            df.insert(1, 'paper_name', paper_name.get(arch, arch))
            df.insert(2, 'condition', cond)
            df.insert(3, 'filename', files)
            df.insert(4, 'category', true_cat)
            df['top1_idx'] = top1
            df['top1_category'] = [INDEX_TO_CATEGORY.get(int(i), 'other') for i in top1]
            rows.append(df)
        new = pd.concat(rows)
        new.to_csv(out_path, mode='a', header=not out_path.exists(), index=False, compression='gzip')
        del model
        torch.cuda.empty_cache()
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
