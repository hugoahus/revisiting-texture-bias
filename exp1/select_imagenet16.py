"""Build an ImageNet16 image set: 50 ImageNet validation images for each of the 16 categories.

The authors' 800 images are not published, so we rebuild the selection from the paper's description
(Sec. 5.1): "the most confidently predicted samples in the ImageNet validation set by a ResNet50
pretrained on ImageNet1k, ensuring balanced subclass coverage. For categories with insufficient
confident predictions (airplane, knife, oven), additional samples were manually added."

Our choices where the paper is not specific (discussion points):
  * model: torchvision ResNet-50 IMAGENET1K_V1 (our stand-in for ResNet50-standard)
  * confidence = softmax summed over the category's subclasses, images resized to 224x224 as in the protocol
  * "confident" = confidence >= --min-conf (default 0.5, the same threshold as the decision rule)
  * balanced subclass coverage = round-robin over subclasses, most confident image of each subclass first
  * the paper added non-ImageNet images when a category had too few confident images; we instead fill up
    with the next most confident ImageNet images and mark them in the CSV (column `confident`)

--mode random draws 50 random images per category instead (best-practice check: selection bias).

Usage:
    python exp1/select_imagenet16.py                         # -> set 'confident'
    python exp1/select_imagenet16.py --mode random --seed 0  # -> set 'random_s0'
Output:
    $DATA_ROOT/imagenet16/<set>/original/<category>_<wnid>_<ImageNet file name>   (copied images)
    results/exp1/<set>/selection.csv
"""
import argparse
import os
import shutil
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import datasets
from torchvision import transforms as T

from common import (CATEGORIES, CATEGORY_INDICES, INDEX_TO_CATEGORY, IMAGENET_MEAN, IMAGENET_STD,
                    data_root, load_model, results_dir, set_dir, suppression_transform)


class Candidates(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.resize = suppression_transform('original')   # authors' pipeline: resize to 224x224
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img = np.array(Image.open(self.samples[i][0]).convert('RGB'))
        return self.to_tensor(self.resize(img))


@torch.no_grad()
def category_confidence(samples, args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = load_model('tv_resnet50', pretrained=not args.no_pretrained)
    model = model.to(device).eval()
    loader = torch.utils.data.DataLoader(Candidates(samples), batch_size=args.batch_size, num_workers=args.workers)
    conf = []
    for x in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        conf.append(p)
    p = np.concatenate(conf)
    true_cat = [INDEX_TO_CATEGORY[t] for _, t in samples]
    return np.array([p[i, CATEGORY_INDICES[c]].sum() for i, c in enumerate(true_cat)])


def round_robin(rows, n):
    """Most confident image of each subclass first, then the second most confident, ..."""
    by_sub = defaultdict(list)
    for r in sorted(rows, key=lambda r: -r['confidence']):
        by_sub[r['imagenet_idx']].append(r)
    chosen, rank = [], 0
    while len(chosen) < n and any(len(v) > rank for v in by_sub.values()):
        layer = [v[rank] for v in by_sub.values() if len(v) > rank]
        chosen += sorted(layer, key=lambda r: -r['confidence'])[: n - len(chosen)]
        rank += 1
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['confident', 'random'], default='confident')
    ap.add_argument('--seed', type=int, default=0, help='only for --mode random')
    ap.add_argument('--per-category', type=int, default=50)
    ap.add_argument('--min-conf', type=float, default=0.5)
    ap.add_argument('--name', default=None, help='set name (default: confident / random_s<seed>)')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no-pretrained', action='store_true', help='random weights; only for testing the code')
    args = ap.parse_args()
    name = args.name or ('confident' if args.mode == 'confident' else f'random_s{args.seed}')

    val = datasets.ImageNet(data_root() / 'imagenet', split='val')
    samples = [(path, t) for path, t in val.samples if t in INDEX_TO_CATEGORY]
    print(f'{len(samples)} validation images belong to the 16 categories')

    rows = [dict(source=path, imagenet_idx=t, wnid=val.wnids[t], category=INDEX_TO_CATEGORY[t])
            for path, t in samples]
    if args.mode == 'confident':
        conf = category_confidence(samples, args)
        for r, c in zip(rows, conf):
            r['confidence'] = float(c)

    selected = []
    rng = np.random.default_rng(args.seed)
    for cat in CATEGORIES:
        cand = [r for r in rows if r['category'] == cat]
        if args.mode == 'random':
            pick = [cand[i] for i in rng.choice(len(cand), args.per_category, replace=False)]
            for r in pick:
                r['confident'] = None
        else:
            confident = [r for r in cand if r['confidence'] >= args.min_conf]
            pick = round_robin(confident, args.per_category)
            for r in pick:
                r['confident'] = True
            if len(pick) < args.per_category:  # paper: "additional samples were manually added"
                rest = [r for r in cand if r['confidence'] < args.min_conf]
                fill = round_robin(rest, args.per_category - len(pick))
                for r in fill:
                    r['confident'] = False
                print(f'{cat}: only {len(pick)} confident images, filled up with {len(fill)} less confident ones')
                pick += fill
        assert len(pick) == args.per_category, (cat, len(pick))
        selected += pick

    out = set_dir(name) / 'original'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for r in selected:
        # file name format expected by the authors' ImageNet16 loader: <category>_<wnid>_...
        r['filename'] = f"{r['category']}_{r['wnid']}_{os.path.basename(r['source'])}"
        shutil.copy(r['source'], out / r['filename'])

    df = pd.DataFrame(selected).drop(columns=['source']).sort_values('filename')
    df.to_csv(results_dir(name) / 'selection.csv', index=False)
    print(f'Wrote {len(df)} images to {out}')
    print(f'Wrote {results_dir(name) / "selection.csv"}')
    if args.mode == 'confident':
        print(df.groupby('category')['confident'].mean().rename('fraction confident').to_string())


if __name__ == '__main__':
    main()
