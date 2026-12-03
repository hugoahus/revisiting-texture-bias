"""Table 3 of the paper from our Experiment I predictions, with bootstrap confidence intervals.

Decision rule (paper Sec. 5.1): sum the softmax over the ImageNet subclasses of each category; a
prediction is correct only if the summed probability of the TRUE category is above 0.5.
--rule argmax instead counts an image as correct if the top-1 ImageNet class belongs to the true
category (the alternative the paper mentions for its supplement).

Relative accuracy = accuracy under suppression / accuracy on the original images.
Confidence intervals: stratified bootstrap over images (50 per category), resampling the same
images for all conditions of a model (so the ratio is computed on paired data).

Usage:
    python analysis/table3.py                       # set 'confident', threshold rule
    python analysis/table3.py --rule argmax
    python analysis/table3.py --set random_s0 --bootstrap 0
Output: results/exp1/<set>/table3_<rule>_<norm>.csv and .md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CONDS = ['global_shape', 'local_shape', 'texture', 'color']

# Paper, Table 3: relative accuracy for the four suppressions, and absolute accuracy on the originals.
PAPER = pd.DataFrame([
    ('Humans',            0.965, 0.763, 0.979, 0.999, 0.969),
    ('ResNet50-standard', 0.832, 0.276, 0.795, 0.924, 0.954),
    ('ResNet50-sota',     0.943, 0.618, 0.867, 0.948, 0.931),
    ('ConvNeXt',          0.938, 0.606, 0.910, 0.961, 0.934),
    ('ConvNeXtV2',        0.949, 0.647, 0.925, 0.969, 0.940),
    ('EfficientNet',      0.870, 0.240, 0.892, 0.987, 0.856),
    ('EfficientNetV2',    0.926, 0.423, 0.897, 0.957, 0.932),
    ('MobileNetV3',       0.795, 0.217, 0.761, 0.859, 0.881),
    ('ConvMixer',         0.920, 0.437, 0.815, 0.891, 0.874),
    ('ViT',               0.930, 0.636, 0.921, 0.977, 0.929),
    ('DeiT',              0.938, 0.730, 0.926, 0.969, 0.932),
    ('Swin',              0.924, 0.713, 0.906, 0.941, 0.945),
    ('CLIP ViT',          0.959, 0.758, 0.949, 0.984, 0.936),
], columns=['paper_name'] + CONDS + ['original']).set_index('paper_name')


def correct(df, rule):
    if rule == 'threshold':
        p_true = df.apply(lambda r: r[f"p_{r['category']}"], axis=1)
        return (p_true > 0.5).to_numpy()
    return (df['top1_category'] == df['category']).to_numpy()


def table(pred, rule):
    """-> dict model -> (correct matrix [n_images x conditions], categories)"""
    out = {}
    for model, d in pred.groupby('paper_name', sort=False):
        d = d.copy()
        d['correct'] = correct(d, rule)
        wide = d.pivot(index='filename', columns='condition', values='correct')
        cats = d.drop_duplicates('filename').set_index('filename').loc[wide.index, 'category']
        out[model] = (wide, cats)
    return out


def relative(wide):
    acc = wide.mean()
    rel = {c: acc[c] / acc['original'] for c in wide.columns if c != 'original'}
    rel['original'] = acc['original']
    return rel


def bootstrap(wide, cats, B, rng):
    groups = [np.where(cats.to_numpy() == c)[0] for c in sorted(cats.unique())]
    X = wide.to_numpy(dtype=float)
    cols = list(wide.columns)
    samples = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        acc = X[idx].mean(axis=0)
        o = acc[cols.index('original')]
        samples.append([acc[i] / o if c != 'original' else o for i, c in enumerate(cols)])
    s = np.array(samples)
    return {c: (np.percentile(s[:, i], 2.5), np.percentile(s[:, i], 97.5)) for i, c in enumerate(cols)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='confident')
    ap.add_argument('--norm', default='authors')
    ap.add_argument('--rule', choices=['threshold', 'argmax'], default='threshold')
    ap.add_argument('--bootstrap', type=int, default=2000, help='number of bootstrap samples (0 = none)')
    args = ap.parse_args()

    res = REPO / 'results' / 'exp1' / args.set
    pred = pd.read_csv(res / f'predictions_{args.norm}.csv.gz')
    rng = np.random.default_rng(0)

    rows = []
    for model, (wide, cats) in table(pred, args.rule).items():
        rel = relative(wide)
        ci = bootstrap(wide, cats, args.bootstrap, rng) if args.bootstrap else {}
        for cond, val in rel.items():
            row = dict(model=model, condition=cond, ours=val)
            if cond in ci:
                row['ci_low'], row['ci_high'] = ci[cond]
            base = model.split(' [')[0]   # 'ConvNeXt [fb_in1k]' is compared with the paper's 'ConvNeXt' row
            if base in PAPER.index and cond in PAPER.columns:
                row['paper'] = PAPER.loc[base, cond]
                row['diff'] = val - row['paper']
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(res / f'table3_{args.rule}_{args.norm}.csv', index=False)

    # Markdown table in the paper's layout: "ours (paper)", flag |diff| > 0.05
    order = CONDS + ['original'] + sorted(set(out.condition) - set(CONDS) - {'original'})
    lines = ['| Model | ' + ' | '.join(order) + ' |', '|---' * (len(order) + 1) + '|']
    for model, d in out.groupby('model', sort=False):
        d = d.set_index('condition')
        cells = []
        for c in order:
            if c not in d.index:
                cells.append('')
                continue
            r = d.loc[c]
            s = f'{r.ours:.3f}'
            if 'ci_low' in r and pd.notna(r.get('ci_low')):
                s += f' [{r.ci_low:.2f}, {r.ci_high:.2f}]'
            if pd.notna(r.get('paper', np.nan)):
                s += f' ({r.paper:.3f}){" **!**" if abs(r["diff"]) > 0.05 else ""}'
            cells.append(s)
        lines.append(f'| {model} | ' + ' | '.join(cells) + ' |')
    md = '\n'.join(lines)
    note = (f'\n\nRule: {args.rule}, normalisation: {args.norm}. Cells: ours [95% bootstrap CI] (paper). '
            '"original" is absolute accuracy; other columns are relative accuracy. **!** = differs from the paper by more than 0.05.\n')
    (res / f'table3_{args.rule}_{args.norm}.md').write_text(md + note)
    print(md + note)


if __name__ == '__main__':
    main()
