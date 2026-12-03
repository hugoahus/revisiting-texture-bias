"""Collect the suppression-protocol results of Experiment II and draw our version of Fig. 4a-c.

Reads every test run written by the authors' test.py:
    <log dir>/<dataset>/resnet50/pretrained/resize_<setup>/version_*/{hparams.yaml, metrics.csv}
and rescales accuracy as in the paper (Sec. 5.2): chance level -> 0, accuracy on original images -> 1.

Usage:
    python exp2/collect_results.py                    # accuracy = test_accmic (standard accuracy)
    python exp2/collect_results.py --metric test_accmac
Output: results/exp2/curves_<metric>.csv and results/exp2/fig4_cv_<metric>.png
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FEATURE = {'patch_shuffle': 'shape', 'bilateral': 'texture', 'grayscale': 'color'}


def strength(setup, aug):
    """Suppression strength of one run, as plotted on the x-axis."""
    if setup == 'patch_shuffle':
        return aug['grid_size'], f"{aug['grid_size']}"
    if setup == 'bilateral':
        return aug['bilateral_d'], f"d={aug['bilateral_d']}, c={aug['sigma_color']}"
    if setup == 'grayscale':
        return aug['gray_alpha'], f"{aug['gray_alpha']}"
    return 0, 'none'


def read_runs(log_dir, metric):
    rows = []
    for ds_dir in sorted(p for p in log_dir.iterdir() if p.is_dir()):
        base = ds_dir / 'resnet50' / 'pretrained'
        for setup_dir in sorted(base.glob('resize_*')):
            setup = setup_dir.name[len('resize_'):]
            for run in sorted(setup_dir.glob('version_*'), key=lambda p: int(p.name.split('_')[1])):
                hp, mc = run / 'hparams.yaml', run / 'metrics.csv'
                if not (hp.exists() and mc.exists()):
                    continue
                cfg = yaml.safe_load(hp.read_text())['cfg']
                m = pd.read_csv(mc)
                if metric not in m:
                    continue
                x, label = strength(setup, cfg['dataaug'])
                rows.append(dict(dataset=ds_dir.name, setup=setup, x=x, label=label, run=run.name,
                                 acc=float(m[metric].dropna().iloc[-1]),
                                 num_classes=cfg['dataset']['num_classes']))
    df = pd.DataFrame(rows)
    # if a setting was run more than once, keep the latest run
    return df.drop_duplicates(['dataset', 'setup', 'x'], keep='last')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log-dir', default=None, help='default: $DATA_ROOT/logs/exp2')
    ap.add_argument('--metric', default='test_accmic', help='test_accmic (accuracy) or test_accmac (balanced)')
    args = ap.parse_args()
    log_dir = Path(args.log_dir) if args.log_dir else Path(os.environ['DATA_ROOT']).expanduser() / 'logs' / 'exp2'

    df = read_runs(log_dir, args.metric)
    base = df[df.setup == 'no_suppression'].set_index('dataset')['acc']
    df = df[df.setup != 'no_suppression'].copy()
    df['baseline'] = df.dataset.map(base)
    df['chance'] = 1.0 / df.num_classes
    df['normalized'] = (df.acc - df.chance) / (df.baseline - df.chance)
    df['feature'] = df.setup.map(FEATURE).fillna(df.setup)

    out = REPO / 'results' / 'exp2'
    out.mkdir(parents=True, exist_ok=True)
    df.sort_values(['feature', 'dataset', 'x']).to_csv(out / f'curves_{args.metric}.csv', index=False)
    print(pd.DataFrame({'baseline accuracy': base}).to_string())

    feats = [f for f in ['shape', 'texture', 'color'] if f in set(df.feature)]
    fig, axes = plt.subplots(1, len(feats), figsize=(5 * len(feats), 4), squeeze=False)
    titles = {'shape': 'Shape (Patch Shuffle, grid size)', 'texture': 'Texture (bilateral filter)',
              'color': 'Color (grayscale, alpha)'}
    for ax, feat in zip(axes[0], feats):
        d = df[df.feature == feat]
        for ds, g in d.groupby('dataset'):
            g = g.sort_values('x')
            ax.plot(g.x, g.normalized, marker='o', label=ds)
        if feat == 'texture':
            ticks = d.drop_duplicates('x').sort_values('x')
            ax.set_xticks(ticks.x)
            ax.set_xticklabels(ticks.label, rotation=30, ha='right', fontsize=8)
        ax.axhline(0, color='grey', lw=0.8, ls='--')
        ax.set_title(titles[feat])
        ax.set_ylabel('normalized accuracy (chance = 0, original = 1)')
        ax.set_ylim(-0.1, 1.1)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f'fig4_cv_{args.metric}.png', dpi=150)
    print(f'Wrote {out / f"curves_{args.metric}.csv"} and {out / f"fig4_cv_{args.metric}.png"}')


if __name__ == '__main__':
    main()
