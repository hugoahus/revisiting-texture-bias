"""Table 2: do the suppression transforms remove what they are supposed to remove?

The authors' script (feature-reliance/scripts/parallel_metrics_computation.py) computes Local Variance,
High-Frequency Energy and Gradient Correlation for the smoothing filters only. Missing and added here:
Edge-SSIM, the Patch Shuffle/Rotation rows, the harmonic means and the parameter settings of Table 2.

Metric definitions (LV, HFE, GC) are copied from the authors' script. Our assumptions (discussion points):
  * Edge-SSIM = SSIM [Wang et al. 2004] between the Sobel edge maps of the original and suppressed image
  * LV and HFE are divided by the original image's value and clipped to [0, 1] (the paper says all metrics
    are "normalized to the range [0, 1]"; Patch Shuffle gets exactly 1.000 in Table 2)
  * metric window size / radius = 11 (eval_k in the authors' script)
  * Texture / Shape = arithmetic mean of the two metrics (LV, HFE) / (ESSIM, GC). This reproduces every
    Texture/Shape entry of the paper's Table 2 from its own metric columns (e.g. Box Blur Shape:
    (0.436 + 0.289) / 2 = 0.363), whereas a harmonic mean does not (0.348). The harmonic means are kept
    in the CSV (columns 'Texture (HM)', 'Shape (HM)') for comparison
  * only the 800 PNG files in <set>/original/ are used (the folder also holds the JPEG copies made by
    select_imagenet16.py, which would count every image twice)

Usage:
    python exp1/table2_metrics.py                 # the 800 images of set 'confident'
    python exp1/table2_metrics.py --set random_s0
Output: results/table2/table2_<set>.csv and .md
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage import color
from skimage.filters import sobel
from skimage.metrics import structural_similarity
from skimage.util import view_as_windows

from common import REPO, seed_everything, set_dir, suppression_transform

EVAL_K = 11

# --- metrics copied from the authors' scripts/parallel_metrics_computation.py ---------------------
def local_variance_map(image_gray, window_size=15):
    windows = view_as_windows(image_gray, (window_size, window_size))
    var_map = np.var(windows, axis=(-2, -1))
    return np.mean(var_map)


def high_freq_energy(image_gray, radius=20):
    f = np.fft.fft2(image_gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.abs(fshift) ** 2
    h, w = magnitude_spectrum.shape
    center = (h // 2, w // 2)
    y, x = np.ogrid[:h, :w]
    mask = ((x - center[1])**2 + (y - center[0])**2) >= radius**2
    return magnitude_spectrum[mask].sum() / magnitude_spectrum.sum()


def gradient_correlation(original_gray, filtered_gray):
    grad_orig = np.gradient(original_gray)
    grad_filt = np.gradient(filtered_gray)
    corr_x = np.corrcoef(grad_orig[0].flatten(), grad_filt[0].flatten())[0, 1]
    corr_y = np.corrcoef(grad_orig[1].flatten(), grad_filt[1].flatten())[0, 1]
    return (corr_x + corr_y) / 2
# ---------------------------------------------------------------------------------------------


def edge_ssim(original_gray, filtered_gray):
    """Our interpretation of Edge-SSIM: SSIM between Sobel edge maps."""
    e1, e2 = sobel(original_gray), sobel(filtered_gray)
    rng = max(e1.max(), e2.max()) - min(e1.min(), e2.min())
    return structural_similarity(e1, e2, data_range=rng if rng > 0 else 1.0)


# Param IDs from the legend of Table 2 (paper), plus the bilateral setting used in Experiment I.
TRANSFORMS = {
    'Bilateral Filter (A)':   lambda im: cv2.bilateralFilter(im, d=11, sigmaColor=170, sigmaSpace=75),
    'Bilateral Exp. I (d=12)': lambda im: cv2.bilateralFilter(im, d=12, sigmaColor=170, sigmaSpace=75),
    'Box Blur (B)':           lambda im: cv2.blur(im, (11, 11)),
    'Gaussian Blur (C)':      lambda im: cv2.GaussianBlur(im, (11, 11), sigmaX=2.0),
    'Median Filter (D)':      lambda im: cv2.medianBlur(im, 11),
    'NLMeans Denoising (E)':  lambda im: cv2.fastNlMeansDenoising(im, h=20, templateWindowSize=11, searchWindowSize=11),
    'Patch Shuffle (F)':      'patchshuffle',
    'Patch Rotation (F)':     'patchrotation',
}
PAPER = {  # Table 2: Texture, Shape, LV, HFE, ESSIM, GC
    'Bilateral Filter (A)':  (0.521, 0.796, 0.548, 0.493, 0.737, 0.855),
    'Box Blur (B)':          (0.193, 0.363, 0.237, 0.148, 0.436, 0.289),
    'Gaussian Blur (C)':     (0.349, 0.662, 0.392, 0.306, 0.744, 0.579),
    'Median Filter (D)':     (0.357, 0.506, 0.399, 0.316, 0.584, 0.429),
    'NLMeans Denoising (E)': (0.706, 0.797, 0.723, 0.690, 0.730, 0.864),
    'Patch Shuffle (F)':     (1.000, 0.176, 1.000, 1.000, 0.205, 0.147),
    'Patch Rotation (F)':    (1.000, 0.293, 1.000, 1.000, 0.339, 0.247),
}
COLS = ['Texture', 'Shape', 'LV', 'HFE', 'ESSIM', 'GC']


def hm(a, b):
    return 2 * a * b / (a + b) if (a + b) > 0 else 0.0


def process(args):
    path, idx, clip = args
    seed_everything(1000 + idx)  # reproducible patch shuffle / rotation per image
    img = suppression_transform('original')(np.array(Image.open(path).convert('RGB')))  # resize to 224x224
    g0 = color.rgb2gray(img)
    lv0, hfe0 = local_variance_map(g0, EVAL_K), high_freq_energy(g0, EVAL_K)
    rows = []
    for name, t in TRANSFORMS.items():
        if t == 'patchshuffle':
            out = suppression_transform('local_shape')(img)                      # authors' PatchShuffle, grid 6
        elif t == 'patchrotation':
            out = suppression_transform('local_shape', test_augmentations='resize_patchrotation')(img)
        else:
            out = t(img)
        g = color.rgb2gray(out)
        lv = local_variance_map(g, EVAL_K) / lv0
        hfe = high_freq_energy(g, EVAL_K) / hfe0
        if clip:
            lv, hfe = min(lv, 1.0), min(hfe, 1.0)
        es, gc = edge_ssim(g0, g), gradient_correlation(g0, g)
        rows.append(dict(image=path.name, transform=name, LV=lv, HFE=hfe, ESSIM=es, GC=gc,
                         Texture=(lv + hfe) / 2, Shape=(es + gc) / 2,
                         **{'Texture (HM)': hm(lv, hfe), 'Shape (HM)': hm(es, gc)}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='confident')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--no-clip', action='store_true')
    args = ap.parse_args()

    files = sorted((set_dir(args.set) / 'original').glob('*.png'))  # PNGs written by evaluate.py, not the JPEG copies
    if not files:
        raise SystemExit(f'No PNG images in {set_dir(args.set) / "original"}. Run exp1/evaluate.py --set {args.set} first.')
    with Pool(args.workers) as pool:
        per_image = [r for rows in pool.imap(process, [(f, i, not args.no_clip) for i, f in enumerate(files)],
                                             chunksize=8) for r in rows]
    df = pd.DataFrame(per_image)
    table = df.groupby('transform', sort=False)[COLS + ['Texture (HM)', 'Shape (HM)']].mean()

    out = REPO / 'results' / 'table2'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f'table2_{args.set}.csv')
    lines = ['| Transformation | ' + ' | '.join(COLS) + ' |', '|---' * (len(COLS) + 1) + '|']
    for name, r in table.iterrows():
        cells = []
        for i, c in enumerate(COLS):
            s = f'{r[c]:.3f}'
            if name in PAPER:
                s += f' ({PAPER[name][i]:.3f})'
            cells.append(s)
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    md = '\n'.join(lines) + f'\n\nOurs (paper), {len(files)} images of set "{args.set}". Lower Texture / higher Shape = better for texture suppression.\n'
    (out / f'table2_{args.set}.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
