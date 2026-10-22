"""Temporal results by infant posture (requires a 'posture' column, e.g. prone / supine / lateral, in the clip list).

In the study, posture was labelled per clip from the exported videos; it was confounded with the infant (the
closed-incubator infant was mostly prone, the open-incubator infant never prone), so only within-infant contrasts
are free of the infant / setting confound. Analyses (descriptive):
1. student vs supervised-only per setting x sleep state x posture cell, all architectures;
2. the primary analysis (closed incubator, quiet sleep, IR) restricted to prone and to non-prone clips;
3. keypoint confidence (fraction of positions >= 0.4, i.e. not interpolated) by setting x posture.
Effects: median per-clip relative change (MPJVE) or difference (SNR), clip bootstrap CI (10,000, seed 20261006),
Wilcoxon signed-rank (n >= 6).
Inputs: clip list with posture, per-clip metrics (clip_metrics.py), interpolation_sensitivity per_clip.csv.

Usage: python scripts/temporal/posture_analysis.py --clips clips/sleep_clips.csv \
           --per-clip results/temporal/sleep_per_clip.csv \
           --confidence results/temporal/interpolation_sensitivity/per_clip.csv --out results/temporal/posture
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.stats import BOOT_SEED, N_BOOT  # noqa: E402

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']


def compare(x, y, metric):
    x, y = np.asarray(x, float), np.asarray(y, float)
    eff = (lambda a, b: np.median(a - b, axis=-1)) if metric == 'SNR' else \
        (lambda a, b: np.median((a - b) / np.abs(b), axis=-1))
    sc, n = (1 if metric == 'SNR' else 100), len(x)
    lo, hi = np.nan, np.nan
    if n > 1:
        idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))
        lo, hi = np.percentile(eff(x[idx], y[idx]), [2.5, 97.5])
    better = (x > y) if metric == 'SNR' else (x < y)
    return dict(n=n, supervised_median=np.median(y), student_median=np.median(x), effect=sc * eff(x, y),
                ci_low=sc * lo, ci_high=sc * hi, n_student_better=int(better.sum()),
                p=wilcoxon(x, y).pvalue if n >= 6 and np.any(x != y) else np.nan)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--clips', '--per-clip', '--confidence', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    post = pd.read_csv(args.clips)[['clip_id', 'posture']]
    P = pd.read_csv(args.per_clip).merge(post, on='clip_id')
    cells, p2 = [], []
    for a in ARCHS:
        s = P[P.model == f'student_{a}'].set_index('clip_id')
        b = P[P.model == f'supervised_only_{a}'].set_index('clip_id')
        if s.empty or b.empty:
            continue
        j = s.join(b[['MPJVE', 'SNR']], rsuffix='_sup')
        for (se, st, po), g in j.groupby(['setting', 'state', 'posture']):
            for metric in ('MPJVE', 'SNR'):
                cells.append(dict(arch=a, setting=se, state=st, posture=po, metric=metric,
                                  **compare(g[metric], g[f'{metric}_sup'], metric)))
        q = j[(j.setting == 'closed_incubator') & (j.state == 'quiet_sleep') & (j.lighting == 'IR')]
        for label, g in (('all', q), ('prone', q[q.posture == 'prone']), ('non-prone', q[q.posture != 'prone'])):
            p2.append(dict(arch=a, subset=label, **compare(g.MPJVE, g.MPJVE_sup, 'MPJVE')))
    pd.DataFrame(cells).to_csv(f'{args.out}/cells.csv', index=False)
    pd.DataFrame(p2).to_csv(f'{args.out}/primary_by_posture.csv', index=False)
    cf = pd.read_csv(args.confidence).merge(post, on='clip_id')
    CF = cf.groupby(['setting', 'posture']).agg(n_clips=('clip_id', 'nunique'),
                                                 confident_supervised=('conf_frac_supervised', 'median'),
                                                 confident_student=('conf_frac_student', 'median')).reset_index()
    CF.to_csv(f'{args.out}/confidence_by_posture.csv', index=False)
    print(pd.DataFrame(p2).round(3).to_string(index=False))
    print(CF.round(3).to_string(index=False))
