"""Cross-infant temporal analysis (S3): student vs supervised-only on random clips of infants not used for training.

- clips with an infant detection in < 90 % of frames are excluded (empty bed, caregiving occlusion);
- per clip: relative MPJVE change (student - supervised-only) / supervised-only and SNR difference (dB);
- per infant: median over its clips (the infant is the unit of analysis);
- test: two-sided Wilcoxon signed-rank test of the infant medians against 0; effect = median of the infant medians
  with 95 % percentile bootstrap CI over infants (10,000 resamples, seed 20261006).
MPJVE forms the S3 test family (Benjamini-Hochberg in statistics.py); SNR is descriptive.

Usage: python scripts/temporal/cross_infant_analysis.py --per-clip results/temporal/cross_infant_per_clip.csv \
           --boxes work_dirs/temporal/cross_infant/boxes --out results/temporal/cross_infant
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
MIN_DET_RATE = 0.9
N_BOOT, BOOT_SEED = 10000, 20261006


def infant_test(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(BOOT_SEED)
    lo, hi = np.percentile(np.median(x[rng.integers(0, len(x), size=(N_BOOT, len(x)))], axis=1), [2.5, 97.5])
    return np.median(x), lo, hi, wilcoxon(x).pvalue


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--per-clip', '--boxes', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    P = pd.read_csv(args.per_clip)
    det = {c: float((np.load(f'{args.boxes}/{c}.npz')['det_scores'] > 0).mean()) for c in P.clip_id.unique()}
    P = P[P.clip_id.map(det) >= MIN_DET_RATE]
    infants, tests = [], []
    for a in ARCHS:
        s = P[P.model == f'student_{a}'].set_index('clip_id')
        b = P[P.model == f'supervised_only_{a}'].set_index('clip_id')
        if s.empty or b.empty:
            print(f'skipped {a}: per-clip metrics missing')
            continue
        j = s.join(b, lsuffix='_stu', rsuffix='_sup', how='inner')
        j['MPJVE_rel'] = (j.MPJVE_stu - j.MPJVE_sup) / j.MPJVE_sup
        j['SNR_diff'] = j.SNR_stu - j.SNR_sup
        I = j.groupby('infant_stu').agg(n_clips=('MPJVE_rel', 'size'), MPJVE_sup=('MPJVE_sup', 'median'),
                                        MPJVE_stu=('MPJVE_stu', 'median'), MPJVE_rel=('MPJVE_rel', 'median'),
                                        SNR_sup=('SNR_sup', 'median'), SNR_stu=('SNR_stu', 'median'),
                                        SNR_diff=('SNR_diff', 'median')).reset_index().rename(columns={'infant_stu': 'infant'})
        infants.append(I.assign(arch=a))
        for metric, col, scale, better in (('MPJVE', 'MPJVE_rel', 100, I.MPJVE_rel < 0), ('SNR', 'SNR_diff', 1, I.SNR_diff > 0)):
            med, lo, hi, p = infant_test(I[col])
            tests.append(dict(arch=a, metric=metric, n_infants=len(I), n_clips=int(I.n_clips.sum()),
                              value_supervised_only=I[f'{metric}_sup'].median(), value_student=I[f'{metric}_stu'].median(),
                              effect=scale * med, ci_low=scale * lo, ci_high=scale * hi,
                              n_infants_student_better=int(better.sum()), p=p, unit='%' if metric == 'MPJVE' else 'dB'))
    pd.concat(infants).to_csv(f'{args.out}/per_infant.csv', index=False)
    T = pd.DataFrame(tests)
    T.to_csv(f'{args.out}/tests.csv', index=False)
    print(f'clips kept: {P.clip_id.nunique()}')
    print(T.round(4).to_string(index=False))
