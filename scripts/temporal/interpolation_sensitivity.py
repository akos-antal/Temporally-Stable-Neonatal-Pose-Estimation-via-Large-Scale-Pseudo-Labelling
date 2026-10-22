"""Does the interpolation of low-confidence keypoints drive the student vs supervised-only jitter difference?

Per architecture and clip:
1. fraction of keypoint-frames (eyes excluded) with confidence >= 0.4, i.e. not interpolated, for both models;
2. interpolation-free MPJVE / MPJAE on the common support (nicu_pose.temporal.common_support_jitter).
Paired Wilcoxon tests over clips per infant x state x lighting cell.

Usage: python scripts/temporal/interpolation_sensitivity.py --clips clips/sleep_clips.csv \
           --keypoints work_dirs/temporal/sleep/keypoints --out results/temporal/interpolation_sensitivity
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.temporal import CONF_THRESHOLD, EYES, common_support_jitter  # noqa: E402
from nicu_pose.video import read_clips  # noqa: E402

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
NON_EYE = [k for k in range(17) if k not in EYES]
CELL = ['setting', 'state', 'lighting']


def load(root, model, clip):
    d = np.load(f'{root}/{model}/{clip}.npz')
    return d['keypoints'].astype(float), d['scores'].astype(float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--clips', '--keypoints', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clips = read_clips(args.clips)
    rows = []
    for arch in ARCHS:
        A, B = f'student_{arch}', f'supervised_only_{arch}'
        if not (os.path.isdir(f'{args.keypoints}/{A}') and os.path.isdir(f'{args.keypoints}/{B}')):
            print(f'skipped {arch}: keypoints missing')
            continue
        for c in clips.itertuples():
            kp_a, sc_a = load(args.keypoints, A, c.clip_id)
            kp_b, sc_b = load(args.keypoints, B, c.clip_id)
            rows.append(dict(arch=arch, clip_id=c.clip_id, **{k: getattr(c, k) for k in CELL},
                             conf_frac_student=(sc_a[:, NON_EYE] >= CONF_THRESHOLD).mean(),
                             conf_frac_supervised=(sc_b[:, NON_EYE] >= CONF_THRESHOLD).mean(),
                             **common_support_jitter(kp_a, sc_a, kp_b, sc_b)))
    P = pd.DataFrame(rows)
    P.to_csv(f'{args.out}/per_clip.csv', index=False)
    summary = []
    for (arch, *cell), g in P.groupby(['arch'] + CELL):
        h = g.dropna(subset=['MPJVE_A', 'MPJVE_B'])
        d = g.conf_frac_student - g.conf_frac_supervised
        rel = (h.MPJVE_A - h.MPJVE_B) / h.MPJVE_B
        summary.append(dict(
            arch=arch, **dict(zip(CELL, cell)), n_clips=len(g),
            conf_frac_supervised_median=g.conf_frac_supervised.median(),
            conf_frac_student_median=g.conf_frac_student.median(), conf_frac_diff_median=d.median(),
            p_conf=wilcoxon(g.conf_frac_student, g.conf_frac_supervised).pvalue if (d != 0).any() else np.nan,
            common_support_frac_median=h.support_frac.median(),
            MPJVE_common_rel_change_median_pct=100 * rel.median(),
            MPJVE_common_student_better=f'{int((h.MPJVE_A < h.MPJVE_B).sum())}/{len(h)}',
            p_MPJVE_common=wilcoxon(h.MPJVE_A, h.MPJVE_B).pvalue if len(h) >= 6 else np.nan,
            MPJAE_common_rel_change_median_pct=100 * ((h.MPJAE_A - h.MPJAE_B) / h.MPJAE_B).median(),
            p_MPJAE_common=wilcoxon(h.MPJAE_A, h.MPJAE_B).pvalue if len(h) >= 6 else np.nan))
    pd.DataFrame(summary).to_csv(f'{args.out}/summary.csv', index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
