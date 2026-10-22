"""Per-joint velocity and frame-to-frame left/right identity swaps in the sleep-state clips (Supplementary Table S19).

Same preprocessing and normalisation as the temporal metrics (confidence 0.4 + linear interpolation, median torso
length, % torso length per frame).
Swap event for a left/right joint pair at frame t: exchanging the two labels explains the motion from frame t-1 to t
much better than keeping them,
    ||l_t - r_t-1|| + ||r_t - l_t-1||  <  0.5 * (||l_t - l_t-1|| + ||r_t - r_t-1||),
and the jump is large: (||l_t - l_t-1|| + ||r_t - r_t-1||) / 2 > 0.10 x torso length. A flip and the flip back are
two events; a joint that stays mislabelled produces no further events.
Outputs (<out>/): per_joint_velocity.csv (mean / median velocity per joint, model, clip), swap_events.csv (events per
pair, model, clip), swap_share.csv (per model and clip: number of events, share of the summed joint velocity in swap
frames, MPJVE with and without swap frames), summary.csv (student vs supervised-only with and without swap frames).

Usage: python scripts/temporal/swap_analysis.py --clips clips/sleep_clips.csv \
           --keypoints work_dirs/temporal/sleep/keypoints --out results/temporal/swaps
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.temporal import EYES, preprocess, torso_length  # noqa: E402
from nicu_pose.video import read_clips  # noqa: E402

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
NAMES = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
         'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
PAIRS = {'ear': (3, 4), 'shoulder': (5, 6), 'elbow': (7, 8), 'wrist': (9, 10), 'hip': (11, 12), 'knee': (13, 14),
         'ankle': (15, 16)}
NON_EYE = [k for k in range(17) if k not in EYES]
RATIO, MIN_JUMP = 0.5, 0.10
CELL = ['setting', 'state', 'lighting']


def analyse(kp, sc):
    c = preprocess(kp, sc)
    norm = torso_length(c)
    vel = np.linalg.norm(np.diff(c, axis=0), axis=2) / norm * 100
    swap = np.zeros_like(vel, dtype=bool)
    events = {}
    for name, (l, r) in PAIRS.items():
        straight = (np.linalg.norm(c[1:, l] - c[:-1, l], axis=1) + np.linalg.norm(c[1:, r] - c[:-1, r], axis=1)) / norm
        crossed = (np.linalg.norm(c[1:, l] - c[:-1, r], axis=1) + np.linalg.norm(c[1:, r] - c[:-1, l], axis=1)) / norm
        ev = (crossed < RATIO * straight) & (straight / 2 > MIN_JUMP) & np.isfinite(straight) & np.isfinite(crossed)
        events[name] = int(ev.sum())
        swap[ev, l] = swap[ev, r] = True
    v, s = vel[:, NON_EYE], swap[:, NON_EYE]
    ok = np.isfinite(v)
    return dict(vel=vel, events=events, n_frames=len(c), MPJVE=np.nanmean(v),
                MPJVE_no_swap=np.nanmean(np.where(s, np.nan, v)),
                swap_share=np.nansum(v[s & ok]) / np.nansum(v[ok]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--clips', '--keypoints', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clips = read_clips(args.clips)
    pj, ev, sh = [], [], []
    for a in ARCHS:
        for regime in ('supervised_only', 'student'):
            m = f'{regime}_{a}'
            if not os.path.isdir(f'{args.keypoints}/{m}'):
                print(f'skipped {m}: keypoints missing')
                continue
            for c in clips.itertuples():
                d = np.load(f'{args.keypoints}/{m}/{c.clip_id}.npz')
                r = analyse(d['keypoints'], d['scores'])
                base = dict(arch=a, regime=regime, clip_id=c.clip_id, **{k: getattr(c, k) for k in CELL})
                for k in NON_EYE:
                    pj.append(dict(base, joint=NAMES[k], mean_vel=np.nanmean(r['vel'][:, k]),
                                   median_vel=np.nanmedian(r['vel'][:, k])))
                for name, n in r['events'].items():
                    ev.append(dict(base, pair=name, events=n, per_1000_frames=1000 * n / r['n_frames']))
                sh.append(dict(base, MPJVE=r['MPJVE'], MPJVE_no_swap=r['MPJVE_no_swap'], swap_share=r['swap_share'],
                               n_events=sum(r['events'].values())))
    PJ, EV, SH = pd.DataFrame(pj), pd.DataFrame(ev), pd.DataFrame(sh)
    PJ.to_csv(f'{args.out}/per_joint_velocity.csv', index=False)
    EV.to_csv(f'{args.out}/swap_events.csv', index=False)
    SH.to_csv(f'{args.out}/swap_share.csv', index=False)
    rows = []
    for (a, *cell), g in SH.groupby(['arch'] + CELL):
        w = g.pivot(index='clip_id', columns='regime', values=['MPJVE', 'MPJVE_no_swap', 'swap_share', 'n_events'])
        rel = lambda col: 100 * np.median((w[(col, 'student')] - w[(col, 'supervised_only')]) / w[(col, 'supervised_only')])
        rows.append(dict(arch=a, **dict(zip(CELL, cell)), n_clips=len(w),
                         clips_with_swaps_supervised=int((w[('n_events', 'supervised_only')] > 0).sum()),
                         clips_with_swaps_student=int((w[('n_events', 'student')] > 0).sum()),
                         mean_swap_share_supervised=w[('swap_share', 'supervised_only')].mean(),
                         mean_swap_share_student=w[('swap_share', 'student')].mean(),
                         MPJVE_change_pct=rel('MPJVE'), MPJVE_change_no_swap_pct=rel('MPJVE_no_swap'),
                         p_no_swap=wilcoxon(w[('MPJVE_no_swap', 'student')], w[('MPJVE_no_swap', 'supervised_only')]).pvalue))
    pd.DataFrame(rows).to_csv(f'{args.out}/summary.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
