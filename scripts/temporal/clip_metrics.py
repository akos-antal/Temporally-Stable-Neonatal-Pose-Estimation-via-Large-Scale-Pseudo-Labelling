"""Per-clip temporal metrics (MPJVE, MPJAE, median velocity, SNR) of every model with saved keypoints.

Usage: python scripts/temporal/clip_metrics.py --clips clips/sleep_clips.csv \
           --keypoints work_dirs/temporal/sleep/keypoints --out results/temporal/sleep_per_clip.csv
Output: one row per model x clip, with the clip's infant / setting / state / lighting columns.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.temporal import clip_metrics  # noqa: E402
from nicu_pose.video import read_clips  # noqa: E402

CLIP_COLS = ['infant', 'setting', 'state', 'lighting']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--clips', '--keypoints', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    clips = read_clips(args.clips)
    rows = []
    for model in sorted(os.listdir(args.keypoints)):
        for c in clips.itertuples():
            f = f'{args.keypoints}/{model}/{c.clip_id}.npz'
            if not os.path.exists(f):
                print(f'missing: {model} {c.clip_id}')
                continue
            d = np.load(f)
            rows.append(dict(model=model, clip_id=c.clip_id, **{k: getattr(c, k) for k in CLIP_COLS if k in clips},
                             **clip_metrics(d['keypoints'], d['scores'], float(d['fps']))))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'{len(rows)} model x clip rows -> {args.out}')
