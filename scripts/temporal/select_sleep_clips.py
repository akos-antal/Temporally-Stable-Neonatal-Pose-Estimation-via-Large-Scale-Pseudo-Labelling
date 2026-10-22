"""Select 60 s clips of quiet and active sleep from the nurses' sleep-state annotations.

Input: one row per annotator vote on a 60 s video segment (CSV export of the annotation database, in its original
row order), columns: videoID, startSec, endSec, label, video (path relative to VIDEO_ROOT), infant.
Labels are the database's original (Hungarian) strings; 'Csendes Alvás' (quiet sleep) and 'Aktív Alvás'
(active sleep) are used, other labels only count as votes. Keep the original strings and row order: the
consensus step sorts with pandas' default (unstable) sort, so both determine which clips are drawn.
- consensus: >= 3 votes and >= 80 % for the most frequent label
- infants: given with --infant ID:SETTING (setting closed_incubator / open_incubator); in the study, the two
  annotated infants never used for training (one closed incubator, one open incubator)
- lighting (IR / colour) from the HSV saturation of the segment's middle frame; ambiguous segments dropped
- up to 20 random clips (seed 0) per infant x state x lighting cell
Output columns: clip_id, infant, setting, state, lighting, video, start_frame, end_frame, fps, saturation, n_votes,
n_majority, videoID.

Usage: python scripts/temporal/select_sleep_clips.py --annotations nurse_annotations.csv \
           --infant <ID>:closed_incubator --infant <ID>:open_incubator --out clips/sleep_clips.csv
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.video import frame_saturation, lighting_of, video_path  # noqa: E402

STATES = {'Csendes Alvás': 'quiet_sleep', 'Aktív Alvás': 'active_sleep'}
N_PER_CELL = 20
MIN_VOTES, MIN_AGREEMENT = 3, 0.8
SEED = 0


def middle_frame_lighting(video, start_sec, end_sec):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * (start_sec + end_sec) / 2))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, fps, None
    sat = frame_saturation(frame)
    return lighting_of(sat), fps, sat


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--annotations', required=True)
    ap.add_argument('--infant', action='append', required=True, help='ID:SETTING, repeatable')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    INFANTS = dict(x.upper().split(':', 1) for x in args.infant)
    INFANTS = {k: v.lower() for k, v in INFANTS.items()}
    df = pd.read_csv(args.annotations)
    df['infant'] = df.infant.str.upper()
    df = df[df.infant.isin(INFANTS)]
    seg = ['videoID', 'startSec', 'endSec']
    votes = df.groupby(seg).size().rename('n_votes')
    top = (df.groupby(seg + ['label']).size().rename('n_majority').reset_index()
           .sort_values('n_majority').drop_duplicates(seg, keep='last').set_index(seg))
    cons = top.join(votes)
    cons = cons[(cons.n_votes >= MIN_VOTES) & (cons.n_majority / cons.n_votes >= MIN_AGREEMENT)].reset_index()
    cons = cons[cons.label.isin(STATES)].merge(df.drop_duplicates(seg)[seg + ['video', 'infant']], on=seg)
    cons = cons[[os.path.exists(video_path(v)) for v in cons.video]].copy()
    cons['state'] = cons.label.map(STATES)
    light = [middle_frame_lighting(video_path(r.video), r.startSec, r.endSec) for r in cons.itertuples()]
    cons['lighting'], cons['fps'], cons['saturation'] = zip(*light)
    cons = cons[cons.lighting.notna()]

    rng = np.random.default_rng(SEED)
    picked = [g.iloc[rng.permutation(len(g))[:N_PER_CELL]] for _, g in cons.groupby(['infant', 'state', 'lighting'])]
    clips = pd.concat(picked).reset_index(drop=True)
    clips['clip_id'] = [f'{b}_{s}_{l}_{i:03d}' for i, (b, s, l) in enumerate(zip(clips.infant, clips.state, clips.lighting))]
    clips['setting'] = clips.infant.map(INFANTS)
    clips['start_frame'] = [int(round(s * f)) for s, f in zip(clips.startSec, clips.fps)]
    clips['end_frame'] = [int(round(e * f)) for e, f in zip(clips.endSec, clips.fps)]
    cols = ['clip_id', 'infant', 'setting', 'state', 'lighting', 'video', 'start_frame', 'end_frame', 'fps',
            'saturation', 'n_votes', 'n_majority', 'videoID']
    clips[cols].to_csv(args.out, index=False)
    print(clips.groupby(['infant', 'state', 'lighting']).size().to_string())
