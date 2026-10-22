"""Select random 60 s clips from closed-incubator infants not used for training (no sleep-state labels).

Input: CSV of the available 10-min recordings, columns infant, video (relative to VIDEO_ROOT), and the infant IDs
(--infants, in processing order: the order determines the random draws).
Per infant (seed 0): recordings are visited in random order (at most 40); in each, one random 60 s window is
screened: it is kept if the infant is detected (YOLOX, score >= 0.5) in 10 evenly spaced frames and its lighting
(median HSV saturation of those frames) is unambiguous. 4 IR + 4 colour clips per infant are taken (filled from
the other lighting if one is short).
Output columns: clip_id, infant, video, fps, start_frame, end_frame, det10, saturation, lighting.

Usage: python scripts/temporal/select_cross_infant_clips.py --videos recordings.csv --infants ID1 ID2 ... \
           --detector checkpoints/detector/yolox_s_infant.onnx --out clips/cross_infant_clips.csv
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.detector import InfantDetector  # noqa: E402
from nicu_pose.video import frame_saturation, lighting_of, video_path  # noqa: E402

PER_LIGHT, MAX_CANDIDATES, SEED = 4, 40, 0
CLIP_SEC, N_SCREEN, MIN_DET_SCORE = 60, 10, 0.5


def screen(detector, rel_video, rng):
    cap = cv2.VideoCapture(video_path(rel_video))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    win = int(round(CLIP_SEC * fps))
    if fps <= 0 or n < win + 1:
        cap.release()
        return None
    start = int(rng.integers(0, n - win))
    dets, sats = 0, []
    for f in np.linspace(start, start + win - 1, N_SCREEN).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, frame = cap.read()
        if not ok:
            break
        best = detector.best_infant(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        dets += best is not None and best['score'] >= MIN_DET_SCORE
        sats.append(frame_saturation(frame))
    cap.release()
    sat = float(np.median(sats)) if sats else np.nan
    return dict(video=rel_video, fps=fps, start_frame=start, end_frame=start + win, det10=dets, saturation=sat,
                lighting=lighting_of(sat) if sats else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--videos', '--detector', '--out'):
        ap.add_argument(a, required=True)
    ap.add_argument('--infants', nargs='+', required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(args.out)
    recordings = pd.read_csv(args.videos)
    detector = InfantDetector(args.detector)
    rng = np.random.default_rng(SEED)
    rows = []
    for infant in args.infants:
        videos = sorted(recordings[recordings.infant == infant].video)
        cands = []
        for v in rng.permutation(videos)[:MAX_CANDIDATES]:
            s = screen(detector, v, rng)
            if s and s['det10'] == N_SCREEN and s['lighting']:
                cands.append(s)
            ir = [c for c in cands if c['lighting'] == 'IR']
            co = [c for c in cands if c['lighting'] == 'colour']
            if len(ir) >= PER_LIGHT and len(co) >= PER_LIGHT:
                break
        ir = [c for c in cands if c['lighting'] == 'IR']
        co = [c for c in cands if c['lighting'] == 'colour']
        pick = ir[:PER_LIGHT] + co[:PER_LIGHT]
        pick += (ir[PER_LIGHT:] + co[PER_LIGHT:])[:2 * PER_LIGHT - len(pick)]
        for i, p in enumerate(pick):
            rows.append(dict(clip_id=f'{infant}_{p["lighting"]}_{i:02d}', infant=infant, **p))
        print(f'{infant}: {len(videos)} recordings, {len(cands)} usable windows, picked '
              f'{sum(p["lighting"] == "IR" for p in pick)} IR + {sum(p["lighting"] == "colour" for p in pick)} colour')
    pd.DataFrame(rows).to_csv(args.out, index=False)
