"""Detect the infant box in every frame of every clip (run once; shared by all pose models).

Best infant detection per frame (YOLOX); frames without one get the fallback box (full height, central part of
the width). Output per clip: <out-dir>/<clip_id>.npz with bboxes (T, 4; x1 y1 x2 y2), det_scores (T,; 0 for the
fallback), fps, start_frame.

Usage: python scripts/temporal/detect_boxes.py --clips clips/sleep_clips.csv \
           --detector checkpoints/detector/yolox_s_infant.onnx --out-dir work_dirs/temporal/sleep/boxes
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.detector import InfantDetector, fallback_box  # noqa: E402
from nicu_pose.video import read_clips, read_frames, video_path  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--clips', '--detector', '--out-dir'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    detector = InfantDetector(args.detector)
    for c in read_clips(args.clips).itertuples():
        out = f'{args.out_dir}/{c.clip_id}.npz'
        if os.path.exists(out):
            continue
        video = video_path(c.video)
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        bboxes, scores = [], []
        for frame in read_frames(video, c.start_frame, c.end_frame - c.start_frame):
            det = detector.best_infant(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if det is None:
                det = dict(bbox=fallback_box(width, height), score=0.0)
            x, y, w, h = det['bbox']
            bboxes.append([x, y, x + w, y + h])
            scores.append(det['score'])
        np.savez_compressed(out, bboxes=np.array(bboxes, dtype=np.float32), det_scores=np.array(scores, np.float32),
                            fps=fps, start_frame=c.start_frame)
        print(f'{c.clip_id}: {len(bboxes)} frames, fps {fps:.2f}, no detection in {int((np.array(scores) == 0).sum())}',
              flush=True)
