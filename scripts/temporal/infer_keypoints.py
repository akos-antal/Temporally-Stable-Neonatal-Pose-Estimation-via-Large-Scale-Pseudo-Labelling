"""Pose inference on every frame of every clip, on the cached boxes (detect_boxes.py).

Top-down models: batched inference identical to mmpose.apis.inference_topdown. MediaPipe (--mediapipe): BlazePose
heavy in static image mode inside the box enlarged x1.25 (CPU). Output per clip:
<out-dir>/<name>/<clip_id>.npz with keypoints (T, 17, 2), scores (T, 17), fps.

Usage:
  python scripts/temporal/infer_keypoints.py --clips clips/sleep_clips.csv --boxes work_dirs/temporal/sleep/boxes \
      --config configs/student/darkpose32.py --checkpoint 'work_dirs/student/darkpose32/best_*.pth' \
      --name student_darkpose32 --out-dir work_dirs/temporal/sleep/keypoints
  python scripts/temporal/infer_keypoints.py --clips ... --boxes ... --mediapipe --name mediapipe_heavy --out-dir ...
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.video import read_clips, read_frames, video_path  # noqa: E402

BATCH = 32


def run_topdown(net, frames_iter, bboxes):
    kps, scs, buf, start = [], [], [], 0
    for i, frame in enumerate(frames_iter):
        buf.append(frame)
        if len(buf) == BATCH:
            k, s = net(buf, bboxes[start:start + len(buf)])
            kps.append(k)
            scs.append(s)
            buf, start = [], i + 1
    if buf:
        k, s = net(buf, bboxes[start:start + len(buf)])
        kps.append(k)
        scs.append(s)
    return np.concatenate(kps), np.concatenate(scs)


def run_mediapipe(pose, frames_iter, bboxes):
    from nicu_pose.mediapipe_pose import predict
    kps, scs = [], []
    for frame, b in zip(frames_iter, bboxes):
        kp, sc, _ = predict(pose, frame, b)
        kps.append(kp)
        scs.append(sc)
    return np.array(kps), np.array(scs)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--clips', '--boxes', '--name', '--out-dir'):
        ap.add_argument(a, required=True)
    ap.add_argument('--config')
    ap.add_argument('--checkpoint', help='path or glob matching exactly one file')
    ap.add_argument('--mediapipe', action='store_true')
    args = ap.parse_args()
    out_dir = f'{args.out_dir}/{args.name}'
    os.makedirs(out_dir, exist_ok=True)
    if args.mediapipe:
        import mediapipe as mp
        model = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5)
        run = run_mediapipe
    else:
        from nicu_pose.inference import BatchedTopdown
        model = BatchedTopdown(args.config, args.checkpoint)
        run = run_topdown
    for c in read_clips(args.clips).itertuples():
        out = f'{out_dir}/{c.clip_id}.npz'
        if os.path.exists(out):
            continue
        box = np.load(f'{args.boxes}/{c.clip_id}.npz')
        frames = read_frames(video_path(c.video), box['start_frame'], len(box['bboxes']))
        kp, sc = run(model, frames, box['bboxes'])
        np.savez_compressed(out, keypoints=kp.astype(np.float32), scores=sc.astype(np.float32), fps=box['fps'])
        print(f'[{args.name}] {c.clip_id}: {len(kp)} frames', flush=True)
