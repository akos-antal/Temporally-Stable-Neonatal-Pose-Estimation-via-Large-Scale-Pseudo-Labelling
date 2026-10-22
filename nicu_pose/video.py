"""Clip lists and frame reading.

A clip list (CSV) has one row per clip with at least: clip_id, infant, video (path relative to VIDEO_ROOT),
start_frame, end_frame (exclusive), lighting (IR / colour); the sleep-state clips also have setting and state.
"""
import os

import cv2
import pandas as pd

VIDEO_ROOT = os.environ.get('VIDEO_ROOT', 'data/videos')

# Lighting from the mean HSV saturation of a frame: the IR frames of these cameras are slightly tinted
# (saturation ~15-17), colour frames > 25; frames in between (dawn / dusk) are ambiguous and not used.
IR_SATURATION_MAX = 18.0
COLOUR_SATURATION_MIN = 25.0


def video_path(rel):
    return os.path.join(VIDEO_ROOT, rel)


def read_clips(path):
    return pd.read_csv(path)


def lighting_of(saturation):
    if saturation < IR_SATURATION_MAX:
        return 'IR'
    return 'colour' if saturation > COLOUR_SATURATION_MIN else None


def frame_saturation(frame_bgr):
    return float(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[..., 1].mean())


def read_frames(video, start_frame, n_frames):
    """Yield up to n_frames BGR frames starting at start_frame (streamed)."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
    for _ in range(int(n_frames)):
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()
