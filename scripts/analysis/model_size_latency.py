"""Parameter count and per-frame latency (YOLOX detection + top-down pose) of each architecture.

Latency: 50 warm-up + 200 timed frames of random 1920x1080 images (fixed seed 42) on one device; the detector's
best infant box is used if present, otherwise a fixed central box; CUDA is synchronised around each stage.
Latency depends only on the architecture, not on the trained weights.

Usage: python scripts/analysis/model_size_latency.py --detector checkpoints/detector/yolox_s_infant.onnx \
           --checkpoint-pattern 'work_dirs/student/{arch}/best_CocoEval_AP_epoch_*.pth' --out results/model_size_latency.csv
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from mmengine.config import Config
from mmpose.apis import inference_topdown, init_model
from mmpose.registry import MODELS
from mmpose.structures import merge_data_samples
from mmpose.utils import register_all_modules

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.detector import InfantDetector  # noqa: E402
from nicu_pose.inference import resolve_checkpoint  # noqa: E402

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
N_WARMUP, N_MEASURE, FRAME_H, FRAME_W = 50, 200, 1080, 1920


def sync(device):
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def n_params(config):
    cfg = Config.fromfile(config)
    cfg.model.backbone.init_cfg = None
    return sum(p.numel() for p in MODELS.build(cfg.model).parameters()) / 1e6, 'x'.join(map(str, cfg.codec.input_size))


def latency(config, checkpoint, detector, device):
    pose = init_model(config, checkpoint, device=device)
    rng = np.random.default_rng(42)
    frames = [rng.integers(0, 256, (FRAME_H, FRAME_W, 3), dtype=np.uint8) for _ in range(N_WARMUP + N_MEASURE)]
    fixed = np.array([[FRAME_W // 3, FRAME_H // 4, 2 * FRAME_W // 3, 3 * FRAME_H // 4]])
    det_ms, pose_ms, total_ms = [], [], []
    for i, frame in enumerate(frames):
        sync(device)
        t0 = time.perf_counter()
        dets = detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        sync(device)
        t1 = time.perf_counter()
        if dets and dets[0]['class_id'] == 0:
            x, y, w, h = dets[0]['bbox']
            bbox = np.array([[x, y, x + w, y + h]])
        else:
            bbox = fixed
        sync(device)
        t2 = time.perf_counter()
        merge_data_samples(inference_topdown(pose, frame, bbox))
        sync(device)
        t3 = time.perf_counter()
        if i >= N_WARMUP:
            det_ms.append((t1 - t0) * 1000)
            pose_ms.append((t3 - t2) * 1000)
            total_ms.append((t3 - t0) * 1000)
    return dict(detection_mean_ms=np.mean(det_ms), pose_mean_ms=np.mean(pose_ms), pose_std_ms=np.std(pose_ms),
                pose_median_ms=np.median(pose_ms), total_mean_ms=np.mean(total_ms), total_fps=1000 / np.mean(total_ms))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--detector', required=True)
    ap.add_argument('--checkpoint-pattern', required=True, help="with '{arch}' placeholder")
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    register_all_modules()
    detector = InfantDetector(args.detector, use_cuda=args.device.startswith('cuda'))
    rows = []
    for a in ARCHS:
        config = f'configs/student/{a}.py'
        params, size = n_params(config)
        rows.append(dict(arch=a, params_M=params, input_size=size, device=args.device, n_warmup=N_WARMUP,
                         n_measure=N_MEASURE, **latency(config, resolve_checkpoint(args.checkpoint_pattern.format(arch=a)),
                                                        detector, args.device)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
