"""Off-the-shelf MediaPipe Pose (BlazePose heavy) on the RSD validation set and SyRIP (CPU).

Same footing as the top-down models: for every GT instance the GT box is enlarged x1.25 (as MMPose's
GetBBoxCenterScale) and cropped; MediaPipe (static image mode, its own detector inside the crop) predicts 33
landmarks, of which 17 are mapped to the COCO keypoints; landmark visibility is used as keypoint score. No
detection -> all keypoints at the box centre with score 0. The predictions are written into a copy of another
model's prediction pickle (same instances), so that they are evaluated identically (compare_models.py).

Usage:
  python scripts/evaluation/mediapipe_eval.py --template-dir work_dirs/eval/supervised_only_darkpose32 \
      --template-name supervised_only_darkpose32 --out-dir work_dirs/eval/mediapipe_heavy
"""
import argparse
import os
import pickle
import sys

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.mediapipe_pose import predict  # noqa: E402

NAME = 'mediapipe_heavy'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--template-dir', '--template-name', '--out-dir'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.5) as pose:
        for split in ('val', 'syrip'):
            out = f'{args.out_dir}/{NAME}-{split}.pkl'
            if os.path.exists(out):
                raise FileExistsError(out)
            samples = pickle.load(open(f'{args.template_dir}/{args.template_name}-{split}.pkl', 'rb'))
            n_fail = 0
            for s in samples:
                kp, sc, ok = predict(pose, cv2.imread(s['img_path']), s['gt_instances']['bboxes'][0])
                n_fail += not ok
                s['pred_instances']['keypoints'] = kp[None].astype(np.float32)
                s['pred_instances']['keypoint_scores'] = sc[None].astype(np.float32)
                s['pred_instances']['keypoints_visible'] = sc[None].astype(np.float32)
                s['pred_instances']['bbox_scores'] = np.ones(1, np.float32)
            with open(out, 'wb') as f:
                pickle.dump(samples, f)
            print(f'{split}: {len(samples)} instances, no detection in {n_fail}', flush=True)
