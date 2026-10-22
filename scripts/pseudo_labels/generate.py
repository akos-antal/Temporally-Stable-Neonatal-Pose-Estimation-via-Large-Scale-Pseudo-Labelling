"""Generate raw pseudo-labels on the unlabelled LSSD frames with a teacher model.

For every frame (in the order of the metadata file): YOLOX infant detection (best infant box among the three
highest-scoring detections), then top-down pose estimation with the teacher inside that box (no box padding
here; the pose pipeline itself enlarges the box by 1.25). The raw output keeps every keypoint with its
confidence as the third value; frames without an infant detection are listed in 'images' without an
annotation. Filtering is a separate step (filter.py).

Usage:
  python scripts/pseudo_labels/generate.py \
      --teacher-config configs/supervised_only/darkpose32.py \
      --teacher-checkpoint work_dirs/supervised_only/darkpose32/best_CocoEval_AP_epoch_*.pth \
      --detector checkpoints/detector/yolox_s_infant.onnx \
      --frames-dir data/lssd/frames --metadata data/lssd/frames_metadata.json \
      --out data/pseudo_labels/teacher_darkpose32/raw.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from mmpose.apis import inference_topdown, init_model
from mmpose.structures import merge_data_samples
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.detector import InfantDetector  # noqa: E402

KEYPOINT_NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
                  'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
                  'right_knee', 'left_ankle', 'right_ankle']
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]
EYES = (1, 2)  # not annotated in the human labels; excluded from the mean confidence


def frame_names(metadata_path):
    """Frame file names in metadata order. Entries: {'file_name' | 'frame_filepath', 'subject', 'hour', ...}."""
    meta = json.load(open(metadata_path))
    return [os.path.basename(m.get('file_name') or m['frame_filepath']) for m in meta]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher-config', required=True)
    ap.add_argument('--teacher-checkpoint', required=True, help='path or glob matching exactly one file')
    ap.add_argument('--detector', required=True, help='YOLOX ONNX file')
    ap.add_argument('--frames-dir', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-annotations', type=int, default=66000, help='stop after this many annotated frames')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(args.out)
    ckpt = glob.glob(args.teacher_checkpoint)
    assert len(ckpt) == 1, ckpt
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    detector = InfantDetector(args.detector)
    teacher = init_model(args.teacher_config, ckpt[0], device=args.device)
    not_eye = np.array([k not in EYES for k in range(17)])

    images, annotations = [], []
    n_no_det = 0
    for name in tqdm(frame_names(args.metadata)):
        if len(annotations) >= args.max_annotations:
            break
        path = os.path.join(args.frames_dir, name)
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue
        h_img, w_img = img_bgr.shape[:2]
        image_id = len(images) + 1
        images.append(dict(id=image_id, file_name=name, width=w_img, height=h_img))
        det = detector.best_infant(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), top_k=3)
        if det is None:
            n_no_det += 1
            continue
        x1, y1, w, h = det['bbox']
        res = merge_data_samples(inference_topdown(teacher, path, np.array([[x1, y1, x1 + w, y1 + h]])))
        kp = res.pred_instances.keypoints[0]
        sc = res.pred_instances.keypoint_scores[0]
        annotations.append(dict(
            id=len(annotations) + 1, image_id=image_id, category_id=1,
            keypoints=[float(v) for (x, y), s in zip(kp, sc) for v in (x, y, s)],
            num_keypoints=int((np.array(sc) > 0.3).sum()),
            bbox=[x1, y1, w, h], area=float(w * h), iscrowd=0,
            score=float(sc[not_eye].mean()),          # mean keypoint confidence, eyes excluded
            det_score=float(det['score'])))
    out = dict(info=dict(description='Raw pseudo-labels (teacher keypoint confidence as third value)'),
               categories=[dict(id=1, name='infant', supercategory='person', keypoints=KEYPOINT_NAMES,
                                num_keypoints=17, skeleton=[list(s) for s in SKELETON])],
               images=images, annotations=annotations)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'{len(annotations)} annotated frames, {n_no_det} frames without infant detection -> {args.out}')


if __name__ == '__main__':
    main()
