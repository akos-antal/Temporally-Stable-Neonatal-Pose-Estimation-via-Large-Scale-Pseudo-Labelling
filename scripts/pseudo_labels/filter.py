"""Filter raw pseudo-labels into the training file of the students.

Frame kept if mean keypoint confidence (eyes excluded) >= 0.40 and detection score >= 0.50; keypoints with
confidence >= 0.65 become labelled (v=2), the others unlabelled (v=0); frames with < 3 labelled keypoints dropped.
Categories are taken from the human annotation file (required for joint training).

Usage:
  python scripts/pseudo_labels/filter.py --raw data/pseudo_labels/teacher_darkpose32/raw.json \
      --gt data/rsd/annotations/train.json --out data/pseudo_labels/teacher_darkpose32/train.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.pseudo_labels import filter_pseudo_labels  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--gt', required=True, help='human annotation file whose categories are used')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(args.out)
    data = filter_pseudo_labels(json.load(open(args.raw)), json.load(open(args.gt))['categories'])
    with open(args.out, 'w') as f:
        json.dump(data, f)
    print(f"{len(data['images'])} frames, {len(data['annotations'])} annotations -> {args.out}")
