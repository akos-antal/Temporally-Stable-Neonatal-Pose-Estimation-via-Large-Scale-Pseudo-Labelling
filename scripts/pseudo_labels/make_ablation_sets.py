"""Pseudo-label sets for the pipeline ablations (configs/ablations/).

- subset_010 / subset_025 / subset_050: 10 / 25 / 50 % of the filtered pseudo-labels, sampled within each
  subject x hour-of-day stratum (seed 0)
- conf_070: frame-level mean-confidence threshold 0.70 instead of 0.40 (other filter steps unchanged)
- nofilter: no confidence filtering (every detected frame, all non-eye keypoints labelled)

Usage:
  python scripts/pseudo_labels/make_ablation_sets.py --raw data/pseudo_labels/teacher_darkpose32/raw.json \
      --filtered data/pseudo_labels/teacher_darkpose32/train.json --gt data/rsd/annotations/train.json \
      --metadata data/lssd/frames_metadata.json --out-dir data/pseudo_labels/teacher_darkpose32/ablations
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.pseudo_labels import filter_pseudo_labels, unfiltered_pseudo_labels  # noqa: E402


def stratified_subset(base, frac, meta, seed=0):
    imgs = pd.DataFrame(base['images']).merge(meta, on='file_name', how='left')
    assert imgs.subject.notna().all(), 'frames without metadata'
    rng = np.random.default_rng(seed)
    keep = set()
    for _, g in imgs.groupby(['subject', 'hour']):
        n = int(round(frac * len(g)))
        keep.update(g.id.to_numpy()[rng.permutation(len(g))[:n]])
    return dict(categories=base['categories'], images=[i for i in base['images'] if i['id'] in keep],
                annotations=[a for a in base['annotations'] if a['image_id'] in keep])


def save(data, path):
    if os.path.exists(path):
        raise FileExistsError(path)
    with open(path, 'w') as f:
        json.dump(data, f)
    print(f"{os.path.basename(path)}: {len(data['images'])} frames, {len(data['annotations'])} annotations")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--raw', '--filtered', '--gt', '--metadata', '--out-dir'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    base = json.load(open(args.filtered))
    meta = pd.DataFrame([dict(file_name=os.path.basename(m.get('file_name') or m['frame_filepath']),
                              subject=m['subject'], hour=m['hour']) for m in json.load(open(args.metadata))])
    for frac in (0.10, 0.25, 0.50):
        save(stratified_subset(base, frac, meta), f'{args.out_dir}/subset_{int(frac * 100):03d}.json')
    raw = json.load(open(args.raw))
    categories = json.load(open(args.gt))['categories']
    check = filter_pseudo_labels(raw, categories)
    assert check['annotations'] == base['annotations'] and check['images'] == base['images'], \
        '--filtered is not the filter output of --raw'
    save(filter_pseudo_labels(raw, categories, min_mean=0.70), f'{args.out_dir}/conf_070.json')
    save(unfiltered_pseudo_labels(raw, categories), f'{args.out_dir}/nofilter.json')
