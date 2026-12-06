"""All spatial metrics of every evaluated model (Supplementary Tables S2-S7, S19) and per-model AP CIs (Figures 3a, 4b).

For every model in <eval-root> and every split: COCO AP, AP .5, AP .75, AR, and PCK@0.1/0.2/0.5 (normalised by the
larger side of the GT box; mean over keypoint types, as MMPose's PCKAccuracy). Ground truth from the annotation
files (SyRIP without eyes). Per-model 95 % percentile CI of the validation AP: exact image-level bootstrap of
nicu_pose.coco_eval (5,000 resamples, seed 0), i.e. the same resamples as the paired tests.
Outputs: <out>/full_metrics.csv, <out>/ap_ci.csv

Usage: python scripts/analysis/full_metrics.py --eval-root work_dirs/eval --out results/spatial
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from mmpose.evaluation.functional import keypoint_pck_accuracy

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.coco_eval import N_BOOT, SEED, PerImageEval, load_predictions  # noqa: E402

DATA_ROOT = os.environ.get('DATA_ROOT', 'data')
SPLITS = ['val', 'colour', 'ir', 'supine', 'prone', 'lateral', 'syrip']


def ann_file(split):
    if split == 'syrip':
        return f'{DATA_ROOT}/syrip/annotations/syrip_val.json'
    return f'{DATA_ROOT}/rsd/annotations/{"val" if split == "val" else "val_" + split}.json'


def metrics(preds, ann):
    pe = PerImageEval(preds, ann)
    coco = pe.coco_stats
    gt = {a['id']: a for a in json.load(open(ann))['annotations']}
    pred = np.stack([p['pred_instances']['keypoints'][0] for p in preds])
    g = np.stack([np.asarray(gt[p['raw_ann_info']['id']]['keypoints'], float).reshape(17, 3) for p in preds])
    box = np.array([max(gt[p['raw_ann_info']['id']]['bbox'][2:]) for p in preds])
    norm = np.stack([box, box], axis=1)
    pck = {f'PCK@{t}': keypoint_pck_accuracy(pred, g[:, :, :2], g[:, :, 2] > 0, t, norm)[1] for t in (0.1, 0.2, 0.5)}
    return pe, dict(AP=coco['AP'], AP50=coco['AP .5'], AP75=coco['AP .75'], AR=coco['AR'], **pck, n=len(preds))


def boot_ci(pe):
    n = len(pe.img_ids)
    rng = np.random.default_rng(SEED)
    b = np.array([pe.ap(rng.integers(0, n, size=n)) for _ in range(N_BOOT)])
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, cis = [], []
    for model in sorted(os.listdir(args.eval_root)):
        for split in SPLITS:
            pkl = f'{args.eval_root}/{model}/{model}-{"syrip" if split == "syrip" else "val"}.pkl'
            if not os.path.exists(pkl):
                continue
            ann = ann_file(split)
            ids = {a['id'] for a in json.load(open(ann))['annotations']}
            pe, m = metrics(load_predictions(pkl, ids), ann)
            rows.append(dict(model=model, split=split, **m))
            if split == 'val':
                lo, hi = boot_ci(pe)
                cis.append(dict(model=model, AP=pe.full_ap, ci_low=lo, ci_high=hi, n_images=len(pe.img_ids),
                                n_boot=N_BOOT, seed=SEED))
        print(model, flush=True)
    pd.DataFrame(rows).to_csv(f'{args.out}/full_metrics.csv', index=False)
    pd.DataFrame(cis).to_csv(f'{args.out}/ap_ci.csv', index=False)
