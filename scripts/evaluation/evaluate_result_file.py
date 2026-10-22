"""Evaluate a bottom-up model (e.g. OpenPose) from a COCO keypoint result file, on the same footing as all other models.

The result file (list of {image_id, category_id, keypoints [17 x 3], score}) is produced by the model on the full
frames (no boxes); its keypoints must be in COCO-17 order with image ids of the annotation files.
COCO metrics: xtcocotools COCOeval with the standard COCO sigmas, all detections of an image.
PCK@0.1/0.2/0.5: highest-scoring detection per image, normalised by the larger side of the GT box; keypoints the model
did not detect (missing images or zero coordinates) count as wrong. Also reported: fraction of annotated keypoints the
model detected (confidence > 0).

Usage: python scripts/evaluation/evaluate_result_file.py --results openpose_cmu.json --name openpose_cmu \
           --out results/spatial/openpose_cmu.csv
"""
import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from mmpose.evaluation.functional import keypoint_pck_accuracy
from xtcocotools.coco import COCO
from xtcocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.coco_eval import SIGMAS  # noqa: E402

DATA_ROOT = os.environ.get('DATA_ROOT', 'data')
SPLITS = ['val', 'colour', 'ir', 'supine', 'prone', 'lateral']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('--results', '--name', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    R = json.load(open(args.results))
    best = {}
    for r in R:
        if r['image_id'] not in best or r['score'] > best[r['image_id']]['score']:
            best[r['image_id']] = r
    rows = []
    for split in SPLITS:
        ann = f'{DATA_ROOT}/rsd/annotations/{"val" if split == "val" else "val_" + split}.json'
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO(ann)
            ids = set(gt.getImgIds())
            ev = COCOeval(gt, gt.loadRes([r for r in R if r['image_id'] in ids]), 'keypoints', SIGMAS, use_area=True)
            ev.params.useSegm = None
            ev.evaluate(); ev.accumulate(); ev.summarize()
        anns = gt.loadAnns(gt.getAnnIds())
        P, G, M, N, det = [], [], [], [], []
        for a in anns:
            p = np.array(best[a['image_id']]['keypoints'], float).reshape(17, 3) if a['image_id'] in best \
                else np.zeros((17, 3))
            g = np.array(a['keypoints'], float).reshape(17, 3)
            P.append(p[:, :2]); G.append(g[:, :2]); M.append(g[:, 2] > 0); N.append(max(a['bbox'][2:]))
            det.append((p[g[:, 2] > 0, 2] > 0).mean())
        P, G, M, N = map(np.array, (P, G, M, N))
        norm = np.stack([N, N], axis=1)
        pck = {f'PCK@{t}': keypoint_pck_accuracy(P, G, M, t, norm)[1] for t in (0.1, 0.2, 0.5)}
        rows.append(dict(model=args.name, split=split, AP=ev.stats[0], AP50=ev.stats[1], AP75=ev.stats[2],
                         AR=ev.stats[5], **pck, n=len(anns), detected_frac=float(np.mean(det))))
    D = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    D.to_csv(args.out, index=False)
    print(D.round(3).to_string(index=False))
