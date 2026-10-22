"""Evaluate one checkpoint: RSD validation set and its subsets, and SyRIP (zero-shot).

GT boxes are used (top-down evaluation). The validation predictions are dumped once; the AP of each subset
(colour, IR, supine, prone, lateral) is computed from the predictions restricted to that subset (exact COCO
evaluation, nicu_pose.coco_eval). Writes <out-dir>/summary.csv and the prediction pickles
<out-dir>/<name>-val.pkl, <out-dir>/<name>-syrip.pkl, used by compare_models.py.

Usage:
  python scripts/evaluation/evaluate.py --config configs/student/darkpose32.py \
      --checkpoint 'work_dirs/student/darkpose32/best_CocoEval_AP_epoch_*.pth' \
      --name student_darkpose32 --out-dir work_dirs/eval/student_darkpose32
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
from nicu_pose.coco_eval import PerImageEval, load_predictions  # noqa: E402

DATA_ROOT = os.environ.get('DATA_ROOT', 'data')
VAL = f'{DATA_ROOT}/rsd/annotations/val.json'
SUBSETS = ('colour', 'ir', 'supine', 'prone', 'lateral')
SYRIP_ANN = f'{DATA_ROOT}/syrip/annotations/syrip_val.json'
SYRIP_IMG = f'{DATA_ROOT}/syrip/images/validate_infant/'


def run_test(config, checkpoint, work_dir, dump, ann, img_dir=None):
    """scripts/test.py in a fresh process (one MMEngine runner per process)."""
    ann = os.path.abspath(ann)
    opts = [f'test_dataloader.dataset.ann_file={ann}', f'test_evaluator.0.ann_file={ann}']
    if img_dir:
        opts.append(f'test_dataloader.dataset.data_prefix.img={os.path.abspath(img_dir)}/')
    metrics = f'{work_dir}/metrics.json'
    subprocess.run([sys.executable, f'{REPO}/scripts/test.py', config, checkpoint, '--work-dir', work_dir,
                    '--dump', dump, '--metrics-out', metrics, '--cfg-options', *opts], check=True)
    return json.load(open(metrics))['CocoEval/AP']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True, help='path or glob matching exactly one file')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--no-syrip', action='store_true')
    args = ap.parse_args()
    ckpt = glob.glob(args.checkpoint)
    assert len(ckpt) == 1, ckpt
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    val_pkl = f'{args.out_dir}/{args.name}-val.pkl'
    rows.append(dict(split='val', AP=run_test(args.config, ckpt[0], f'{args.out_dir}/test_val', val_pkl, VAL)))
    for s in SUBSETS:
        ann = f'{DATA_ROOT}/rsd/annotations/val_{s}.json'
        ids = {a['id'] for a in json.load(open(ann))['annotations']}
        rows.append(dict(split=s, AP=PerImageEval(load_predictions(val_pkl, ids), ann).full_ap))
    if not args.no_syrip:
        sy_pkl = f'{args.out_dir}/{args.name}-syrip.pkl'
        rows.append(dict(split='syrip', AP=run_test(args.config, ckpt[0], f'{args.out_dir}/test_syrip', sy_pkl,
                                                    SYRIP_ANN, SYRIP_IMG)))
    d = pd.DataFrame(rows).assign(name=args.name, checkpoint=os.path.basename(ckpt[0]))
    d.to_csv(f'{args.out_dir}/summary.csv', index=False)
    print(d.to_string(index=False))
