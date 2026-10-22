"""All spatial results: AP of every evaluated model and the paired image-level bootstrap comparisons (CPU).

Reads the prediction pickles written by evaluate.py / mediapipe_eval.py: <eval-root>/<name>/<name>-val.pkl and
<name>-syrip.pkl. Model names (= evaluate.py --name):
  supervised_only_<arch>, student_<arch>                       (arch: darkpose32, darkpose48, hrnet_w32, hrnet_w48,
                                                               vitpose_base, vitpose_large)
  supervised_only_<arch>_seed1, student_<arch>_seed1           (darkpose32, darkpose48; second training run)
  teacher_darkpose48_<arch>, teacher_vitpose_large_<arch>      (darkpose32, vitpose_base; teacher ablation)
  ablation_<arch>_<variant>                                    (darkpose32, vitpose_base; configs/ablations)
  agma_<arch>, jahn2025_vitpose_large_split<1-5>, mediapipe_heavy   (off-the-shelf)
Missing models are skipped with a message. Bootstrap: 5,000 resamples, seed 0, for every comparison.
Outputs (results/spatial/): ap.csv, student_vs_supervised.csv, seed1.csv, teacher_ablation.csv, ablations.csv,
model_comparisons.csv, mediapipe.csv

Usage: python scripts/evaluation/compare_models.py --eval-root work_dirs/eval --out results/spatial
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.coco_eval import N_BOOT, SEED, PerImageEval, load_predictions, paired_bootstrap  # noqa: E402

DATA_ROOT = os.environ.get('DATA_ROOT', 'data')
SPLITS = ['val', 'colour', 'ir', 'supine', 'prone', 'lateral', 'syrip']
ANN = {s: f'{DATA_ROOT}/rsd/annotations/{"val" if s == "val" else "val_" + s}.json' for s in SPLITS[:-1]}
ANN['syrip'] = f'{DATA_ROOT}/syrip/annotations/syrip_val.json'
ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
VARIANTS = ['subset_010', 'subset_025', 'subset_050', 'conf_070', 'nofilter', 'gtx1', 'gtx5']
COLS = ['n_images', 'AP_A', 'AP_B', 'diff', 'A_CI_lo', 'A_CI_hi', 'B_CI_lo', 'B_CI_hi', 'diff_CI_lo', 'diff_CI_hi',
        'p_value']


class Evals:

    def __init__(self, root):
        self.root, self.cache = root, {}

    def pkl(self, model, split):
        return f'{self.root}/{model}/{model}-{"syrip" if split == "syrip" else "val"}.pkl'

    def has(self, *models, split='val'):
        missing = [m for m in models if not os.path.exists(self.pkl(m, split))]
        if missing:
            print(f'skipped (missing predictions): {", ".join(missing)} [{split}]')
        return not missing

    def __call__(self, model, split, ann=None):
        ann = ann or ANN[split]
        key = (model, split, ann)
        if key not in self.cache:
            ids = {a['id'] for a in json.load(open(ann))['annotations']}
            self.cache[key] = PerImageEval(load_predictions(self.pkl(model, split), ids), ann)
        return self.cache[key]


def pair(E, a, b, split, **extra):
    return dict(extra, split=split, A=a, B=b, **paired_bootstrap(E(a, split), E(b, split), N_BOOT, SEED))


def save(rows, path):
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f'{path}: {len(rows)} rows', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    E = Evals(args.eval_root)

    models = sorted(d for d in os.listdir(args.eval_root) if os.path.exists(E.pkl(d, 'val')))
    save([dict(model=m, split=s, AP=E(m, s).full_ap) for m in models for s in SPLITS
          if os.path.exists(E.pkl(m, s))], f'{args.out}/ap.csv')

    rows = []  # main comparison: student vs supervised-only (P1, S1, SyRIP)
    for a in ARCHS:
        for s in SPLITS:
            if E.has(f'student_{a}', f'supervised_only_{a}', split=s):
                rows.append(pair(E, f'student_{a}', f'supervised_only_{a}', s, arch=a))
    save(rows, f'{args.out}/student_vs_supervised.csv')

    rows = []  # second training run
    for a in ('darkpose32', 'darkpose48'):
        for s in SPLITS:
            if E.has(f'student_{a}_seed1', f'supervised_only_{a}_seed1', split=s):
                rows.append(pair(E, f'student_{a}_seed1', f'supervised_only_{a}_seed1', s, arch=a))
    save(rows, f'{args.out}/seed1.csv')

    rows = []  # teacher ablation
    for a in ('darkpose32', 'vitpose_base'):
        for s in SPLITS:
            for t in ('darkpose48', 'vitpose_large'):
                for ref in (f'student_{a}', f'supervised_only_{a}'):
                    if E.has(f'teacher_{t}_{a}', ref, split=s):
                        rows.append(pair(E, f'teacher_{t}_{a}', ref, s, arch=a, teacher=t))
    save(rows, f'{args.out}/teacher_ablation.csv')

    rows = []  # pipeline ablations
    for a in ('darkpose32', 'vitpose_base'):
        for v in VARIANTS:
            for s in ('val', 'supine', 'prone', 'lateral', 'syrip'):
                for ref in (f'student_{a}', f'supervised_only_{a}'):
                    if E.has(f'ablation_{a}_{v}', ref, split=s):
                        rows.append(pair(E, f'ablation_{a}_{v}', ref, s, arch=a, variant=v))
    save(rows, f'{args.out}/ablations.csv')

    rows = []  # model choice: DarkPose-32 minus the other architecture
    for o in ARCHS[1:]:
        for s in ('val', 'colour', 'ir', 'supine', 'prone', 'lateral'):
            if E.has('student_darkpose32', f'student_{o}', split=s):
                rows.append(pair(E, 'student_darkpose32', f'student_{o}', s, regime='student'))
    for o in ('darkpose48', 'hrnet_w48', 'hrnet_w32'):
        if E.has('supervised_only_darkpose32', f'supervised_only_{o}'):
            rows.append(pair(E, 'supervised_only_darkpose32', f'supervised_only_{o}', 'val', regime='supervised_only'))
    save(rows, f'{args.out}/model_comparisons.csv')

    rows = []  # MediaPipe: all instances, and only the instances MediaPipe detected
    mp = 'mediapipe_heavy'
    if E.has(mp, 'supervised_only_darkpose32', 'student_darkpose32'):
        for s in SPLITS:
            a = pair(E, 'supervised_only_darkpose32', mp, s)
            b = pair(E, 'student_darkpose32', mp, s)
            ids = {a_['id'] for a_ in json.load(open(ANN[s]))['annotations']}
            preds = load_predictions(E.pkl(mp, s), ids)
            det = {p['raw_ann_info']['id'] for p in preds if p['pred_instances']['keypoint_scores'].max() > 0}
            g = json.load(open(ANN[s]))
            g['annotations'] = [x for x in g['annotations'] if x['id'] in det]
            g['images'] = [i for i in g['images'] if i['id'] in {x['image_id'] for x in g['annotations']}]
            det_ann = f'{args.out}/.mediapipe_detected_{s}.json'
            json.dump(g, open(det_ann, 'w'))
            rows.append(dict(split=s, mediapipe=a['AP_B'], supervised_only_darkpose32=a['AP_A'], diff_sup=a['diff'],
                             p_sup=a['p_value'], student_darkpose32=b['AP_A'], diff_student=b['diff'],
                             p_student=b['p_value'], detected_frac=len(det) / len(preds),
                             mediapipe_AP_detected_only=E(mp, s, det_ann).full_ap,
                             supervised_only_darkpose32_AP_detected_only=E('supervised_only_darkpose32', s, det_ann).full_ap))
            os.remove(det_ann)
    save(rows, f'{args.out}/mediapipe.csv')
