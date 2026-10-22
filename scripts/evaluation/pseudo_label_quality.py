"""Pseudo-label quality and error propagation, measured on the human-annotated RSD validation set (CPU).

Uses the validation predictions (GT boxes) of the teacher (= supervised-only DarkPose-32), the students and
their supervised-only controls (evaluate.py pickles). Eyes are excluded throughout (not labelled).
A  keypoint calibration: fraction of correct keypoints (per-keypoint OKS >= 0.5) per teacher confidence bin, and
   for keypoints above / below the 0.65 labelling threshold
B  instance calibration: mean confidence vs instance OKS; OKS of instances kept / dropped by the frame filter
C  the pseudo-label filter applied to the teacher's validation predictions: coverage and precision by posture
D  left/right swap rates per joint pair, for every model
E  propagation: correlation of each model's normalised keypoint errors with the teacher's, and
   P(model swaps | teacher swaps) vs P(model swaps | teacher does not swap)
Outputs: <out>/A_keypoint_calibration.csv, A_keypoint_threshold_065.csv, B_instance_calibration.csv,
         C_filter_precision_by_posture.csv, D_swap_rates.csv, E_error_propagation.csv

Usage: python scripts/evaluation/pseudo_label_quality.py --eval-root work_dirs/eval --out results/pseudo_label_quality
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA_ROOT = os.environ.get('DATA_ROOT', 'data')
ANN = f'{DATA_ROOT}/rsd/annotations'
SIGMAS = np.array([0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
                   0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089])
NAMES = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
         'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
EYES = [1, 2]
LR_PAIRS = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
TEACHER = 'supervised_only_darkpose32'
KP_THRESHOLD, MEAN_THRESHOLD, MIN_KPS = 0.65, 0.40, 3   # the pseudo-label filter


def posture_map():
    return {img['file_name']: p for p in ('supine', 'prone', 'lateral')
            for img in json.load(open(f'{ANN}/val_{p}.json'))['images']}


def load(path):
    """-> {GT annotation id: predicted keypoints (17,2), scores (17,), GT keypoints (17,2), visibility, area, file}"""
    out = {}
    for s in pickle.load(open(path, 'rb')):
        ann = s['raw_ann_info']
        g = np.asarray(ann['keypoints'], float).reshape(17, 3)
        out[ann['id']] = dict(pk=np.asarray(s['pred_instances']['keypoints'][0], float),
                              ps=np.asarray(s['pred_instances']['keypoint_scores'][0], float),
                              gk=g[:, :2], gv=g[:, 2], area=float(ann['area']), file=os.path.basename(s['img_path']))
    return out


def per_kp_oks(r):
    d2 = ((r['pk'] - r['gk']) ** 2).sum(1)
    return np.exp(-d2 / ((2 * SIGMAS) ** 2) / (r['area'] + np.spacing(1)) / 2)


def norm_err(r):
    return np.linalg.norm(r['pk'] - r['gk'], axis=1) / np.sqrt(r['area'])


def instance_oks(r):
    v = r['gv'] > 0
    return float(per_kp_oks(r)[v].mean()) if v.any() else np.nan


def swaps(r, margin=0.05):
    """Per L/R pair: True if the crossed assignment fits the GT better (both GT visible, non-trivial error)."""
    res = {}
    for l, rr in LR_PAIRS:
        if r['gv'][l] > 0 and r['gv'][rr] > 0:
            straight = np.linalg.norm(r['pk'][l] - r['gk'][l]) + np.linalg.norm(r['pk'][rr] - r['gk'][rr])
            crossed = np.linalg.norm(r['pk'][l] - r['gk'][rr]) + np.linalg.norm(r['pk'][rr] - r['gk'][l])
            res[NAMES[l][2:]] = bool(crossed < straight and straight / 2 / np.sqrt(r['area']) > margin)
    return res


def main(eval_root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    post = posture_map()
    models = [TEACHER] + [f'{r}_{a}' for a in ARCHS for r in ('supervised_only', 'student') if f'{r}_{a}' != TEACHER]
    D = {m: load(f'{eval_root}/{m}/{m}-val.pkl') for m in models}
    val_ids = {a['id'] for a in json.load(open(f'{ANN}/val.json'))['annotations']}
    ids = sorted(set.intersection(*[set(d) for d in D.values()]) & val_ids)
    print(f'{len(ids)} GT instances')

    kp_rows, inst_rows = [], []
    for i in ids:
        r = D[TEACHER][i]
        ks = per_kp_oks(r)
        for k in range(17):
            if r['gv'][k] > 0 and k not in EYES:
                kp_rows.append(dict(ann_id=i, kp=NAMES[k], conf=r['ps'][k], oks_k=ks[k], correct=ks[k] >= 0.5,
                                    posture=post.get(r['file'], 'unknown')))
        mean_conf = float(np.delete(r['ps'], EYES).mean())
        kept = mean_conf >= MEAN_THRESHOLD and int((r['ps'] >= KP_THRESHOLD).sum()) >= MIN_KPS
        inst_rows.append(dict(ann_id=i, posture=post.get(r['file'], 'unknown'), mean_conf=mean_conf,
                              oks=instance_oks(r), kept_by_filter=kept))
    kp, inst = pd.DataFrame(kp_rows), pd.DataFrame(inst_rows)
    kp['conf_bin'] = pd.cut(kp.conf, [0, .2, .4, .65, .8, 1.01], right=False)
    kp.groupby('conf_bin').agg(n=('correct', 'size'), frac_correct=('correct', 'mean'),
                               mean_oks_k=('oks_k', 'mean')).reset_index().to_csv(f'{out_dir}/A_keypoint_calibration.csv', index=False)
    kp.assign(retained=kp.conf >= KP_THRESHOLD).groupby('retained').agg(
        n=('correct', 'size'), frac_correct=('correct', 'mean')).reset_index().to_csv(
        f'{out_dir}/A_keypoint_threshold_065.csv', index=False)
    pd.DataFrame([dict(spearman_conf_oks=spearmanr(inst.mean_conf, inst.oks, nan_policy='omit').correlation,
                       oks_kept=inst[inst.kept_by_filter].oks.mean(), oks_dropped=inst[~inst.kept_by_filter].oks.mean(),
                       frac_kept=inst.kept_by_filter.mean())]).to_csv(f'{out_dir}/B_instance_calibration.csv', index=False)
    kpc = kp.merge(inst[['ann_id', 'kept_by_filter']], on='ann_id')
    kpc['label_kept'] = kpc.kept_by_filter & (kpc.conf >= KP_THRESHOLD)
    kpc.groupby('posture').apply(lambda g: pd.Series(dict(
        n_gt_kps=len(g), coverage=g.label_kept.mean(), precision_kept=g[g.label_kept].correct.mean(),
        accuracy_all=g.correct.mean(), mean_oks_k_kept=g[g.label_kept].oks_k.mean()))).reset_index().to_csv(
        f'{out_dir}/C_filter_precision_by_posture.csv', index=False)

    sw = {m: {i: swaps(D[m][i]) for i in ids} for m in D}
    rows = []
    for m in D:
        flat = [v for i in ids for v in sw[m][i].values()]
        rows.append(dict(model=m, swap_rate=np.mean(flat), n_pairs=len(flat),
                         **{f'swap_{p}': np.mean([sw[m][i][p] for i in ids if p in sw[m][i]])
                            for p in ['shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle']}))
    pd.DataFrame(rows).to_csv(f'{out_dir}/D_swap_rates.csv', index=False)

    def errs(m):
        return np.array([norm_err(D[m][i])[k] for i in ids for k in range(17)
                         if D[m][i]['gv'][k] > 0 and k not in EYES])
    te = errs(TEACHER)
    t_sw = [(i, p) for i in ids for p in sw[TEACHER][i]]
    rows = []
    for a in ARCHS:
        for regime in ('supervised_only', 'student'):
            m = f'{regime}_{a}'
            both = [sw[m][i][p] for i, p in t_sw if sw[TEACHER][i][p]]
            neither = [sw[m][i][p] for i, p in t_sw if not sw[TEACHER][i][p]]
            rows.append(dict(arch=a, regime=regime, spearman_err_vs_teacher=spearmanr(te, errs(m)).correlation,
                             p_swap_given_teacher_swap=np.mean(both) if both else np.nan,
                             p_swap_given_no_teacher_swap=np.mean(neither), n_teacher_swaps=len(both)))
    pd.DataFrame(rows).to_csv(f'{out_dir}/E_error_propagation.csv', index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    main(args.eval_root, args.out)
