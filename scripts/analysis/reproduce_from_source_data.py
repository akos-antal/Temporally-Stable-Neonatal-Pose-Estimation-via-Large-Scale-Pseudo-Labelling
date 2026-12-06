"""Recompute every value of the figures and tables of the paper from the Source Data (supplementary file).

Reads only the Source Data CSV files (one per sheet of Source_Data.xlsx) and, of these, only the columns listed in USED;
needs only numpy, scipy, pandas and statsmodels. The methods are those described in the Source Data README:
COCO keypoint AP from per-instance score and OKS, PCK from the per-joint errors, paired image-level bootstrap of AP
differences, per-clip temporal comparisons (bootstrap over clips, Wilcoxon signed-rank tests), the cross-infant
analysis, interpolation sensitivity, per-joint velocity and swaps, and the Holm / Benjamini-Hochberg corrections.

Outputs (<out>/): metrics.csv (AP, AP50, AP75, AR, PCK per model and split: Supplementary Tables S2-S7, S19),
ap_ci.csv (per-model AP with 95 % CI: Figures 3a, 4b), pairs.csv (paired AP comparisons: Table 3, Supplementary
Tables S8, S9, S15, S17, S18), temporal.csv (per-clip comparisons: Table 3, Supplementary Tables S9, S10, S13, S15,
S17, S18), cross_infant.csv (S12), interpolation.csv (S11), joints_swaps.csv and swap_effect.csv (S14),
figure_3.csv, figure_4.csv. At the end, the recomputed figure values are compared with the Figure sheets of the
Source Data.
Not reproducible from the Source Data: Supplementary Table S1 (inter-rater annotations), Supplementary Table S16
(needs keypoint coordinates) and the OpenPose rows of Supplementary Tables S2-S4.

Usage: python scripts/analysis/reproduce_from_source_data.py --source-data SOURCE_DATA_DIR --out results/source_data
       (CPU, about 20-40 min)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

SRC, RES = 'source_data', 'results/source_data'   # set from the command line
ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
NAME = {'darkpose32': 'DarkPose-32', 'darkpose48': 'DarkPose-48', 'hrnet_w32': 'HRNet-W32', 'hrnet_w48': 'HRNet-W48',
        'vitpose_base': 'ViTPose-B', 'vitpose_large': 'ViTPose-L'}
JOINTS = ['nose', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist', 'l_hip',
          'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
SUBSETS = {'colour': 'lighting', 'ir': 'lighting', 'supine': 'posture', 'prone': 'posture', 'lateral': 'posture'}
VARIANTS = ['subset_010', 'subset_025', 'subset_050', 'conf_070', 'nofilter', 'gtx1', 'gtx5']
CONDITIONS = [('closed_incubator', 'quiet_sleep', ('IR',)), ('closed_incubator', 'quiet_sleep', ('colour',)),
              ('closed_incubator', 'active_sleep', ('IR',)), ('closed_incubator', 'active_sleep', ('colour',)),
              ('open_incubator', 'quiet_sleep', ('colour',)), ('open_incubator', 'active_sleep', ('colour',))]
INFANT_ORDER = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'K', 'I', 'J']   # resampling order of the cross-infant bootstrap
N_BOOT_AP, SEED_AP = 5000, 0
N_BOOT_CLIP, SEED_CLIP = 10000, 20261006

# ------------------------------------------------------------------------------------------- Source Data access
USED = {
    'Spatial_per_instance': ['model', 'dataset', 'instance', 'lighting', 'posture', 'score', 'oks'] +
                            [f'err_{j}' for j in JOINTS],
    'Temporal_sleep_clips': ['model', 'clip_id', 'setting', 'state', 'lighting', 'MPJVE', 'MPJAE', 'SNR'],
    'Temporal_cross_infant': ['model', 'clip_id', 'infant', 'det_rate', 'MPJVE', 'SNR'],
    'Temporal_interpolation': ['architecture', 'clip_id', 'setting', 'state', 'lighting', 'conf_frac_supervised_only',
                               'conf_frac_student', 'common_support_frac', 'MPJVE_common_supervised_only',
                               'MPJVE_common_student'],
    'Temporal_joints_swaps': ['model', 'clip_id', 'setting', 'state', 'lighting'] +
                             [f'{v}_{j}' for v in ('mean_vel', 'median_vel') for j in JOINTS] +
                             ['swap_events', 'swap_share_of_velocity', 'MPJVE', 'MPJVE_no_swap'],
    # figure sheets: labels and annotations (error-bar type, significance asterisk) are part of the plotted content
    'Figure_3': ['panel', 'group', 'architecture', 'model', 'subset', 'value', 'error_low', 'error_high', 'error_bar',
                 'p_adjusted', 'significant'],
    'Figure_4': ['panel', 'architecture', 'analysis', 'pseudo_labels_pct', 'model', 'value', 'error_low', 'error_high',
                 'error_bar', 'p_adjusted', 'significant'],
}


def load(sheet):
    return pd.read_csv(f'{SRC}/{sheet}.csv', usecols=USED[sheet])


# --------------------------------------------------------------------------------------------- spatial methods
THR = np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True)    # OKS thresholds (COCO)
RTH = np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True)    # recall thresholds (COCO)


def ap_rows(S, O, thr=THR):
    """COCO keypoint AP for each row of S, O (instances x score / OKS; NaN score = no prediction, a missed instance).
    One ground truth and at most one prediction per instance. Predictions are sorted by descending score (stable:
    ties keep the row order); precision is the interpolated precision at the 101 recall thresholds."""
    B, n = S.shape
    key = np.where(np.isnan(S), -np.inf, S)
    order = np.argsort(-key, axis=1, kind='stable')
    key = np.take_along_axis(key, order, 1)
    oks = np.take_along_axis(np.nan_to_num(O, nan=-1.0), order, 1)
    real = np.isfinite(key)
    nd = real.sum(1)
    kmin = np.searchsorted(np.arange(n + 1) / n, RTH, side='left')   # first true-positive count with recall >= r
    total = np.zeros(B)
    for t in thr:
        hit = (oks >= t) & real
        tp = np.cumsum(hit, 1)
        fp = np.cumsum(~hit & real, 1)
        pr = tp / (fp + tp + np.spacing(1))
        pr = np.maximum.accumulate(pr[:, ::-1], 1)[:, ::-1]
        pos = np.full((B, n + 1), n)                                     # position of the k-th true positive
        pos[:, 0] = 0
        r_, c_ = np.nonzero(hit)
        pos[r_, tp[r_, c_]] = c_
        P = pos[:, kmin]
        q = np.where(P < nd[:, None], np.take_along_axis(pr, np.minimum(P, n - 1), 1), 0.0)
        total += q.mean(1)
    return total / len(thr)


def spatial_metrics(g):
    s, o = g.score.to_numpy(float), g.oks.to_numpy(float)
    oo = np.nan_to_num(o, nan=-1.0)
    m = dict(AP=ap_rows(s[None], o[None])[0], AP50=ap_rows(s[None], o[None], [0.5])[0],
             AP75=ap_rows(s[None], o[None], [0.75])[0], AR=float(np.mean([(oo >= t).mean() for t in THR])))
    E = g[[f'err_{j}' for j in JOINTS]].to_numpy(float)
    for t in (0.1, 0.2, 0.5):
        acc = [(e[~np.isnan(e)] < t).mean() for e in E.T if (~np.isnan(e)).any()]
        m[f'PCK@{t}'] = float(np.mean(acc)) if acc else 0.0
    m['detected_frac'] = float((~np.isnan(s)).mean())
    return m


class Spatial:
    def __init__(self):
        D = load('Spatial_per_instance').sort_values(['model', 'dataset', 'instance'])
        self.D = {k: g.reset_index(drop=True) for k, g in D.groupby(['model', 'dataset'])}

    def get(self, model, split):
        g = self.D[(model, 'syrip' if split == 'syrip' else 'nicu_val')]
        return g if split in ('val', 'syrip') else g[g[SUBSETS[split]] == split].reset_index(drop=True)

    def boot(self, model, split, seed=SEED_AP):
        g = self.get(model, split)
        idx = np.random.default_rng(seed).integers(0, len(g), size=(N_BOOT_AP, len(g)))
        return g, idx

    def ap_ci(self, model, split='val'):
        g, idx = self.boot(model, split)
        b = ap_rows(g.score.to_numpy()[idx], g.oks.to_numpy()[idx])
        return dict(AP=ap_rows(g.score.to_numpy()[None], g.oks.to_numpy()[None])[0],
                    ci_low=np.nanpercentile(b, 2.5), ci_high=np.nanpercentile(b, 97.5))

    def paired(self, A, B, split):
        a, idx = self.boot(A, split)
        b = self.get(B, split)
        assert (a.instance.to_numpy() == b.instance.to_numpy()).all()
        ap = lambda g, i: ap_rows(g.score.to_numpy()[i], g.oks.to_numpy()[i])
        d = ap(a, idx) - ap(b, idx)
        A0, B0 = ap(a, np.arange(len(a))[None])[0], ap(b, np.arange(len(b))[None])[0]
        obs = A0 - B0
        return dict(value_A=A0, value_B=B0, difference=obs, ci_low=np.nanpercentile(d, 2.5),
                    ci_high=np.nanpercentile(d, 97.5), p_raw=float(np.nanmean(np.abs(d - obs) >= abs(obs))))


# -------------------------------------------------------------------------------------------- temporal methods
def clip_no(cid):
    return int(cid.rsplit('_', 1)[1])


def effect(metric):
    if metric == 'SNR':
        return lambda a, b: np.median(a - b, axis=-1)
    return lambda a, b: np.median((a - b) / np.abs(b), axis=-1)


def compare(P, A, B, setting, state, lightings, metric):
    """Per-clip comparison of models A and B (clips in ascending clip number; a clip is used if MPJVE, MPJAE and SNR
    are finite for both models). Effect: median relative change (MPJVE, MPJAE; %) or difference (SNR; dB)."""
    sel = lambda m: P[(P.model == m) & (P.setting == setting) & (P.state == state) & P.lighting.isin(lightings)]
    j = sel(A).set_index('clip_id').join(sel(B).set_index('clip_id'), lsuffix='_A', rsuffix='_B', how='inner')
    j = j.dropna(subset=[f'{m}_{s}' for m in ('MPJVE', 'MPJAE', 'SNR') for s in 'AB'])
    j = j.loc[sorted(j.index, key=clip_no)]
    x, y = j[f'{metric}_A'].to_numpy(float), j[f'{metric}_B'].to_numpy(float)
    n, eff, diff = len(x), effect(metric), x - y
    idx = np.random.default_rng(SEED_CLIP).integers(0, n, size=(N_BOOT_CLIP, n))
    lo, hi = np.percentile(eff(x[idx], y[idx]), [2.5, 97.5])
    sc = 1.0 if metric == 'SNR' else 100.0
    better = int(round((np.mean(diff > 0) if metric == 'SNR' else np.mean(diff < 0)) * n))
    return dict(n=n, value_A=float(np.median(x)), value_B=float(np.median(y)), difference=sc * float(eff(x, y)),
                ci_low=sc * lo, ci_high=sc * hi, n_better=better,
                p_raw=wilcoxon(x, y).pvalue if n >= 6 and np.any(diff != 0) else np.nan)


def infant_test(x):
    rng = np.random.default_rng(SEED_CLIP)
    lo, hi = np.percentile(np.median(x[rng.integers(0, len(x), size=(N_BOOT_CLIP, len(x)))], axis=1), [2.5, 97.5])
    return float(np.median(x)), lo, hi, wilcoxon(x).pvalue


def adjust(p, method):
    return multipletests(np.asarray(p, float), alpha=0.05, method=method)[1]


# ------------------------------------------------------------------------------------------------ Part 1
def reproduce():
    os.makedirs(RES, exist_ok=True)
    sp = Spatial()
    P = load('Temporal_sleep_clips')
    out = {}

    # spatial metrics of every model and split (SI S2-S7, S19; Fig. 3a bars)
    rows = []
    for (m, ds), g in sp.D.items():
        for s in (['syrip'] if ds == 'syrip' else ['val'] + list(SUBSETS)):
            rows.append(dict(model=m, split=s, **spatial_metrics(sp.get(m, s))))
    out['metrics'] = pd.DataFrame(rows)
    out['ap_ci'] = pd.DataFrame([dict(model=m, **sp.ap_ci(m)) for m in sorted({m for m, _ in sp.D})])
    print('spatial metrics done', flush=True)

    # paired spatial comparisons (Table 3; SI S8, S9, S15, S17, S18; MediaPipe vs supervised-only DarkPose-32)
    pairs = []
    add = lambda kind, a, A, B, s, **kw: pairs.append(dict(kind=kind, architecture=a, model_A=A, model_B=B, split=s,
                                                          **kw, **sp.paired(A, B, s)))
    for a in ARCHS:
        for s in ['val'] + list(SUBSETS) + ['syrip']:
            add('student_vs_supervised', a, f'student_{a}', f'supervised_only_{a}', s)
    for a in ('darkpose32', 'darkpose48'):
        for s in ['val'] + list(SUBSETS) + ['syrip']:
            add('seed1', a, f'student_{a}_seed1', f'supervised_only_{a}_seed1', s)
    for a in ('darkpose32', 'vitpose_base'):
        for t in ('darkpose48', 'vitpose_large'):
            for ref in ('student', 'supervised_only'):
                for s in ['val'] + list(SUBSETS) + ['syrip']:
                    add(f'teacher_{t}_vs_{ref}', a, f'teacher_{t}_{a}', f'{ref}_{a}', s)
        for v in VARIANTS:
            for ref in ('student', 'supervised_only'):
                for s in ('val', 'supine', 'prone', 'lateral', 'syrip'):
                    add(f'ablation_vs_{ref}', a, f'ablation_{a}_{v}', f'{ref}_{a}', s, variant=v)
    for reg in ('student', 'supervised_only'):
        for o in ARCHS[1:]:
            for s in (['val'] + list(SUBSETS) if reg == 'student' else ['val']):
                if reg == 'supervised_only' and o.startswith('vitpose'):
                    continue
                add(f'architectures_{reg}', o, f'{reg}_darkpose32', f'{reg}_{o}', s)
    for s in ['val'] + list(SUBSETS) + ['syrip']:
        add('mediapipe_vs_supervised', 'darkpose32', 'mediapipe_heavy', 'supervised_only_darkpose32', s)
    out['pairs'] = pd.DataFrame(pairs)
    print('spatial pairs done', flush=True)

    # temporal comparisons (Table 3; SI S9, S10, S13, S15, S17, S18)
    trows = []
    tadd = lambda kind, a, A, B, cond, metric, **kw: trows.append(dict(
        kind=kind, architecture=a, model_A=A, model_B=B, setting=cond[0], state=cond[1], lighting='+'.join(cond[2]),
        metric=metric, **kw, **compare(P, A, B, *cond, metric)))
    for cond in CONDITIONS:
        for metric in ('MPJVE', 'MPJAE', 'SNR'):
            for a in ARCHS:
                tadd('student_vs_supervised', a, f'student_{a}', f'supervised_only_{a}', cond, metric)
            for a in ('darkpose32', 'darkpose48'):
                tadd('seed1', a, f'student_{a}_seed1', f'supervised_only_{a}_seed1', cond, metric)
            for a in ('darkpose32', 'vitpose_base'):
                for t in ('darkpose48', 'vitpose_large'):
                    for ref in ('student', 'supervised_only'):
                        tadd(f'teacher_{t}_vs_{ref}', a, f'teacher_{t}_{a}', f'{ref}_{a}', cond, metric)
    for a in ('darkpose32', 'vitpose_base'):
        for v in VARIANTS:
            for ref in ('student', 'supervised_only'):
                for cond in [('closed_incubator', 'quiet_sleep', ('IR', 'colour'))] + CONDITIONS[:3]:
                    for metric in (('SNR',) if cond[1] == 'active_sleep' else ('MPJVE',)):
                        tadd(f'ablation_vs_{ref}', a, f'ablation_{a}_{v}', f'{ref}_{a}', cond, metric, variant=v)
    tadd('architectures_student', 'darkpose48', 'student_darkpose32', 'student_darkpose48', CONDITIONS[0], 'MPJVE')
    out['temporal'] = pd.DataFrame(trows)
    print('temporal comparisons done', flush=True)

    # cross-infant analysis (SI S12; Fig. 4a)
    X = load('Temporal_cross_infant')
    X = X[X.det_rate >= 0.9]
    xr = []
    for a in ARCHS:
        j = X[X.model == f'student_{a}'].set_index('clip_id').join(
            X[X.model == f'supervised_only_{a}'].set_index('clip_id'), lsuffix='_stu', rsuffix='_sup', how='inner')
        j['rel'], j['dif'] = (j.MPJVE_stu - j.MPJVE_sup) / j.MPJVE_sup, j.SNR_stu - j.SNR_sup
        I = j.groupby('infant_stu').agg(n=('rel', 'size'), MPJVE_sup=('MPJVE_sup', 'median'), MPJVE_stu=('MPJVE_stu', 'median'),
                                        rel=('rel', 'median'), SNR_sup=('SNR_sup', 'median'), SNR_stu=('SNR_stu', 'median'),
                                        dif=('dif', 'median')).loc[INFANT_ORDER]
        for metric, col, sc, better in (('MPJVE', 'rel', 100, I.rel < 0), ('SNR', 'dif', 1, I.dif > 0)):
            med, lo, hi, p = infant_test(I[col].to_numpy(float))
            xr.append(dict(architecture=a, metric=metric, n_infants=len(I), n_clips=int(I.n.sum()),
                           value_B=I[f'{metric}_sup'].median(), value_A=I[f'{metric}_stu'].median(), difference=sc * med,
                           ci_low=sc * lo, ci_high=sc * hi, n_better=int(better.sum()), p_raw=p))
    out['cross_infant'] = pd.DataFrame(xr)

    # interpolation sensitivity (SI S11)
    Q = load('Temporal_interpolation')
    ir = []
    for (a, s, st, li), g in Q.groupby(['architecture', 'setting', 'state', 'lighting']):
        h = g.dropna(subset=['MPJVE_common_student', 'MPJVE_common_supervised_only'])
        d = g.conf_frac_student - g.conf_frac_supervised_only
        rel = (h.MPJVE_common_student - h.MPJVE_common_supervised_only) / h.MPJVE_common_supervised_only
        ir.append(dict(architecture=a, setting=s, state=st, lighting=li, n_clips=len(g),
                       conf_frac_supervised_median=g.conf_frac_supervised_only.median(),
                       conf_frac_student_median=g.conf_frac_student.median(), conf_frac_diff_median=d.median(),
                       p_conf=wilcoxon(g.conf_frac_student, g.conf_frac_supervised_only).pvalue if (d != 0).any() else np.nan,
                       common_support_frac_median=h.common_support_frac.median(),
                       MPJVE_common_rel_change_median_pct=100 * rel.median(),
                       MPJVE_common_student_better=int((h.MPJVE_common_student < h.MPJVE_common_supervised_only).sum()),
                       p_MPJVE_common=wilcoxon(h.MPJVE_common_student, h.MPJVE_common_supervised_only).pvalue))
    out['interpolation'] = pd.DataFrame(ir)

    # per-joint velocity and swaps (SI S14): closed incubator
    J = load('Temporal_joints_swaps')
    J = J[J.setting == 'closed_incubator']
    J['regime'] = np.where(J.model.str.startswith('student_'), 'student', 'supervised_only')
    jr = []
    for st in ('quiet_sleep', 'active_sleep'):
        for reg in ('supervised_only', 'student'):
            g = J[(J.state == st) & (J.regime == reg)]
            for j in JOINTS:
                jr.append(dict(item=f'{j} {st} {reg}', mean_vel=g[f'mean_vel_{j}'].median(), median_vel=g[f'median_vel_{j}'].median()))
            for li in ('IR', 'colour'):
                h = g[g.lighting == li]
                jr.append(dict(item=f'swaps {li} {st} {reg}', clips_with_swap=int((h.swap_events > 0).sum()), n=len(h),
                               mean_swap_share_pct=100 * h.swap_share_of_velocity.mean()))
    out['joints_swaps'] = pd.DataFrame(jr)
    # SI S14 text: "Excluding swap frames did not change the differences between students and baselines"
    sw = []
    for a in ARCHS:
        for st in ('quiet_sleep', 'active_sleep'):
            for li in ('IR', 'colour'):
                g = J[(J.model.str.endswith('_' + a)) & ~J.model.str.contains('seed1') & (J.state == st) & (J.lighting == li)]
                w = g.pivot(index='clip_id', columns='regime', values=['MPJVE', 'MPJVE_no_swap'])
                rel = lambda m: 100 * np.median((w[(m, 'student')] - w[(m, 'supervised_only')]) / w[(m, 'supervised_only')])
                sw.append(dict(architecture=a, state=st, lighting=li, n_clips=len(w), MPJVE_change=rel('MPJVE'),
                               MPJVE_change_no_swap=rel('MPJVE_no_swap'),
                               p=wilcoxon(w[('MPJVE', 'student')], w[('MPJVE', 'supervised_only')]).pvalue,
                               p_no_swap=wilcoxon(w[('MPJVE_no_swap', 'student')], w[('MPJVE_no_swap', 'supervised_only')]).pvalue))
    out['swap_effect'] = pd.DataFrame(sw)

    # multiple-comparison corrections
    pr = out['pairs']
    for fam, sel, method in (('P1', (pr.kind == 'student_vs_supervised') & (pr.split == 'val'), 'holm'),
                             ('S1', (pr.kind == 'student_vs_supervised') & pr.split.isin(list(SUBSETS)), 'fdr_bh')):
        pr.loc[sel, 'family'] = fam
        pr.loc[sel, 'p_adjusted'] = adjust(pr.loc[sel, 'p_raw'], method)
    tr = out['temporal']
    base = (tr.kind == 'student_vs_supervised') & (tr.setting == 'closed_incubator')
    p2 = base & (tr.state == 'quiet_sleep') & (tr.lighting == 'IR') & (tr.metric == 'MPJVE')
    s2 = base & (((tr.state == 'quiet_sleep') & (tr.lighting == 'colour') & (tr.metric == 'MPJVE')) |
                 ((tr.state == 'active_sleep') & (tr.lighting == 'IR') & (tr.metric == 'SNR')))
    for fam, sel, method in (('P2', p2, 'holm'), ('S2', s2, 'fdr_bh')):
        tr.loc[sel, 'family'] = fam
        tr.loc[sel, 'p_adjusted'] = adjust(tr.loc[sel, 'p_raw'], method)
    xi = out['cross_infant']
    s3 = xi.metric == 'MPJVE'
    xi.loc[s3, 'family'] = 'S3'
    xi.loc[s3, 'p_adjusted'] = adjust(xi.loc[s3, 'p_raw'], 'fdr_bh')

    # figures, from the recomputed values
    ci = out['ap_ci'].set_index('model')
    f3 = []
    f3.append(dict(panel='a', model='mediapipe_heavy', value=ci.loc['mediapipe_heavy', 'AP'],
                   error_low=ci.loc['mediapipe_heavy', 'ci_low'], error_high=ci.loc['mediapipe_heavy', 'ci_high']))
    for a in ARCHS:
        if a.startswith(('darkpose', 'hrnet')):
            m = f'agma_{a}'
            f3.append(dict(panel='a', model=m, value=ci.loc[m, 'AP'], error_low=ci.loc[m, 'ci_low'], error_high=ci.loc[m, 'ci_high']))
        elif a == 'vitpose_large':
            aps = ci.loc[[f'jahn2025_vitpose_large_split{k}' for k in range(1, 6)], 'AP']
            f3.append(dict(panel='a', model='jahn2025_vitpose_large (mean of 5)', value=aps.mean(), error_low=aps.min(),
                           error_high=aps.max()))
        for reg in ('supervised_only', 'student'):
            m = f'{reg}_{a}'
            r = dict(panel='a', model=m, value=ci.loc[m, 'AP'], error_low=ci.loc[m, 'ci_low'], error_high=ci.loc[m, 'ci_high'])
            if reg == 'student':
                r['p_adjusted'] = pr[(pr.family == 'P1') & (pr.architecture == a)].p_adjusted.iloc[0]
            f3.append(r)
    for a in ARCHS:
        for s in SUBSETS:
            r = pr[(pr.family == 'S1') & (pr.architecture == a) & (pr.split == s)].iloc[0]
            f3.append(dict(panel='b', architecture=NAME[a], subset={'ir': 'infrared'}.get(s, s), value=r.difference,
                           p_adjusted=r.p_adjusted))
    out['figure_3'] = pd.DataFrame(f3)
    f4 = []
    for a in ARCHS:
        r = tr[(tr.family == 'P2') & (tr.architecture == a)].iloc[0]
        f4.append(dict(panel='a', architecture=NAME[a], analysis='quiet sleep, infrared (P2)', value=r.difference,
                       error_low=r.ci_low, error_high=r.ci_high, p_adjusted=r.p_adjusted))
        r = xi[(xi.family == 'S3') & (xi.architecture == a)].iloc[0]
        f4.append(dict(panel='a', architecture=NAME[a], analysis='cross-infant (S3)', value=r.difference,
                       error_low=r.ci_low, error_high=r.ci_high, p_adjusted=r.p_adjusted))
    for a in ('darkpose32', 'vitpose_base'):
        for frac, m in zip((0, 10, 25, 50, 100), [f'supervised_only_{a}'] + [f'ablation_{a}_subset_{f}' for f in ('010', '025', '050')] + [f'student_{a}']):
            f4.append(dict(panel='b', architecture=NAME[a], pseudo_labels_pct=frac, model=m, value=ci.loc[m, 'AP'],
                           error_low=ci.loc[m, 'ci_low'], error_high=ci.loc[m, 'ci_high']))
        f4.append(dict(panel='c', architecture=NAME[a], pseudo_labels_pct=0, value=0.0, error_low=0.0, error_high=0.0))
        for f in ('010', '025', '050'):
            r = tr[(tr.kind == 'ablation_vs_supervised_only') & (tr.architecture == a) & (tr.variant == f'subset_{f}') &
                   (tr.lighting == 'IR') & (tr.state == 'quiet_sleep')].iloc[0]
            f4.append(dict(panel='c', architecture=NAME[a], pseudo_labels_pct=int(f), value=r.difference,
                           error_low=r.ci_low, error_high=r.ci_high))
        r = tr[(tr.family == 'P2') & (tr.architecture == a)].iloc[0]
        f4.append(dict(panel='c', architecture=NAME[a], pseudo_labels_pct=100, value=r.difference, error_low=r.ci_low,
                       error_high=r.ci_high))
    out['figure_4'] = pd.DataFrame(f4)
    for k, v in out.items():
        v.to_csv(f'{RES}/{k}.csv', index=False)
    return out


def check_figures(out):
    """The recomputed figure values must equal the Figure sheets of the Source Data."""
    ok = True
    for fig in ('3', '4'):
        sheet = pd.read_csv(f'{SRC}/Figure_{fig}.csv')
        rec = out[f'figure_{fig}']
        cols = ['value', 'error_low', 'error_high', 'p_adjusted']
        a, b = rec[cols].to_numpy(float), sheet[cols].to_numpy(float)
        same = a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-9
        print(f'Figure {fig}: recomputed values {"equal" if same else "DIFFER FROM"} the Source Data sheet')
        ok &= bool(same)
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-data', required=True, help='folder with the Source Data CSV files')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    SRC, RES = args.source_data, args.out
    res = reproduce()
    print(f'recomputed values written to {RES}/')
    raise SystemExit(0 if check_figures(res) else 1)
