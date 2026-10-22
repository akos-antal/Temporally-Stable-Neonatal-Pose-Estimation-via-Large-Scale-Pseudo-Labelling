"""All statistical tests of the paper, with multiple-testing corrections, and the main results table.

Inputs: results/spatial/*.csv (compare_models.py), results/temporal/sleep_per_clip.csv (clip_metrics.py) and
results/temporal/cross_infant/tests.csv (cross_infant_analysis.py).
Families (student vs supervised-only of the same architecture, six architectures):
  P1  validation AP                                                            Holm
  P2  quiet-sleep IR MPJVE, closed-incubator infant (20 clips)                 Holm
  S1  AP on colour / IR / supine / prone / lateral (30 tests)                  Benjamini-Hochberg
  S2  quiet-sleep colour MPJVE and active-sleep IR SNR, closed incubator (12)  Benjamini-Hochberg
  S3  cross-infant MPJVE, infant = unit of analysis (6 tests)                  Benjamini-Hochberg
Descriptive, not corrected: SyRIP AP, open-incubator infant, cross-infant SNR, second training run (seed 1),
teacher ablation, pipeline ablations, MediaPipe.
Spatial: exact paired image-level bootstrap (5,000 resamples, seed 0). Temporal: Wilcoxon signed-rank over clips;
effect = median per-clip relative change (MPJVE, %) or difference (SNR, dB) with 95 % bootstrap CI over clips
(10,000 resamples, seed 20261006).
Outputs (results/statistics/): all_tests.csv, main_results.csv, main_results.tex

Usage: python scripts/analysis/statistics.py --results results
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from nicu_pose.stats import adjust, compare_clips, fmt_p  # noqa: E402

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
NAME = {'darkpose32': 'DarkPose-32', 'darkpose48': 'DarkPose-48', 'hrnet_w32': 'HRNet-W32', 'hrnet_w48': 'HRNet-W48',
        'vitpose_base': 'ViTPose-B', 'vitpose_large': 'ViTPose-L'}
VARIANTS = ['subset_010', 'subset_025', 'subset_050', 'conf_070', 'nofilter', 'gtx1', 'gtx5']
# condition label -> (setting, state, lightings)
CELLS = {'closed quiet_sleep IR': ('closed_incubator', 'quiet_sleep', ['IR']),
         'closed quiet_sleep colour': ('closed_incubator', 'quiet_sleep', ['colour']),
         'closed quiet_sleep IR+colour': ('closed_incubator', 'quiet_sleep', ['IR', 'colour']),
         'closed active_sleep IR': ('closed_incubator', 'active_sleep', ['IR']),
         'closed active_sleep colour': ('closed_incubator', 'active_sleep', ['colour']),
         'open quiet_sleep colour': ('open_incubator', 'quiet_sleep', ['colour']),
         'open active_sleep colour': ('open_incubator', 'active_sleep', ['colour'])}
METRICS = ['MPJVE', 'MPJAE', 'SNR']


def spatial_row(family, r, arch, **extra):
    return dict(family=family, metric='AP', condition=r.split, architecture=arch, model_A=r.A, model_B=r.B,
                value_A=r.AP_A, value_B=r.AP_B, difference=r['diff'], ci_low=r.diff_CI_lo, ci_high=r.diff_CI_hi,
                n=r.n_images, n_A_better=np.nan, p_raw=r.p_value, unit='AP', **extra)


def temporal_row(family, P, A, B, cond, metric, arch, **extra):
    setting, state, lights = CELLS[cond]
    sel = lambda m: P[(P.model == m) & (P.setting == setting) & (P.state == state) & P.lighting.isin(lights)] \
        .set_index('clip_id')
    j = sel(A).join(sel(B), lsuffix='_A', rsuffix='_B', how='inner')
    j = j.dropna(subset=[f'{m}_{s}' for m in METRICS for s in ('A', 'B')])
    c = compare_clips(j[f'{metric}_A'], j[f'{metric}_B'], metric)
    return dict(family=family, metric=metric, condition=cond, architecture=arch, model_A=A, model_B=B,
                value_A=c['median_A'], value_B=c['median_B'], difference=c['effect'], ci_low=c['ci_low'],
                ci_high=c['ci_high'], n=c['n'], n_A_better=c['n_A_better'], p_raw=c['p'], unit=c['unit'], **extra)


def tests(R, P):
    rows = []
    sp = pd.read_csv(f'{R}/spatial/student_vs_supervised.csv')
    for _, r in sp.iterrows():
        fam = 'P1' if r.split == 'val' else ('D_syrip' if r.split == 'syrip' else 'S1')
        rows.append(spatial_row(fam, r, r.arch))
    have = set(P.model)
    for a in ARCHS:
        A, B = f'student_{a}', f'supervised_only_{a}'
        if not {A, B} <= have:
            continue
        rows.append(temporal_row('P2', P, A, B, 'closed quiet_sleep IR', 'MPJVE', a))
        rows.append(temporal_row('S2', P, A, B, 'closed quiet_sleep colour', 'MPJVE', a))
        rows.append(temporal_row('S2', P, A, B, 'closed active_sleep IR', 'SNR', a))
        rows.append(temporal_row('D_open_incubator', P, A, B, 'open quiet_sleep colour', 'MPJVE', a))
        rows.append(temporal_row('D_open_incubator', P, A, B, 'open active_sleep colour', 'SNR', a))
    desc_cells = ['closed quiet_sleep IR', 'closed quiet_sleep colour', 'closed active_sleep IR', 'closed active_sleep colour',
                  'open quiet_sleep colour', 'open active_sleep colour']
    if os.path.exists(f'{R}/temporal/cross_infant/tests.csv'):
        for _, r in pd.read_csv(f'{R}/temporal/cross_infant/tests.csv').iterrows():
            rows.append(dict(family='S3' if r.metric == 'MPJVE' else 'D_cross_infant_SNR', metric=r.metric,
                             condition='cross-infant', architecture=r.arch, model_A=f'student_{r.arch}',
                             model_B=f'supervised_only_{r.arch}', value_A=r.value_student, value_B=r.value_supervised_only,
                             difference=r.effect, ci_low=r.ci_low, ci_high=r.ci_high, n=r.n_infants,
                             n_A_better=r.n_infants_student_better, p_raw=r.p, unit=r.unit))
    if os.path.exists(f'{R}/spatial/seed1.csv'):
        for _, r in pd.read_csv(f'{R}/spatial/seed1.csv').iterrows():
            rows.append(spatial_row('D_seed1', r, r.arch))
    for a in ('darkpose32', 'darkpose48'):
        A, B = f'student_{a}_seed1', f'supervised_only_{a}_seed1'
        if {A, B} <= have:
            rows += [temporal_row('D_seed1', P, A, B, c, m, a) for c in desc_cells for m in ('MPJVE', 'SNR')]
    if os.path.exists(f'{R}/spatial/teacher_ablation.csv'):
        for _, r in pd.read_csv(f'{R}/spatial/teacher_ablation.csv').iterrows():
            rows.append(spatial_row('D_teacher', r, r.arch, teacher=r.teacher))
    for a in ('darkpose32', 'vitpose_base'):
        for t in ('darkpose48', 'vitpose_large'):
            for B in (f'student_{a}', f'supervised_only_{a}'):
                if {f'teacher_{t}_{a}', B} <= have:
                    rows += [temporal_row('D_teacher', P, f'teacher_{t}_{a}', B, c, m, a, teacher=t)
                             for c in desc_cells for m in ('MPJVE', 'SNR')]
    if os.path.exists(f'{R}/spatial/ablations.csv'):
        for _, r in pd.read_csv(f'{R}/spatial/ablations.csv').iterrows():
            rows.append(spatial_row('D_ablation', r, r.arch, variant=r.variant))
    for a in ('darkpose32', 'vitpose_base'):
        for v in VARIANTS:
            for B in (f'student_{a}', f'supervised_only_{a}'):
                if {f'ablation_{a}_{v}', B} <= have:
                    for c in ('closed quiet_sleep IR+colour', 'closed quiet_sleep IR', 'closed quiet_sleep colour'):
                        rows.append(temporal_row('D_ablation', P, f'ablation_{a}_{v}', B, c, 'MPJVE', a, variant=v))
                    rows.append(temporal_row('D_ablation', P, f'ablation_{a}_{v}', B, 'closed active_sleep IR', 'SNR',
                                             a, variant=v))
    if os.path.exists(f'{R}/spatial/mediapipe.csv'):
        for _, r in pd.read_csv(f'{R}/spatial/mediapipe.csv').iterrows():
            rows.append(dict(family='D_mediapipe', metric='AP', condition=r.split, architecture='mediapipe_heavy',
                             model_A='mediapipe_heavy', model_B='supervised_only_darkpose32', value_A=r.mediapipe,
                             value_B=r.supervised_only_darkpose32, difference=-r.diff_sup, p_raw=r.p_sup, unit='AP'))
    T = pd.DataFrame(rows)
    T['p_adjusted'], T['correction'], T['significant_adjusted'] = np.nan, 'none', np.nan
    for fam, method in (('P1', 'holm'), ('P2', 'holm'), ('S1', 'fdr_bh'), ('S2', 'fdr_bh'), ('S3', 'fdr_bh')):
        idx = T.index[T.family == fam]
        if len(idx):
            T.loc[idx, 'p_adjusted'], T.loc[idx, 'significant_adjusted'] = adjust(T.loc[idx, 'p_raw'], method)
            T.loc[idx, 'correction'] = method
    T['p_raw_display'], T['p_adjusted_display'] = T.p_raw.map(fmt_p), T.p_adjusted.map(fmt_p)
    return T


def main_table(T, out):
    def one(fam, a, cond, metric):
        g = T[(T.family == fam) & (T.architecture == a) & (T.condition == cond) & (T.metric == metric)]
        assert len(g) == 1, (fam, a, cond, metric, len(g))
        return g.iloc[0]
    rows = []
    for a in ARCHS:
        p1, p2 = one('P1', a, 'val', 'AP'), one('P2', a, 'closed quiet_sleep IR', 'MPJVE')
        snr, sy = one('S2', a, 'closed active_sleep IR', 'SNR'), one('D_syrip', a, 'syrip', 'AP')
        rows.append(dict(architecture=NAME[a], AP_supervised_only=p1.value_B, AP_student=p1.value_A,
                         delta_AP=p1.difference, delta_AP_ci_low=p1.ci_low, delta_AP_ci_high=p1.ci_high,
                         p_holm_P1=p1.p_adjusted, quietIR_MPJVE_change_pct=p2.difference,
                         quietIR_MPJVE_ci_low=p2.ci_low, quietIR_MPJVE_ci_high=p2.ci_high,
                         quietIR_clips_student_better=f'{int(p2.n_A_better)}/{int(p2.n)}', p_holm_P2=p2.p_adjusted,
                         activeIR_SNR_change_dB=snr.difference, activeIR_SNR_ci_low=snr.ci_low,
                         activeIR_SNR_ci_high=snr.ci_high, p_bh_S2=snr.p_adjusted,
                         SyRIP_AP_supervised_only=sy.value_B, SyRIP_AP_student=sy.value_A))
    M = pd.DataFrame(rows)
    M.to_csv(f'{out}/main_results.csv', index=False)
    s = lambda v, nd: f'{v:+.{nd}f}'
    lines = [r'\begin{tabular}{lrrlrlrlrl}', r'\toprule',
             r'Architecture & AP sup. & AP student & $\Delta$AP [95\% CI] & $p$ (Holm) & Quiet IR MPJVE $\Delta$\% '
             r'[95\% CI] (clips) & $p$ (Holm) & Active IR SNR $\Delta$ dB [95\% CI] & $p$ (BH) & SyRIP AP sup. / student \\',
             r'\midrule']
    for r in M.itertuples():
        lines.append(
            f'{r.architecture} & {r.AP_supervised_only:.3f} & {r.AP_student:.3f} & {s(r.delta_AP, 3)} '
            f'[{s(r.delta_AP_ci_low, 3)}, {s(r.delta_AP_ci_high, 3)}] & {fmt_p(r.p_holm_P1)} & '
            f'{s(r.quietIR_MPJVE_change_pct, 1)} [{s(r.quietIR_MPJVE_ci_low, 1)}, {s(r.quietIR_MPJVE_ci_high, 1)}] '
            f'({r.quietIR_clips_student_better}) & {fmt_p(r.p_holm_P2)} & {s(r.activeIR_SNR_change_dB, 1)} '
            f'[{s(r.activeIR_SNR_ci_low, 1)}, {s(r.activeIR_SNR_ci_high, 1)}] & {fmt_p(r.p_bh_S2)} & '
            f'{r.SyRIP_AP_supervised_only:.3f} / {r.SyRIP_AP_student:.3f} \\\\'.replace('<', '$<$'))
    lines += [r'\bottomrule', r'\end{tabular}']
    open(f'{out}/main_results.tex', 'w').write('\n'.join(lines) + '\n')
    return M


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    args = ap.parse_args()
    out = f'{args.results}/statistics'
    os.makedirs(out, exist_ok=True)
    P = pd.read_csv(f'{args.results}/temporal/sleep_per_clip.csv')
    T = tests(args.results, P)
    T.to_csv(f'{out}/all_tests.csv', index=False)
    M = main_table(T, out)
    for fam in ('P1', 'P2', 'S1', 'S2', 'S3'):
        t = T[T.family == fam]
        if t.empty:
            continue
        print(f'{fam}: {int(t.significant_adjusted.sum())}/{len(t)} significant after {t.correction.iloc[0]}')
    print(M.round(4).to_string(index=False))
