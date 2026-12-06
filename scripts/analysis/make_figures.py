"""Figures 3 (spatial accuracy) and 4 (temporal stability and amount of pseudo-labelled data).

Inputs: results/spatial/ap_ci.csv (full_metrics.py) and results/statistics/all_tests.csv (statistics.py).
Style (Scientific Reports): Arial 7 pt, lines >= 1 pt, Okabe-Ito colours plus hatching / marker shape, 180 mm wide;
vector PDF with embedded TrueType fonts and 600 dpi TIFF (LZW).
Outputs: <out>/fig3_spatial.{pdf,tiff}, <out>/fig4_temporal.{pdf,tiff}

Usage: python scripts/analysis/make_figures.py --results results --out results/figures
"""
import argparse
import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ARCHS = ['darkpose32', 'darkpose48', 'hrnet_w32', 'hrnet_w48', 'vitpose_base', 'vitpose_large']
NAME = {'darkpose32': 'DarkPose-32', 'darkpose48': 'DarkPose-48', 'hrnet_w32': 'HRNet-W32', 'hrnet_w48': 'HRNet-W48',
        'vitpose_base': 'ViTPose-B', 'vitpose_large': 'ViTPose-L'}
OKABE = dict(orange='#E69F00', sky='#56B4E9', blue='#0072B2', vermillion='#D55E00', grey='#7F7F7F')
MM, LW = 1 / 25.4, 1.0
FRACS = [0, 10, 25, 50, 100]
P2_COND = 'closed quiet_sleep IR'


def setup_style():
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': LW, 'xtick.major.width': LW,
        'ytick.major.width': LW, 'lines.linewidth': LW, 'lines.markeredgewidth': LW, 'patch.linewidth': LW,
        'hatch.linewidth': LW, 'errorbar.capsize': 1.5, 'axes.grid': False, 'axes.spines.top': False,
        'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'legend.frameon': False})


def rhu(x, nd):
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def panel_label(ax, s, x, y):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=7, fontweight='bold', va='bottom', ha='left')


def save(fig, out, name):
    fig.savefig(f'{out}/{name}.pdf')
    fig.savefig(f'{out}/{name}.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def figure2(CI, T, out):
    find = lambda fam, cond, a: T[(T.family == fam) & (T.condition == cond) & (T.architecture == a)].iloc[0]
    fig = plt.figure(figsize=(180 * MM, 82 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.36, left=0.055, right=0.93, bottom=0.22, top=0.88)
    ax = fig.add_subplot(gs[0])
    style = {'off': dict(color=OKABE['orange'], hatch='////', label='Off-the-shelf'),
             'sup': dict(color=OKABE['sky'], hatch='....', label='Supervised-only'),
             'stu': dict(color=OKABE['blue'], hatch='', label='Pseudo-label student')}
    w = 0.26

    def bar(x, reg, ap, lo, hi):
        ax.bar(x, ap, w, color=style[reg]['color'], hatch=style[reg]['hatch'], edgecolor='black', linewidth=LW)
        ax.errorbar(x, ap, yerr=[[ap - lo], [hi - ap]], fmt='none', ecolor='black', elinewidth=LW, capthick=LW)

    bar(0, 'off', *CI.loc['mediapipe_heavy', ['AP', 'ci_low', 'ci_high']])
    xt, xl = [0], ['MediaPipe']
    ax.axvline(0.45, color=OKABE['grey'], linewidth=LW, linestyle=(0, (2, 2)))
    base = 1.2
    for i, a in enumerate(ARCHS):
        xc = base + i
        for j, reg in enumerate(('off', 'sup', 'stu')):
            x = xc + (j - 1) * w
            if reg == 'off':
                if a == 'vitpose_base':
                    continue  # no off-the-shelf ViTPose-B exists
                if a == 'vitpose_large':  # mean of the five Jahn et al. models; error bar = range
                    aps = [CI.loc[f'jahn2025_vitpose_large_split{k}', 'AP'] for k in range(1, 6)]
                    bar(x, reg, np.mean(aps), min(aps), max(aps))
                else:
                    bar(x, reg, *CI.loc[f'agma_{a}', ['AP', 'ci_low', 'ci_high']])
                continue
            m = f'{"supervised_only" if reg == "sup" else "student"}_{a}'
            ap, lo, hi = CI.loc[m, ['AP', 'ci_low', 'ci_high']]
            bar(x, reg, ap, lo, hi)
            if reg == 'stu' and str(find('P1', 'val', a).significant_adjusted) == 'True':
                ax.text(x, hi + 0.01, '*', ha='center', va='bottom', fontsize=7)
        xt.append(xc)
        xl.append(NAME[a])
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, rotation=30, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.45, base + 5.55)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Average precision')
    ax.legend(handles=[Patch(facecolor=s['color'], hatch=s['hatch'], edgecolor='black', linewidth=LW, label=s['label'])
                       for s in style.values()], loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=2.0,
              columnspacing=0.8, handletextpad=0.4, borderaxespad=0.3)
    panel_label(ax, 'a', -0.13, 1.1)

    axh = fig.add_subplot(gs[1])
    cols = [('colour', 'Colour'), ('ir', 'Infrared'), ('supine', 'Supine'), ('prone', 'Prone'), ('lateral', 'Lateral')]
    M = np.array([[find('S1', s, a).difference for s, _ in cols] for a in ARCHS])
    S = np.array([[str(find('S1', s, a).significant_adjusted) == 'True' for s, _ in cols] for a in ARCHS])
    lim = np.ceil(np.abs(M).max() / 0.025) * 0.025
    im = axh.imshow(M, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            txt = f'{rhu(M[i, j], 3):+.3f}'.replace('-', '−') + ('*' if S[i, j] else '')
            axh.text(j, i, txt, ha='center', va='center', fontsize=7, color='white' if abs(M[i, j]) > 0.6 * lim else 'black')
    axh.set_xticks(range(len(cols)))
    axh.set_xticklabels([c[1] for c in cols], rotation=30, ha='right', rotation_mode='anchor')
    axh.set_yticks(range(len(ARCHS)))
    axh.set_yticklabels([NAME[a] for a in ARCHS])
    for sp in axh.spines.values():
        sp.set_visible(False)
    axh.tick_params(length=0)
    cb = fig.colorbar(im, ax=axh, fraction=0.06, pad=0.03)
    cb.set_label('Change in AP')
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW)
    ticks = [t for t in (-0.1, -0.05, 0, 0.05, 0.1) if abs(t) <= lim]
    cb.set_ticks(ticks)
    cb.ax.set_yticklabels([f'{t:+.2f}'.replace('-', '−') if t else '0' for t in ticks])
    panel_label(axh, 'b', -0.33, 1.1)
    save(fig, out, 'fig3_spatial')


def figure3(CI, T, out):
    find = lambda fam, cond, a: T[(T.family == fam) & (T.condition == cond) & (T.architecture == a)
                                  & (T.metric == 'MPJVE')].iloc[0]
    fig = plt.figure(figsize=(180 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42, left=0.1, right=0.985, bottom=0.17, top=0.86)
    ax = fig.add_subplot(gs[0])
    y0 = np.arange(len(ARCHS))[::-1]
    for i, a in enumerate(ARCHS):
        for fam, cond, dy, marker, col in (('P2', P2_COND, 0.17, 'o', OKABE['blue']),
                                           ('S3', 'cross-infant', -0.17, 's', OKABE['vermillion'])):
            r = find(fam, cond, a)
            sig = str(r.significant_adjusted) == 'True'
            ax.errorbar(r.difference, y0[i] + dy, xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]],
                        fmt=marker, ms=4.5, color=col, mfc=col if sig else 'white', mec=col, mew=LW,
                        elinewidth=LW, capthick=LW)
    ax.axvline(0, color=OKABE['grey'], linewidth=LW, linestyle=(0, (2, 2)))
    ax.set_yticks(y0)
    ax.set_yticklabels([NAME[a] for a in ARCHS])
    ax.set_ylim(-0.6, len(ARCHS) - 0.4)
    ax.set_xlabel('Change in MPJVE (%)')
    ax.set_xlim(-42, 4)
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', color=OKABE['blue'], ms=4.5, label='Quiet sleep, infrared'),
                       Line2D([], [], marker='s', ls='none', color=OKABE['vermillion'], ms=4.5, label='Cross-infant')],
              loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    panel_label(ax, 'a', -0.3, 1.1)

    axb, axc = fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    for a, marker, col, dx in (('darkpose32', 'o', OKABE['blue'], -1.2), ('vitpose_base', '^', OKABE['vermillion'], 1.2)):
        xs = np.array(FRACS, float) + dx
        models = [f'supervised_only_{a}', f'ablation_{a}_subset_010', f'ablation_{a}_subset_025',
                  f'ablation_{a}_subset_050', f'student_{a}']
        ap, lo, hi = (CI.loc[models, c].to_numpy() for c in ('AP', 'ci_low', 'ci_high'))
        axb.errorbar(xs, ap, yerr=[ap - lo, hi - ap], marker=marker, ms=4, color=col, elinewidth=LW, capthick=LW,
                     label=NAME[a])
        eff, clo, chi = [0.0], [0.0], [0.0]
        for f in ('010', '025', '050'):
            r = T[(T.family == 'D_ablation') & (T.condition == P2_COND) & (T.architecture == a) & (T.metric == 'MPJVE')
                  & (T.model_A == f'ablation_{a}_subset_{f}') & (T.model_B == f'supervised_only_{a}')].iloc[0]
            eff.append(r.difference); clo.append(r.ci_low); chi.append(r.ci_high)
        r = find('P2', P2_COND, a)
        eff.append(r.difference); clo.append(r.ci_low); chi.append(r.ci_high)
        eff, clo, chi = map(np.array, (eff, clo, chi))
        axc.errorbar(xs, eff, yerr=[eff - clo, chi - eff], marker=marker, ms=4, color=col, elinewidth=LW, capthick=LW,
                     label=NAME[a])
    for axx in (axb, axc):
        axx.set_xlim(-6, 106)
        axx.set_xticks(FRACS)
        axx.set_xlabel('Pseudo-labels used (%)')
    axb.set_ylabel('Average precision')
    axb.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
    axc.axhline(0, color=OKABE['grey'], linewidth=LW, linestyle=(0, (2, 2)))
    axc.set_ylabel('Change in MPJVE (%)')
    panel_label(axb, 'b', -0.3, 1.1)
    panel_label(axc, 'c', -0.3, 1.1)
    save(fig, out, 'fig4_temporal')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='results/figures')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    setup_style()
    CI = pd.read_csv(f'{args.results}/spatial/ap_ci.csv').set_index('model')
    T = pd.read_csv(f'{args.results}/statistics/all_tests.csv')
    figure2(CI, T, args.out)
    figure3(CI, T, args.out)
