"""Paired per-clip comparison of two models' temporal metrics, and multiple-testing corrections."""
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

N_BOOT = 10000
BOOT_SEED = 20261006


def effect(metric):
    """MPJVE / MPJAE: median per-clip relative change (A - B) / B; SNR: median per-clip difference A - B (dB)."""
    if metric == 'SNR':
        return lambda a, b: np.median(a - b, axis=-1)
    return lambda a, b: np.median((a - b) / np.abs(b), axis=-1)


def compare_clips(x, y, metric, n_boot=N_BOOT, seed=BOOT_SEED):
    """x, y: per-clip values of models A and B on the same clips. Two-sided Wilcoxon signed-rank test; effect with
    95 % percentile bootstrap CI over clips (fresh generator with a fixed seed for every comparison)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, eff, diff = len(x), effect(metric), x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lo, hi = np.percentile(eff(x[idx], y[idx]), [2.5, 97.5])
    scale = 1.0 if metric == 'SNR' else 100.0
    better = np.mean(diff > 0) if metric == 'SNR' else np.mean(diff < 0)
    return dict(n=n, median_A=float(np.median(x)), median_B=float(np.median(y)), effect=scale * float(eff(x, y)),
                ci_low=scale * lo, ci_high=scale * hi, n_A_better=int(round(better * n)),
                p=wilcoxon(x, y).pvalue if n >= 6 and np.any(diff != 0) else np.nan,
                unit='dB' if metric == 'SNR' else '%')


def adjust(p, method):
    """method: 'holm' or 'fdr_bh' -> adjusted p-values, rejected at alpha 0.05."""
    rej, padj, _, _ = multipletests(np.asarray(p, float), alpha=0.05, method=method)
    return padj, rej


def fmt_p(p):
    return '' if p is None or np.isnan(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')
