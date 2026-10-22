"""Temporal stability metrics of keypoint trajectories (no ground truth needed).

Preprocessing: keypoints with confidence < 0.4 are set to missing and filled by linear interpolation over time
(per keypoint and axis, extrapolated as constants at the clip ends). The eyes are never labelled in the training
data, never reach 0.4 and are therefore always missing (excluded from all metrics).

MPJVE / MPJAE: mean displacement / second-difference magnitude of a joint between consecutive frames, averaged over
all frames and joints of a clip, divided by the clip's median torso length (shoulder midpoint to hip midpoint)
and multiplied by 100 (% torso length per frame).
SNR: per joint and axis, Savitzky-Golay smoothing (window 0.6 s, odd, >= 5 frames; polynomial order 3) gives the
signal, the residual the noise; SNR = 10 log10(var(signal) / var(noise)) (100 dB if the noise variance < 1e-9),
averaged over joints and axes (joints with missing values after interpolation are skipped).
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

CONF_THRESHOLD = 0.4
SG_WINDOW_SEC = 0.6
SG_POLYORDER = 3
LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP = 5, 6, 11, 12
EYES = (1, 2)


def preprocess(keypoints, scores, threshold=CONF_THRESHOLD):
    """(T, 17, 2) keypoints, (T, 17) scores -> (T, 17, 2) with low-confidence values interpolated."""
    coords = keypoints.astype(float).copy()
    coords[scores < threshold] = np.nan
    for k in range(coords.shape[1]):
        for axis in (0, 1):
            coords[:, k, axis] = pd.Series(coords[:, k, axis]).interpolate(limit_direction='both').to_numpy()
    return coords


def torso_length(coords):
    """Median torso length of a clip (1.0 if undefined)."""
    mid_shoulder = (coords[:, LEFT_SHOULDER] + coords[:, RIGHT_SHOULDER]) / 2.0
    mid_hip = (coords[:, LEFT_HIP] + coords[:, RIGHT_HIP]) / 2.0
    med = np.nanmedian(np.linalg.norm(mid_shoulder - mid_hip, axis=1))
    return med if not np.isnan(med) and med != 0 else 1.0


def jitter(coords, norm):
    """-> MPJVE, MPJAE, median velocity (all in % torso length per frame)."""
    vel = np.linalg.norm(np.diff(coords, axis=0), axis=2)
    acc = np.linalg.norm(coords[2:] - 2 * coords[1:-1] + coords[:-2], axis=2)
    return (np.nanmean(vel) / norm * 100, np.nanmean(acc) / norm * 100, np.nanmedian(vel) / norm * 100)


def snr(coords, fps):
    window = int(SG_WINDOW_SEC * fps)
    if window % 2 == 0:
        window += 1
    window = max(window, 5)
    values = []
    for k in range(coords.shape[1]):
        if np.isnan(coords[:, k, 0]).any():
            continue
        for axis in (0, 1):
            raw = coords[:, k, axis]
            smooth = savgol_filter(raw, window, SG_POLYORDER)
            var_noise = np.var(raw - smooth)
            values.append(100.0 if var_noise < 1e-9 else 10 * np.log10(np.var(smooth) / var_noise))
    return float(np.mean(values)) if values else 0.0


def clip_metrics(keypoints, scores, fps):
    """-> dict(MPJVE, MPJAE, median_vel, SNR) of one clip."""
    coords = preprocess(keypoints, scores)
    mpjve, mpjae, med = jitter(coords, torso_length(coords))
    return dict(MPJVE=mpjve, MPJAE=mpjae, median_vel=med, SNR=snr(coords, fps))


def common_support_jitter(kp_a, sc_a, kp_b, sc_b, threshold=CONF_THRESHOLD):
    """Interpolation-free MPJVE / MPJAE of two models on the same clip: a velocity (acceleration) term of a joint is
    used only if the joint is confident in both (all three) frames in BOTH models; eyes excluded. Each model is
    normalised by its own torso length (as in clip_metrics)."""
    conf = (sc_a >= threshold) & (sc_b >= threshold)
    conf[:, list(EYES)] = False
    v_ok = conf[1:] & conf[:-1]
    a_ok = conf[2:] & conf[1:-1] & conf[:-2]
    out = dict(n_vel_terms=int(v_ok.sum()), n_acc_terms=int(a_ok.sum()),
               support_frac=v_ok[:, [k for k in range(17) if k not in EYES]].mean())
    for tag, kp, sc in (('A', kp_a, sc_a), ('B', kp_b, sc_b)):
        kp = kp.astype(float)
        norm = torso_length(preprocess(kp, sc, threshold))
        v = np.linalg.norm(np.diff(kp, axis=0), axis=2)
        a = np.linalg.norm(kp[2:] - 2 * kp[1:-1] + kp[:-2], axis=2)
        out[f'MPJVE_{tag}'] = v[v_ok].mean() / norm * 100 if v_ok.any() else np.nan
        out[f'MPJAE_{tag}'] = a[a_ok].mean() / norm * 100 if a_ok.any() else np.nan
    return out
