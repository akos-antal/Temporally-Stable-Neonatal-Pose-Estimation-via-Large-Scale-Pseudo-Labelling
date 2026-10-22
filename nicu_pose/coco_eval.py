"""Exact COCO keypoint AP per image subset, and the paired image-level bootstrap.

Predictions (scripts/test.py --dump pickle) are evaluated once with MMPose's CocoMetric / xtcocotools COCOeval
(identical settings to scripts/test.py). The per-image matching results (area 'all', maxDets 20) are cached;
AP on any multiset of images is then COCOeval.accumulate's 101-point interpolated precision on those images, so
the AP of the full image set equals the scripts/test.py AP exactly (asserted).

Paired bootstrap: both models are evaluated on the same resampled image sets (5,000 resamples, seed 0).
Reported: AP difference A - B, 95 % percentile interval, and the two-sided p-value of the bootstrap
distribution centred at zero, p = mean(|d_b - d_obs| >= |d_obs|).
"""
import pickle
import tempfile

import numpy as np
from mmpose.evaluation.metrics.coco_metric import CocoMetric
from xtcocotools.cocoeval import COCOeval

SIGMAS = np.array([0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
                   0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089])
N_BOOT = 5000
SEED = 0


class _CocoMetricKeepEval(CocoMetric):
    """CocoMetric that keeps its COCOeval object."""

    def _do_python_keypoint_eval(self, outfile_prefix):
        coco_det = self.coco.loadRes(f'{outfile_prefix}.keypoints.json')
        coco_eval = COCOeval(self.coco, coco_det, self.iou_type, self.dataset_meta['sigmas'], self.use_area)
        coco_eval.params.useSegm = None
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        self.saved_eval = coco_eval
        names = ['AP', 'AP .5', 'AP .75', 'AP (M)', 'AP (L)', 'AR', 'AR .5', 'AR .75', 'AR (M)', 'AR (L)']
        return list(zip(names, coco_eval.stats))


def load_predictions(pkl_path, ann_ids=None):
    """Dumped predictions, optionally restricted to the given GT annotation ids."""
    with open(pkl_path, 'rb') as f:
        preds = pickle.load(f)
    if ann_ids is not None:
        preds = [p for p in preds if p['raw_ann_info']['id'] in ann_ids]
    return preds


class PerImageEval:
    """Cached per-image COCO matching results of one model on one annotation file."""

    def __init__(self, preds, ann_file):
        if isinstance(preds, str):
            preds = load_predictions(preds)
        with tempfile.TemporaryDirectory() as tmp:
            metric = _CocoMetricKeepEval(ann_file=ann_file, outfile_prefix=f'{tmp}/res')
            metric.dataset_meta = {'num_keypoints': 17, 'sigmas': SIGMAS, 'flip_indices': list(range(17))}
            for i in range(0, len(preds), 64):
                metric.process({}, preds[i:i + 64])
            self.coco_stats = metric.compute_metrics(metric.results)  # AP, AP .5, AP .75, AR, ...
            self.mmpose_ap = self.coco_stats['AP']
        ev = metric.saved_eval
        p = ev.params
        self.img_ids = list(p.imgIds)
        self.iou_thrs = p.iouThrs
        self.rec_thrs = p.recThrs
        max_det = p.maxDets[-1]
        all_rng = p.areaRng[0]
        by_img = {}
        for e in ev.evalImgs:
            if e is None or e['aRng'] != all_rng:
                continue
            by_img[e['image_id']] = (
                np.asarray(e['dtScores'][:max_det], dtype=float),
                np.asarray(e['dtMatches'])[:, :max_det],
                np.asarray(e['dtIgnore'])[:, :max_det],
                np.asarray(e['gtIgnore']).astype(int),
            )
        T = len(self.iou_thrs)
        empty = (np.zeros(0), np.zeros((T, 0)), np.zeros((T, 0), dtype=bool), np.zeros(0, dtype=int))
        self.per_img = [by_img.get(i, empty) for i in self.img_ids]
        self.full_ap = self.ap(np.arange(len(self.img_ids)))
        assert abs(self.full_ap - self.mmpose_ap) < 1e-9, (self.full_ap, self.mmpose_ap)

    def ap(self, idx):
        """COCOeval.accumulate (area all, maxDets 20) on the image multiset `idx`."""
        E = [self.per_img[i] for i in idx]
        scores = np.concatenate([e[0] for e in E])
        order = np.argsort(-scores, kind='mergesort')
        dtm = np.concatenate([e[1] for e in E], axis=1)[:, order]
        dt_ig = np.concatenate([e[2] for e in E], axis=1)[:, order]
        npig = int(sum(np.count_nonzero(e[3] == 0) for e in E))
        if npig == 0:
            return float('nan')
        # xtcocotools marks unmatched detections with -1
        tps = np.logical_and(dtm >= 0, np.logical_not(dt_ig))
        fps = np.logical_and(dtm < 0, np.logical_not(dt_ig))
        tp_sum = np.cumsum(tps, axis=1).astype(float)
        fp_sum = np.cumsum(fps, axis=1).astype(float)
        R = len(self.rec_thrs)
        prec = np.zeros((len(self.iou_thrs), R))
        for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
            nd = len(tp)
            rc = tp / npig
            pr = (tp / (fp + tp + np.spacing(1))).tolist()
            q = np.zeros(R)
            for i in range(nd - 1, 0, -1):
                if pr[i] > pr[i - 1]:
                    pr[i - 1] = pr[i]
            inds = np.searchsorted(rc, self.rec_thrs, side='left')
            for ri, pi in enumerate(inds):
                if pi < nd:
                    q[ri] = pr[pi]
            prec[t] = q
        return float(prec.mean())


def paired_bootstrap(a, b, n_boot=N_BOOT, seed=SEED):
    assert a.img_ids == b.img_ids, 'models were evaluated on different image sets'
    n = len(a.img_ids)
    rng = np.random.default_rng(seed)
    boot_a, boot_b = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_a[k], boot_b[k] = a.ap(idx), b.ap(idx)
    d_obs = a.full_ap - b.full_ap
    d = boot_a - boot_b
    return dict(
        n_images=n, AP_A=a.full_ap, AP_B=b.full_ap, diff=d_obs,
        A_CI_lo=np.nanpercentile(boot_a, 2.5), A_CI_hi=np.nanpercentile(boot_a, 97.5),
        B_CI_lo=np.nanpercentile(boot_b, 2.5), B_CI_hi=np.nanpercentile(boot_b, 97.5),
        diff_CI_lo=np.nanpercentile(d, 2.5), diff_CI_hi=np.nanpercentile(d, 97.5),
        p_value=float(np.nanmean(np.abs(d - d_obs) >= abs(d_obs))),
    )
