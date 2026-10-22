"""Filtering of raw pseudo-labels (output of scripts/pseudo_labels/generate.py)."""

MIN_MEAN_SCORE = 0.40       # frame: mean teacher keypoint confidence (eyes excluded)
MIN_DET_SCORE = 0.50        # frame: YOLOX infant detection score
MIN_KP_CONFIDENCE = 0.65    # keypoint: kept (v=2) if confidence >= this, otherwise unlabelled (v=0)
MIN_VALID_KEYPOINTS = 3     # frame: dropped if fewer keypoints remain
EYES = (1, 2)


def filter_pseudo_labels(raw, categories, min_mean=MIN_MEAN_SCORE, min_det=MIN_DET_SCORE,
                         min_kp=MIN_KP_CONFIDENCE, min_valid=MIN_VALID_KEYPOINTS):
    """Apply the frame- and keypoint-level filters. `categories` (the human annotation file's categories) replace
    the raw ones, so that the pseudo-labelled and human-labelled datasets share the same metainfo."""
    anns, kept_images = [], set()
    for a in raw['annotations']:
        if a.get('score', 0) < min_mean or a.get('det_score', 0) < min_det:
            continue
        kp, n = [], 0
        for i in range(0, len(a['keypoints']), 3):
            x, y, c = a['keypoints'][i:i + 3]
            if c >= min_kp:
                kp += [x, y, 2]
                n += 1
            else:
                kp += [0.0, 0.0, 0]
        if n < min_valid:
            continue
        anns.append(dict(a, keypoints=kp, num_keypoints=n))
        kept_images.add(a['image_id'])
    return dict(categories=categories, images=[i for i in raw['images'] if i['id'] in kept_images], annotations=anns)


def unfiltered_pseudo_labels(raw, categories, min_det=MIN_DET_SCORE):
    """Ablation 'no filtering': every frame with an infant detection (score >= min_det) keeps all teacher
    keypoints as labelled (v=2) regardless of confidence, except the eyes (v=0, as in the human labels)."""
    anns, kept_images = [], set()
    for a in raw['annotations']:
        if a.get('det_score', 0) < min_det:
            continue
        kp = []
        for k in range(17):
            x, y, _ = a['keypoints'][3 * k:3 * k + 3]
            kp += [0.0, 0.0, 0] if k in EYES else [x, y, 2]
        anns.append(dict(a, keypoints=kp, num_keypoints=17 - len(EYES)))
        kept_images.add(a['image_id'])
    return dict(categories=categories, images=[i for i in raw['images'] if i['id'] in kept_images], annotations=anns)
