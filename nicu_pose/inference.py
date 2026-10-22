"""Batched top-down pose inference on given boxes.

Preprocessing is exactly that of mmpose.apis.inference_topdown (the config's test pipeline applied to the BGR
frame and box, dataset_meta, pseudo_collate, model.test_step), only with many frames per batch.
"""
import glob

import numpy as np
import torch
from mmcv.transforms import Compose
from mmengine.dataset import pseudo_collate
from mmpose.apis import init_model


def resolve_checkpoint(pattern):
    found = glob.glob(pattern)
    assert len(found) == 1, (pattern, found)
    return found[0]


class BatchedTopdown:

    def __init__(self, config, checkpoint, device='cuda:0'):
        self.model = init_model(config, resolve_checkpoint(checkpoint), device=device)
        self.pipeline = Compose(self.model.cfg.test_dataloader.dataset.pipeline)

    @torch.no_grad()
    def __call__(self, frames_bgr, bboxes_xyxy):
        """-> keypoints (N, 17, 2), scores (N, 17)."""
        data = []
        for img, bbox in zip(frames_bgr, bboxes_xyxy):
            info = dict(img=img, bbox=np.asarray(bbox, dtype=np.float32)[None], bbox_score=np.ones(1, np.float32))
            info.update(self.model.dataset_meta)
            data.append(self.pipeline(info))
        results = self.model.test_step(pseudo_collate(data))
        return (np.stack([r.pred_instances.keypoints[0] for r in results]),
                np.stack([r.pred_instances.keypoint_scores[0] for r in results]))
