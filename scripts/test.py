"""Test a checkpoint (equivalent to MMPose's tools/test.py without distributed options).

Usage:
  python scripts/test.py CONFIG CHECKPOINT --work-dir DIR [--dump predictions.pkl] [--cfg-options k=v ...]
Prints and returns the metrics; with --dump, the per-instance predictions are saved for offline evaluation
(scripts/evaluation/*.py).
"""
import argparse
import json
import os

from mmengine.config import Config, DictAction
from mmengine.runner import Runner


def test(config, checkpoint, work_dir, dump=None, cfg_options=None):
    cfg = Config.fromfile(config)
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    cfg.work_dir = work_dir
    cfg.launcher = 'none'
    cfg.load_from = checkpoint
    # training-only hooks (early stopping would build the training data loader before testing)
    cfg.custom_hooks = [h for h in cfg.get('custom_hooks', []) if h['type'] != 'EarlyStoppingHook']
    if dump is not None:
        evaluators = cfg.test_evaluator if isinstance(cfg.test_evaluator, (list, tuple)) else [cfg.test_evaluator]
        cfg.test_evaluator = [*evaluators, dict(type='DumpResults', out_file_path=dump)]
    return Runner.from_cfg(cfg).test()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('checkpoint')
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--dump')
    ap.add_argument('--metrics-out', help='write the metrics as JSON')
    ap.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = ap.parse_args()
    metrics = test(args.config, args.checkpoint, args.work_dir, args.dump, args.cfg_options)
    if args.metrics_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_out)), exist_ok=True)
        json.dump({k: float(v) for k, v in metrics.items()}, open(args.metrics_out, 'w'), indent=1)
