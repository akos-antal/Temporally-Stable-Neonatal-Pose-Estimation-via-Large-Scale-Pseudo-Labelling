"""Train a model from a config (equivalent to MMPose's tools/train.py without distributed options).

Usage:
  python scripts/train.py configs/student/darkpose32.py --work-dir work_dirs/student/darkpose32
  python scripts/train.py configs/student/darkpose32.py --work-dir work_dirs/seed1/student/darkpose32 \
      --cfg-options randomness.seed=1
The checkpoint with the best validation AP is kept as best_CocoEval_AP_epoch_<N>.pth in the work dir.
"""
import argparse

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--cfg-options', nargs='+', action=DictAction, help='override config entries (key=value)')
    args = ap.parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    cfg.work_dir = args.work_dir
    cfg.launcher = 'none'
    Runner.from_cfg(cfg).train()
