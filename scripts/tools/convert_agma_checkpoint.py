"""Convert an AGMA infant HRNet / DarkPose checkpoint to MMPose key names (for off-the-shelf evaluation).

final_layer.* -> head.final_layer.*, all other keys -> backbone.* (keys already prefixed are kept).
The unconverted checkpoints are used as backbone initialisation of the fine-tuned models (configs).

Usage: python scripts/tools/convert_agma_checkpoint.py checkpoints/agma/DarkPose32.pth checkpoints/agma/DarkPose32_converted.pth
"""
import sys

import torch

if __name__ == '__main__':
    src, dst = sys.argv[1:3]
    ckpt = torch.load(src, map_location='cpu')
    state = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    new = {}
    for k, v in state.items():
        if k.startswith('final_layer'):
            k = f'head.{k}'
        elif k.startswith('backbone.final_layer'):
            k = k.replace('backbone.final_layer', 'head.final_layer')
        elif not k.startswith(('backbone.', 'head.')):
            k = f'backbone.{k}'
        new[k] = v
    if 'state_dict' in ckpt:
        ckpt['state_dict'] = new
        torch.save(ckpt, dst)
    else:
        torch.save(new, dst)
    print(f'saved {dst}')
