# Off-the-shelf infant model of the AGMA project, evaluated without fine-tuning (test only).
# Checkpoint: the AGMA weights converted to MMPose key names (scripts/tools/convert_agma_checkpoint.py).
_base_ = ['../supervised_only/darkpose32.py']

model = dict(test_cfg=dict(flip_test=True, flip_mode='heatmap', shift_heatmap=True, output_heatmaps=True, score_thr=0.01))
test_dataloader = dict(batch_size=16)
