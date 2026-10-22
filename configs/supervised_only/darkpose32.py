# DarkPose-32 (HRNet-W32 + DARK), supervised-only: human-annotated RSD training set only (repeated x15).
# This model is also the teacher that generates the pseudo-labels for all students.
# Paths: set DATA_ROOT and CKPT_ROOT (see README); defaults are ./data and ./checkpoints.
_base_ = ['mmpose::_base_/default_runtime.py']

data_root = '{{$DATA_ROOT:data}}/'
ckpt_root = '{{$CKPT_ROOT:checkpoints}}/'
val_ann_file = data_root + 'rsd/annotations/val.json'

# runtime
train_cfg = dict(max_epochs=200, val_interval=1)

# optimizer (layer-wise decay only acts on parameters named backbone.layers.*, i.e. never on HRNet)
optim_wrapper = dict(
    type='AmpOptimWrapper',
    optimizer=dict(type='AdamW', lr=5e-4, betas=(0.9, 0.999), weight_decay=0.1),
    paramwise_cfg=dict(
        num_layers=12,
        layer_decay_rate=0.75,
        custom_keys={
            'bias': dict(decay_multi=0.0),
            'pos_embed': dict(decay_mult=0.0),
            'relative_position_bias_table': dict(decay_mult=0.0),
            'norm': dict(decay_mult=0.0),
        },
    ),
    constructor='LayerDecayOptimWrapperConstructor',
    clip_grad=dict(max_norm=1., norm_type=2),
)

# learning policy
param_scheduler = [
    dict(type='LinearLR', begin=0, end=100, start_factor=0.001, by_epoch=False),  # warm-up
    dict(type='CosineAnnealingLR', begin=0, end=200, T_max=200, eta_min=1e-6, by_epoch=True),
]
auto_scale_lr = dict(base_batch_size=512)  # inactive unless --auto-scale-lr is given (never used)

# hooks: keep the checkpoint with the best validation AP; early stopping
default_hooks = dict(
    checkpoint=dict(save_best='CocoEval/AP', rule='greater', interval=1, max_keep_ckpts=1),
    visualization=dict(type='PoseVisualizationHook', enable=False))
custom_hooks = [
    dict(type='EarlyStoppingHook', monitor='CocoEval/AP', rule='greater', min_delta=0.005, patience=10,
         strict=False)
]

# codec settings
codec = dict(type='MSRAHeatmap', input_size=(288, 384), heatmap_size=(72, 96), sigma=3, unbiased=True)

# model settings
model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True),
    backbone=dict(
        type='HRNet',
        in_channels=3,
        extra=dict(
            stage1=dict(num_modules=1, num_branches=1, block='BOTTLENECK', num_blocks=(4, ), num_channels=(64, )),
            stage2=dict(num_modules=1, num_branches=2, block='BASIC', num_blocks=(4, 4), num_channels=(32, 64)),
            stage3=dict(num_modules=4, num_branches=3, block='BASIC', num_blocks=(4, 4, 4),
                        num_channels=(32, 64, 128)),
            stage4=dict(num_modules=3, num_branches=4, block='BASIC', num_blocks=(4, 4, 4, 4),
                        num_channels=(32, 64, 128, 256))),
        # initialisation: infant DarkPose-32 of the AGMA project (backbone weights)
        init_cfg=dict(type='Pretrained', checkpoint=ckpt_root + 'agma/DarkPose32.pth'),
    ),
    head=dict(
        type='HeatmapHead',
        in_channels=32,
        out_channels=17,
        deconv_out_channels=None,
        loss=dict(type='KeypointMSELoss', use_target_weight=True),
        decoder=codec),
    test_cfg=dict(flip_test=True, flip_mode='heatmap', shift_heatmap=True, output_heatmaps=False, score_thr=0.01))

# dataset settings
dataset_type = 'CocoDataset'
data_mode = 'topdown'

train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(type='RandomBBoxTransform'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]
val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='PackPoseInputs')
]

# human-annotated Random Surveillance Dataset (RSD), repeated x15 (same as in the student configs)
rsd_train = dict(
    type='RepeatDataset',
    times=15,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file='rsd/annotations/train.json',
        data_prefix=dict(img='rsd/images/train/'),
        pipeline=train_pipeline,
    ))

train_dataloader = dict(
    batch_size=64,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=rsd_train)
val_dataloader = dict(
    batch_size=64,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file=val_ann_file,
        bbox_file=None,
        data_prefix=dict(img='rsd/images/val/'),
        test_mode=True,
        pipeline=val_pipeline,
    ))
test_dataloader = val_dataloader

val_evaluator = [
    dict(type='CocoMetric', ann_file=val_ann_file, prefix='CocoEval'),
    dict(type='PCKAccuracy', thr=0.1, norm_item='bbox', prefix='PCKBBox@0.1'),
    dict(type='PCKAccuracy', thr=0.2, norm_item='bbox', prefix='PCKBBox@0.2'),
    dict(type='PCKAccuracy', thr=0.5, norm_item='bbox', prefix='PCKBBox@0.5'),
]
test_evaluator = val_evaluator
