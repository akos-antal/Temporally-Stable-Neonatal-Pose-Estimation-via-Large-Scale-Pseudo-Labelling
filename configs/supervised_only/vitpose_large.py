# ViTPose-L (MAE-pretrained ViT-L backbone, UDP heatmaps), supervised-only: human-annotated RSD training set only
# (repeated x15). Paths: set DATA_ROOT (see README); default ./data.
_base_ = ['mmpose::_base_/default_runtime.py']

data_root = '{{$DATA_ROOT:data}}/'
val_ann_file = data_root + 'rsd/annotations/val.json'

# runtime
train_cfg = dict(max_epochs=210, val_interval=2)

# optimizer: layer-wise learning-rate decay over the 24 transformer blocks (mmpose ViTPose-L reference recipe)
custom_imports = dict(imports=['mmpose.engine.optim_wrappers.layer_decay_optim_wrapper'], allow_failed_imports=False)
optim_wrapper = dict(
    type='AmpOptimWrapper',
    optimizer=dict(type='AdamW', lr=5e-4, betas=(0.9, 0.999), weight_decay=0.1),
    paramwise_cfg=dict(
        num_layers=24,
        layer_decay_rate=0.8,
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
    dict(type='LinearLR', begin=0, end=500, start_factor=0.001, by_epoch=False),  # warm-up
    dict(type='MultiStepLR', begin=0, end=210, milestones=[170, 200], gamma=0.1, by_epoch=True),
]
auto_scale_lr = dict(base_batch_size=512)  # inactive unless --auto-scale-lr is given (never used)

# hooks: keep the checkpoint with the best validation AP; early stopping (patience in validations, i.e. 20 epochs)
default_hooks = dict(checkpoint=dict(save_best='CocoEval/AP', rule='greater', max_keep_ckpts=1, interval=2))
custom_hooks = [
    dict(type='EarlyStoppingHook', monitor='CocoEval/AP', rule='greater', min_delta=0.005, patience=10,
         strict=False)
]

# codec settings
codec = dict(type='UDPHeatmap', input_size=(192, 256), heatmap_size=(48, 64), sigma=2)

# model settings
model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True),
    backbone=dict(
        type='mmpretrain.VisionTransformer',
        arch='large',
        img_size=(256, 192),
        patch_size=16,
        qkv_bias=True,
        drop_path_rate=0.5,
        with_cls_token=False,
        out_type='featmap',
        patch_cfg=dict(padding=2),
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmpose/'
            'v1/pretrained_models/mae_pretrain_vit_large_20230913.pth'),
    ),
    head=dict(
        type='HeatmapHead',
        in_channels=1024,
        out_channels=17,
        deconv_out_channels=(256, 256),
        deconv_kernel_sizes=(4, 4),
        loss=dict(type='KeypointMSELoss', use_target_weight=True),
        decoder=codec),
    test_cfg=dict(flip_test=True, flip_mode='heatmap', shift_heatmap=False))

# dataset settings
dataset_type = 'CocoDataset'
data_mode = 'topdown'

train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(type='RandomBBoxTransform'),
    dict(type='TopdownAffine', input_size=codec['input_size'], use_udp=True),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]
val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['input_size'], use_udp=True),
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
    num_workers=4,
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
