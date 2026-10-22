# Ablation (nofilter) of the ViTPose-B student: no confidence filtering (all detected frames, all non-eye keypoints).
_base_ = ['../supervised_only/vitpose_base.py']

pseudo_ann_file = 'pseudo_labels/teacher_darkpose32/ablations/nofilter.json'

train_dataloader = dict(
    dataset=dict(
        _delete_=True,
        type='ConcatDataset',
        datasets=[
            # pseudo-labelled frames of the Large-Scale Surveillance Dataset (LSSD)
            dict(
                type='CocoDataset',
                data_root={{_base_.data_root}},
                data_mode='topdown',
                ann_file=pseudo_ann_file,
                data_prefix=dict(img='lssd/frames/'),
                pipeline={{_base_.train_pipeline}},
            ),
            # human-annotated RSD training set, repeated x15
            dict(
                type='RepeatDataset',
                times=15,
                dataset=dict(
                    type='CocoDataset',
                    data_root={{_base_.data_root}},
                    data_mode='topdown',
                    ann_file='rsd/annotations/train.json',
                    data_prefix=dict(img='rsd/images/train/'),
                    pipeline={{_base_.train_pipeline}},
                )),
        ]))
