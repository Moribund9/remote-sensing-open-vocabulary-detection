_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_s_syncbn_fast_8xb16-500e_coco.py')

custom_imports = dict(imports=['yolo_world'],
                      allow_failed_imports=False)

# hyper-parameters for remote sensing small object detection
num_classes = 10  # 根据具体遥感数据集调整
num_training_classes = 10
max_epochs = 200  # 增加训练轮数以适应小目标检测
close_mosaic_epochs = 10  # 最后10轮关闭mosaic增强
save_epoch_intervals = 5
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 1e-3  # 降低学习率以适应小目标检测
weight_decay = 0.05 / 2
train_batch_size_per_gpu = 8  # 减小batch size以适应更高分辨率图像

# 针对小目标检测的输入尺寸
img_scale = (1024, 1024)  # 使用更高分辨率以便检测小目标

# model settings with FFCA enhancements
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(
        type='YOLOWDetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True
    ),
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name='openai/clip-vit-base-patch32',
            frozen_modules=['all'])
    ),
    # 使用FFCA增强的PAFPN
    neck=dict(
        type='YOLOWorldFFCAPAFPN',
        guide_channels=text_channels,
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,
        use_fem=True,  # 启用特征增强模块
        use_scam=True,  # 启用空间通道注意力模块
        fem_reduction_ratio=16,  # FEM通道压缩比例
        scam_reduction_ratio=8,  # SCAM通道压缩比例（更小以增强小目标检测）
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv')
    ),
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            embed_dims=text_channels,
            num_classes=num_training_classes
        )
    ),
    train_cfg=dict(
        assigner=dict(
            num_classes=num_training_classes,
            # 针对小目标优化的分配策略
            topk=13,
            alpha=1.0,
            beta=6.0
        )
    )
)

# dataset settings for remote sensing
dataset_type = 'YOLOWorldDataset'
data_root = 'data/remote_sensing/'  # 遥感数据集路径

# 数据增强策略 - 针对小目标优化
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='Mosaic',
        img_scale=img_scale,
        prob=0.8,  # 增加mosaic概率以增强小目标
        pad_val=114.0
    ),
    dict(
        type='MixUp',
        img_scale=img_scale,
        ratio_range=(0.8, 1.6),
        pad_val=114.0,
        prob=0.5
    ),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=10.0,  # 减小旋转角度
        max_shear_degree=2.0,
        scaling_ratio_range=(0.8, 1.2),  # 保持合理的缩放范围
        border=(-img_scale[0] // 2, -img_scale[1] // 2),
        border_val=(114, 114, 114)
    ),
    dict(
        type='mmdet.Albu',
        transforms=[
            dict(type='RandomBrightnessContrast', 
                 brightness_limit=0.1, 
                 contrast_limit=0.1, 
                 p=0.5),
            dict(type='HueSaturationValue', 
                 hue_shift_limit=10, 
                 sat_shift_limit=20, 
                 val_shift_limit=10, 
                 p=0.5),
            dict(type='GaussNoise', var_limit=(10.0, 50.0), p=0.3),
        ],
        bbox_params=dict(type='BboxParams', 
                        format='pascal_voc', 
                        label_fields=['gt_labels']),
        keymap={'img': 'image', 'gt_bboxes': 'bboxes'},
        skip_img_without_anno=True
    ),
    dict(type='YOLOv5HSVRandomAug'),
    dict(type='mmdet.RandomFlip', prob=0.5),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                   'flip_direction', 'texts')
    )
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='mmdet.Resize', scale=img_scale, keep_ratio=True),
    dict(type='mmdet.Pad', size=img_scale, pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True, _scope_='mmdet'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'texts')
    )
]

# dataloader settings
train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/train.json',
        data_prefix=dict(img='images/train/'),
        filter_cfg=dict(filter_empty_gt=False, min_size=8),  # 允许更小的目标
        pipeline=train_pipeline,
        text_transform=[
            dict(type='RandomLoadText',
                 num_neg_samples=(num_classes, num_classes),
                 max_num_samples=num_training_classes,
                 padding_to_max=True,
                 padding_value=''),
        ]
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='images/val/'),
        test_mode=True,
        pipeline=test_pipeline,
        text_transform=[
            dict(type='LoadText'),
        ]
    )
)

test_dataloader = val_dataloader

# evaluation settings - 针对小目标检测优化
val_evaluator = dict(
    type='mmdet.CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric='bbox',
    format_only=False,
    # 小目标评估的特殊设置
    classwise=True,
    iou_thrs=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
)
test_evaluator = val_evaluator

# optimizer settings
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu
    ),
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0),
            'fem_modules': dict(lr_mult=1.5),  # FEM模块使用更高学习率
            'scam_modules': dict(lr_mult=1.5),  # SCAM模块使用更高学习率
        }
    )
)

# learning rate scheduler
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=1000
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.05,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True
    )
]

# training settings
default_hooks = dict(
    param_scheduler=dict(scheduler=param_scheduler),
    checkpoint=dict(
        type='CheckpointHook',
        interval=save_epoch_intervals,
        save_best='auto',
        max_keep_ckpts=3
    )
)

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=5,
    dynamic_intervals=[(max_epochs - close_mosaic_epochs, 1)]
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# runtime settings
load_from = 'https://huggingface.co/wondervictor/YOLO-World/resolve/main/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth'

# 混合精度训练
fp16 = dict(loss_scale=dict(init_scale=512))

# hooks
custom_hooks = [
    dict(
        type='YOLOWorldCloseDatasetHook',
        dataset_name='train_dataset',
        hook_type='close_mosaic',
        priority='NORMAL',
        epochs=[max_epochs - close_mosaic_epochs, max_epochs],
    ),
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49
    )
]

# 日志配置
default_scope = 'mmyolo'
work_dir = './work_dirs/yolo_world_v2_s_ffca_remote_sensing_small_objects'
log_level = 'INFO'
log_processor = dict(by_epoch=True)

visualizer = dict(
    type='mmdet.DetLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ],
    name='visualizer'
)

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

# 随机种子
randomness = dict(seed=42, deterministic=False)