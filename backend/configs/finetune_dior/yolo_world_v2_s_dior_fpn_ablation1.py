# 🚀 YOLO-World DIOR 消融实验1：baseline + YOLOWorldDualPAFPN
# 基于成功运行的 yolo_world_v2_s_dior_800x800_fixed.py
# 只添加 YOLOWorldDualPAFPN 改进

_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_s_mask-refine_syncbn_fast_8xb16-500e_coco.py')

# 🔧关键修复：导入YOLO-World自定义模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# ======================== 基本参数配置 ========================
num_classes = 20  # DIOR数据集有20个类别
num_training_classes = 20
max_epochs = 120  # 🔥 增加训练轮数以充分利用结构改进
close_mosaic_epochs = 25  # 🔥 对应增加
save_epoch_intervals = 5
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 8e-5  # 使用成功配置的学习率
weight_decay = 0.05  # 使用成功配置的权重衰减
train_batch_size_per_gpu = 8  # 使用成功配置的batch size

# 预训练模型路径
load_from = 'E:/YOLO-World/pretrained_models/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth'
# CLIP文本编码器路径
text_model_name = 'E:/YOLO-World/pretrained_models/clip-vit-base-patch32-projection'

# 训练配置
persistent_workers = False
mixup_prob = 0.15
copypaste_prob = 0.3

# 图像尺寸配置
img_scale = (800, 800)  # 使用成功配置的尺寸

# ======================== 🔥 模型配置 ========================
model = dict(
    type='YOLOWorldDetector',
    mm_neck=True,
    num_train_classes=num_training_classes,
    num_test_classes=num_classes,
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    backbone=dict(
        _delete_=True,
        type='MultiModalYOLOBackbone',
        image_model={{_base_.model.backbone}},
        text_model=dict(
            type='HuggingCLIPLanguageBackbone',
            model_name=text_model_name,
            frozen_modules=['all'])),
    
    # 🔥 改进：只使用YOLOWorldDualPAFPN
    neck=dict(
        type='YOLOWorldDualPAFPN',  # 🔥 核心改进：双路径特征金字塔
        guide_channels=text_channels,
        embed_channels=neck_embed_channels,
        num_heads=neck_num_heads,
        block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv')),
    
    # 检测头配置（保持成功配置的格式）
    bbox_head=dict(
        type='YOLOWorldHead',
        head_module=dict(
            type='YOLOWorldHeadModule',
            use_bn_head=True,
            embed_dims=text_channels,
            num_classes=num_training_classes)),
    
    # 训练配置
    train_cfg=dict(
        assigner=dict(
            type='BatchTaskAlignedAssigner',
            num_classes=num_training_classes,
            use_ciou=True,
            topk=12,     
            alpha=0.5,   
            beta=4,      
            eps=1e-9)))

# ======================== 数据集配置（使用成功的配置）========================
text_transform = [
    dict(type='RandomLoadText',
         num_neg_samples=(num_classes, num_classes),
         max_num_samples=num_training_classes,
         padding_to_max=True,
         padding_value=''),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))
]

# 🔧 使用成功的简化训练管道
working_train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='mmdet.Resize', scale=img_scale, keep_ratio=True),
    dict(type='mmdet.Pad', size=img_scale, pad_val=dict(img=(114, 114, 114))),
    dict(type='RandomFlip', prob=0.5),  
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))
]

train_pipeline = working_train_pipeline  

train_pipeline_stage2 = [
    *_base_.train_pipeline_stage2[:-1],
    *text_transform
]

# DIOR训练数据集
dior_train_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        data_root='data/DIOR_converted',
        ann_file='annotations/train.json',
        data_prefix=dict(img='../DIOR-VOC/VOC2007/JPEGImages/'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        metainfo=dict(
            classes=('airplane', 'airport', 'baseballfield', 'basketballcourt',
                     'bridge', 'chimney', 'dam', 'Expressway-Service-area',
                     'Expressway-toll-station', 'golffield', 'groundtrackfield',
                     'harbor', 'overpass', 'ship', 'stadium', 'storagetank',
                     'tenniscourt', 'trainstation', 'vehicle', 'windmill'))
    ),
    class_text_path='data/DIOR_converted/dior_class_texts.json',
    pipeline=train_pipeline)

# 数据加载器
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,
    collate_fn=dict(type='yolow_collate'),
    dataset=dior_train_dataset)

# 测试数据处理管道
test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts'))
]

# DIOR验证数据集
dior_val_dataset = dict(
    _delete_=True,
    type='MultiModalDataset',
    dataset=dict(
        type='YOLOv5CocoDataset',
        data_root='data/DIOR_converted',
        ann_file='annotations/val.json',
        data_prefix=dict(img='../DIOR-VOC/VOC2007/JPEGImages/'),
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        metainfo=dict(
            classes=('airplane', 'airport', 'baseballfield', 'basketballcourt', 
                     'bridge', 'chimney', 'dam', 'Expressway-Service-area', 
                     'Expressway-toll-station', 'golffield', 'groundtrackfield', 
                     'harbor', 'overpass', 'ship', 'stadium', 'storagetank', 
                     'tenniscourt', 'trainstation', 'vehicle', 'windmill'))),
    class_text_path='data/DIOR_converted/dior_class_texts.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=1,
    dataset=dior_val_dataset)
test_dataloader = val_dataloader

# ======================== 评估器配置 ========================
val_evaluator = dict(
    type='mmdet.CocoMetric',
    ann_file='data/DIOR_converted/annotations/val.json',
    metric='bbox',
    format_only=False,
    proposal_nums=(100, 1, 10))
test_evaluator = val_evaluator

# ======================== 训练设置========================
default_hooks = dict(
    param_scheduler=dict(
        scheduler_type='linear',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=-1,
        save_best='coco/bbox_mAP',
        interval=save_epoch_intervals))

# 🔧 禁用PipelineSwitchHook
custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0001,
        update_buffers=True,
        priority=49)] 

# 工作目录
work_dir = './work_dirs/yolo_world_v2_s_dior_fpn_ablation1'
