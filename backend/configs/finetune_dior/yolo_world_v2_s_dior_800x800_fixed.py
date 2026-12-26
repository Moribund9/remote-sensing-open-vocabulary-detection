# 基于原始DIOR配置，修复所有问题并优化为800×800输入
_base_ = ('../../third_party/mmyolo/configs/yolov8/'
          'yolov8_s_mask-refine_syncbn_fast_8xb16-500e_coco.py')

# 🔧关键修复：导入YOLO-World自定义模块
custom_imports = dict(
    imports=['yolo_world'],
    allow_failed_imports=False)

# 基本参数配置
num_classes = 20  # DIOR数据集有20个类别
num_training_classes = 20
max_epochs = 100  # 🔧修改：增加训练轮数 (原80->100)
close_mosaic_epochs = 20  # 🔧修改：增加关闭mosaic的轮数 (原10->20)
save_epoch_intervals = 5
text_channels = 512
neck_embed_channels = [128, 256, _base_.last_stage_out_channels // 2]
neck_num_heads = [4, 8, _base_.last_stage_out_channels // 2 // 32]
base_lr = 8e-5  # 🔧修改：降低学习率 (原2e-4->8e-5)
weight_decay = 0.05
train_batch_size_per_gpu = 8  # 🔧修改：减小batch size适应800×800 (原16->2)

# 🔧修改：修复预训练模型路径 - 使用相对路径而非绝对路径
load_from = 'E:/YOLO-World/pretrained_models/yolo_world_v2_s_obj365v1_goldg_pretrain-55b943ea.pth'
# CLIP文本编码器路径 - 修复为相对路径
text_model_name = 'E:/YOLO-World/pretrained_models/clip-vit-base-patch32-projection'

# 训练配置
persistent_workers = False
mixup_prob = 0.15
copypaste_prob = 0.3

# 🔧修改：调整图像尺寸为800×800
img_scale = (800, 800)  # 原始配置使用640×640

# 模型配置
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
    neck=dict(type='YOLOWorldPAFPN',
              guide_channels=text_channels,
              embed_channels=neck_embed_channels,
              num_heads=neck_num_heads,
              block_cfg=dict(type='MaxSigmoidCSPLayerWithTwoConv')),
    bbox_head=dict(type='YOLOWorldHead',
                   head_module=dict(type='YOLOWorldHeadModule',
                                    use_bn_head=True,
                                    embed_dims=text_channels,
                                    num_classes=num_training_classes)),
    train_cfg=dict(
        assigner=dict(
            type='BatchTaskAlignedAssigner',
            num_classes=num_training_classes,
            use_ciou=True,
            topk=10,  # 🔧降低topk，增加正样本分配机会
            alpha=0.5,  # 🔧降低alpha，减少分类权重
            beta=4,     # 🔧降低beta，减少IoU权重
            eps=1e-9)))

# 数据集配置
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

# 🔧修改：调整数据增强配置适应800×800
mosaic_affine_transform = [
    dict(
        type='MultiModalMosaic',
        img_scale=img_scale,  # 使用800×800
        pad_val=114.0,
        pre_transform=_base_.pre_transform),
    dict(type='YOLOv5CopyPaste', prob=copypaste_prob),
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        max_aspect_ratio=100.,
        scaling_ratio_range=(1 - _base_.affine_scale,
                             1 + _base_.affine_scale),
        border=(-img_scale[0] // 2, -img_scale[1] // 2),  # 调整边界为-400,-400
        border_val=(114, 114, 114),
        min_area_ratio=_base_.min_area_ratio,
        use_mask_refine=_base_.use_mask2refine)
]

# 🔧修复成功：GT数据正常！现在添加基本的数据处理
working_train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    # 因为DIOR图像已经是800×800，只需要基本resize以确保一致性
    dict(type='mmdet.Resize', scale=img_scale, keep_ratio=True),
    dict(type='mmdet.Pad', size=img_scale, pad_val=dict(img=(114, 114, 114))),
    dict(type='RandomFlip', prob=0.0),  # 暂时不翻转，确保稳定性
    dict(type='LoadText'),
    dict(type='mmdet.PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                    'flip_direction', 'texts'))
]

train_pipeline = working_train_pipeline  # 使用修复后的管道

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
        # 🔧修复：添加类别元信息确保正确映射
        metainfo=dict(
            classes=('airplane', 'airport', 'baseballfield', 'basketballcourt', 
                     'bridge', 'chimney', 'dam', 'Expressway-Service-area', 
                     'Expressway-toll-station', 'golffield', 'groundtrackfield', 
                     'harbor', 'overpass', 'ship', 'stadium', 'storagetank', 
                     'tenniscourt', 'trainstation', 'vehicle', 'windmill'))),
    class_text_path='data/DIOR_converted/dior_class_texts.json',
    pipeline=train_pipeline)

# 🔧修改：调整dataloader配置
train_dataloader = dict(
    persistent_workers=persistent_workers,
    batch_size=train_batch_size_per_gpu,  # 使用batch_size=2
    collate_fn=dict(type='yolow_collate'),  # 恢复YOLO-World专用的collate函数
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
        # 🔧修复：添加类别元信息确保正确映射
        metainfo=dict(
            classes=('airplane', 'airport', 'baseballfield', 'basketballcourt', 
                     'bridge', 'chimney', 'dam', 'Expressway-Service-area', 
                     'Expressway-toll-station', 'golffield', 'groundtrackfield', 
                     'harbor', 'overpass', 'ship', 'stadium', 'storagetank', 
                     'tenniscourt', 'trainstation', 'vehicle', 'windmill'))),
    class_text_path='data/DIOR_converted/dior_class_texts.json',
    pipeline=test_pipeline)

val_dataloader = dict(
    batch_size=1,  # 验证时使用batch_size=1
    dataset=dior_val_dataset)
test_dataloader = val_dataloader

# 训练设置
default_hooks = dict(
    param_scheduler=dict(
        scheduler_type='linear',
        lr_factor=0.01,
        max_epochs=max_epochs),
    checkpoint=dict(
        max_keep_ckpts=-1,
        save_best='coco/bbox_mAP',
        interval=save_epoch_intervals))

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0001,
        update_buffers=True,
        strict_load=False,
        priority=49),
    # 🔧修复：禁用PipelineSwitchHook！避免在第80轮后切换到有问题的管道
    # dict(
    #     type='mmdet.PipelineSwitchHook',
    #     switch_epoch=max_epochs - close_mosaic_epochs,
    #     switch_pipeline=train_pipeline_stage2)
]

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=5,
    dynamic_intervals=[((max_epochs - close_mosaic_epochs),
                        _base_.val_interval_stage2)])

# 🔧修改：优化器配置 - 降低学习率并添加参数特定设置
optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type='AdamW',
        lr=base_lr,  # 使用8e-5
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu),
    paramwise_cfg=dict(
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0),
            'bbox_head': dict(lr_mult=0.5),  # bbox head使用较小学习率
        }),
    constructor='YOLOWv5OptimizerConstructor')

# 🔧修改：修复评估设置 - 修复proposal_nums
val_evaluator = dict(
    _delete_=True,
    type='mmdet.CocoMetric',
    proposal_nums=(100, 300, 1000),  # 修复proposal_nums
    ann_file='data/DIOR_converted/annotations/val.json',
    metric='bbox',
    classwise=True,
    format_only=False)

test_evaluator = val_evaluator

# 工作目录
work_dir = './work_dirs/yolo_world_v2_s_dior_800x800_fixed'
# 从最新checkpoint继续训练
# 方法1：从第75轮checkpoint继续训练
# python tools/train.py configs/finetune_dior/yolo_world_v2_s_dior_800x800_fixed.py --resume work_dirs/yolo_world_v2_s_dior_800x800_fixed/epoch_75.pth

# 方法2：从最新checkpoint继续训练（推荐）
# python tools/train.py configs/finetune_dior/yolo_world_v2_s_dior_800x800_fixed.py --resume work_dirs/yolo_world_v2_s_dior_800x800_fixed/latest.pth