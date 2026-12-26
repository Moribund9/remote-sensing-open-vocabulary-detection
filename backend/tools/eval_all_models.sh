#!/bin/bash

# 评估 YOLO-World
echo "Evaluating YOLO-World..."
python tools/test.py configs/finetune_dior/yolo_world_v2_s_dior_800x800_fixed.py checkpoints/YOLO-World/best_coco_bbox_mAP_epoch_20.pth --work-dir work_dirs/eval_yolo_world

# 评估 YOLO-World-v1
echo "Evaluating YOLO-World-v1..."
python tools/test.py configs/finetune_dior/yolo_world_v2_s_dior_fpn_ablation1.py checkpoints/YOLO-World-v1/best_coco_bbox_mAP_epoch_40.pth --work-dir work_dirs/eval_yolo_world_v1

# 评估 YOLO-World-v2
echo "Evaluating YOLO-World-v2..."
python tools/test.py configs/finetune_dior/yolo_world_v2_s_dior_fpn_enhanced_v2.py checkpoints/YOLO-World-v2/best_coco_bbox_mAP_epoch_30.pth --work-dir work_dirs/eval_yolo_world_v2

