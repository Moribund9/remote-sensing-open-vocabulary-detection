from flask import Blueprint, request, jsonify, current_app
import os
import sys
# Repository paths are resolved independently of the current working directory.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
BACKEND_DIR = os.path.join(PROJECT_ROOT, 'backend')
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
import cv2
import torch
from mmengine.config import Config
from mmengine.dataset import Compose
from mmdet.apis import init_detector
from mmdet.utils import get_test_pipeline_cfg
import supervision as sv
import json
from werkzeug.utils import secure_filename
import uuid

# 导入YOLO-World相关模块
from yolo_world.models.detectors import YOLOWorldDetector
from yolo_world.datasets.mm_dataset import MultiModalDataset

detection_bp = Blueprint('detection', __name__)

# 初始化标注器
BOUNDING_BOX_ANNOTATOR = sv.BoundingBoxAnnotator(thickness=1)
MASK_ANNOTATOR = sv.MaskAnnotator()

class LabelAnnotator(sv.LabelAnnotator):
    @staticmethod
    def resolve_text_background_xyxy(center_coordinates, text_wh, position):
        center_x, center_y = center_coordinates
        text_w, text_h = text_wh
        return center_x, center_y, center_x + text_w, center_y + text_h

LABEL_ANNOTATOR = LabelAnnotator(text_padding=4, text_scale=0.5, text_thickness=1)

def inference_detector(model, image_path, texts, test_pipeline, max_dets=100, score_thr=0.3, output_dir='./static/results'):
    data_info = dict(img_id=0, img_path=image_path, texts=texts)
    data_info = test_pipeline(data_info)
    data_batch = dict(inputs=data_info['inputs'].unsqueeze(0),
                      data_samples=[data_info['data_samples']])

    with torch.no_grad():
        output = model.test_step(data_batch)[0]
        pred_instances = output.pred_instances
        pred_instances = pred_instances[pred_instances.scores.float() > score_thr]

    if len(pred_instances.scores) > max_dets:
        indices = pred_instances.scores.float().topk(max_dets)[1]
        pred_instances = pred_instances[indices]

    pred_instances = pred_instances.cpu().numpy()

    if 'masks' in pred_instances:
        masks = pred_instances['masks']
    else:
        masks = None

    detections = sv.Detections(xyxy=pred_instances['bboxes'],
                               class_id=pred_instances['labels'],
                               confidence=pred_instances['scores'],
                               mask=masks)

    labels = [
        f"{texts[class_id][0]} {confidence:0.2f}" for class_id, confidence in
        zip(detections.class_id, detections.confidence)
    ]

    # 标注图像
    image = cv2.imread(image_path)
    anno_image = image.copy()
    image = BOUNDING_BOX_ANNOTATOR.annotate(image, detections)
    image = LABEL_ANNOTATOR.annotate(image, detections, labels=labels)
    if masks is not None:
        image = MASK_ANNOTATOR.annotate(image, detections)

    # 保存结果图像
    os.makedirs(output_dir, exist_ok=True)
    result_filename = f"result_{os.path.basename(image_path)}"
    result_path = os.path.join(output_dir, result_filename)
    cv2.imwrite(result_path, image)

    # 准备检测结果
    results = []
    for class_id, confidence in zip(detections.class_id, detections.confidence):
        if 0 <= class_id < len(texts):
            results.append({
                'class': texts[class_id][0],
                'confidence': float(confidence)
            })

    return {
        'result_image': f"/static/results/{result_filename}",
        'detections': results
    }

@detection_bp.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if file:
        # 生成安全的文件名
        filename = secure_filename(file.filename)
        # 添加UUID前缀以避免文件名冲突
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        file_path = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
        
        # 确保上传目录存在
        os.makedirs(current_app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # 保存文件
        file.save(file_path)
        
        return jsonify({
            'file_path': file_path,
            'filename': unique_filename
        })

@detection_bp.route('/api/detect', methods=['POST'])
def detect():
    try:
        # 获取请求数据
        data = request.json
        image_path = data.get('image_path')
        model_name = data.get('model_name')
        text_prompts = data.get('text_prompts', '').split(',')
        
        if not all([image_path, model_name, text_prompts]):
            return jsonify({'error': '缺少必要参数'}), 400

        # 根据模型名称获取配置文件和权重文件路径
        if model_name == 'YOLO-World':
            config_path = os.path.join(BACKEND_DIR, 'configs/finetune_dior/yolo_world_v2_s_dior_800x800_fixed.py')
            checkpoint_path = os.path.join(BACKEND_DIR, 'checkpoints/YOLO-World/best_coco_bbox_mAP_epoch_20.pth')
        elif model_name == 'YOLO-World-v1':
            config_path = os.path.join(BACKEND_DIR, 'configs/finetune_dior/yolo_world_v2_s_dior_fpn_ablation1.py')
            checkpoint_path = os.path.join(BACKEND_DIR, 'checkpoints/YOLO-World-v1/best_coco_bbox_mAP_epoch_40.pth')
        elif model_name == 'YOLO-World-v2':
            config_path = os.path.join(BACKEND_DIR, 'configs/finetune_dior/yolo_world_v2_s_dior_fpn_enhanced_v2.py')
            checkpoint_path = os.path.join(BACKEND_DIR, 'checkpoints/YOLO-World-v2/best_coco_bbox_mAP_epoch_30.pth')
        else:
            return jsonify({'error': '不支持的模型'}), 400

        # 加载配置
        cfg = Config.fromfile(config_path)
        cfg.load_from = checkpoint_path
        
        # 初始化模型
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        model = init_detector(cfg, checkpoint=checkpoint_path, device=device)

        # 初始化测试pipeline
        test_pipeline_cfg = get_test_pipeline_cfg(cfg=cfg)
        test_pipeline = Compose(test_pipeline_cfg)

        # 处理文本提示
        texts = [[t.strip()] for t in text_prompts] + [[' ']]
        
        # 重新参数化文本
        model.reparameterize(texts)

        # 执行检测
        results = inference_detector(
            model=model,
            image_path=image_path,
            texts=texts,
            test_pipeline=test_pipeline,
            max_dets=100,
            score_thr=0.3
        )

        return jsonify(results)

    except Exception as e:
        return jsonify({'error': str(e)}), 500 

