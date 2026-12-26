import os
# Repository paths are resolved independently of the current working directory.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
BACKEND_DIR = os.path.join(PROJECT_ROOT, 'backend')

from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import uuid
import subprocess
import base64

model_bp = Blueprint('model', __name__)

# 模型信息文件
MODELS_INFO_FILE = 'models_info.json'
MODEL_COMPARISON_FILE = 'model_comparison.json'

# 允许的模型文件扩展名
ALLOWED_EXTENSIONS = {'pt', 'pth'}

def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_models_info():
    """获取模型信息"""
    info_file = os.path.join(current_app.static_folder, MODELS_INFO_FILE)
    if os.path.exists(info_file):
        with open(info_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'models': []}

def save_models_info(info):
    """保存模型信息"""
    info_file = os.path.join(current_app.static_folder, MODELS_INFO_FILE)
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=4)

def get_model_comparison():
    """获取模型比较数据"""
    # 从项目根目录读取文件
    comparison_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), MODEL_COMPARISON_FILE)
    if os.path.exists(comparison_file):
        with open(comparison_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

@model_bp.route('/api/models', methods=['GET'])
def get_models():
    """获取所有模型列表"""
    info = get_models_info()
    return jsonify({
        'status': 'success',
        'data': info['models']
    })

@model_bp.route('/api/models', methods=['POST'])
def upload_model():
    """上传模型"""
    if 'model' not in request.files:
        return jsonify({
            'status': 'error',
            'message': '未上传模型文件'
        }), 400
    
    model_file = request.files['model']
    if not model_file or not allowed_file(model_file.filename):
        return jsonify({
            'status': 'error',
            'message': '不支持的文件格式，仅支持.pt和.pth格式'
        }), 400
    
    model_name = secure_filename(request.form.get('name', model_file.filename))
    
    # 创建模型存储目录
    models_dir = os.path.join(current_app.static_folder, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # 保存模型文件，保持原始扩展名
    model_path = os.path.join(models_dir, model_name)
    model_file.save(model_path)
    
    # 更新模型信息
    info = get_models_info()
    info['models'].append({
        'name': model_name,
        'path': f'models/{model_name}',
        'uploaded_at': datetime.now().isoformat(),
        'map': None  # 初始mAP值为None
    })
    save_models_info(info)
    
    return jsonify({
        'status': 'success',
        'message': '模型上传成功',
        'data': {
            'name': model_name,
            'uploaded_at': datetime.now().isoformat()
        }
    })

@model_bp.route('/api/models/<model_name>', methods=['DELETE'])
def delete_model(model_name):
    """删除模型"""
    model_name = secure_filename(model_name)
    models_dir = os.path.join(current_app.static_folder, 'models')
    model_path = os.path.join(models_dir, model_name)
    
    # 删除模型文件
    if os.path.exists(model_path):
        os.remove(model_path)
    
    # 更新模型信息
    info = get_models_info()
    info['models'] = [m for m in info['models'] if m['name'] != model_name]
    save_models_info(info)
    
    return jsonify({
        'status': 'success',
        'message': '模型删除成功'
    })

@model_bp.route('/api/models/<model_name>/evaluate', methods=['POST'])
def evaluate_model(model_name):
    """评估模型"""
    model_name = secure_filename(model_name)
    models_dir = os.path.join(current_app.static_folder, 'models')
    model_path = os.path.join(models_dir, model_name)
    
    if not os.path.exists(model_path):
        return jsonify({
            'status': 'error',
            'message': '模型不存在'
        }), 404
    
    # 从model_comparison.json中获取mAP结果
    comparison_data = get_model_comparison()
    
    # 检查模型是否在比较数据中
    if model_name not in comparison_data:
        return jsonify({
            'status': 'error',
            'message': '未找到模型的评估结果'
        }), 404
    
    # 获取模型的评估指标
    model_metrics = comparison_data[model_name]
    model_map = model_metrics.get('mAP', 0) * 100  # 转换为百分比
    model_map_50 = model_metrics.get('mAP_50', 0) * 100  # 转换为百分比
    model_map_75 = model_metrics.get('mAP_75', 0) * 100  # 转换为百分比
    model_map_s = model_metrics.get('mAP_s', 0) * 100  # 转换为百分比
    model_map_m = model_metrics.get('mAP_m', 0) * 100  # 转换为百分比
    model_map_l = model_metrics.get('mAP_l', 0) * 100  # 转换为百分比
    
    # 更新模型信息中的mAP值
    info = get_models_info()
    for model in info['models']:
        if model['name'] == model_name:
            model['map'] = model_map
            break
    save_models_info(info)
    
    # 返回评估结果
    return jsonify({
        'status': 'success',
        'message': '模型评估完成',
        'data': {
            'metrics': {
                'map': model_map,
                'map_50': model_map_50,
                'map_75': model_map_75,
                'map_s': model_map_s,
                'map_m': model_map_m,
                'map_l': model_map_l
            }
        }
    })

@model_bp.route('/api/model-comparison', methods=['GET'])
def get_model_comparison_data():
    """获取模型比较数据"""
    try:
        comparison_data = get_model_comparison()
        return jsonify({
            'status': 'success',
            'data': comparison_data
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'获取模型比较数据失败: {str(e)}'
        }), 500

@model_bp.route('/detect', methods=['POST'])
def detect():
    """执行目标检测"""
    try:
        # 获取请求数据
        model_name = request.form.get('model')
        image_file = request.files.get('image')
        text = request.form.get('text')

        if not model_name or not image_file or not text:
            return jsonify({
                'status': 'error',
                'message': '缺少必要参数'
            }), 400

        # 获取模型信息
        models_info = get_models_info()
        model_info = next((m for m in models_info.get('models', []) if m['name'] == model_name), None)
        
        if not model_info:
            return jsonify({
                'status': 'error',
                'message': '模型不存在'
            }), 404

        # 创建临时目录
        temp_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], 'temp')
        os.makedirs(temp_dir, exist_ok=True)

        # 保存上传的图片
        image_filename = f'{uuid.uuid4()}.jpg'
        image_path = os.path.join(temp_dir, image_filename)
        image_file.save(image_path)

        try:
            # 根据模型名称确定配置文件和模型路径
            if model_name == 'YOLO-World':
                config_path = os.path.join(BACKEND_DIR, 'configs/finetune_dior/yolo_world_v2_s_dior_800x800_fixed.py')
                model_path = os.path.join(BACKEND_DIR, 'checkpoints/YOLO-World-v1/best_coco_bbox_mAP_epoch_40.pth')
            elif model_name == 'YOLO-World-v1':
                config_path = os.path.join(BACKEND_DIR, 'configs/finetune_dior/yolo_world_v2_s_dior_fpn_ablation1.py')
                model_path = os.path.join(BACKEND_DIR, 'checkpoints/YOLO-World-v1/best_coco_bbox_mAP_epoch_40.pth')
            elif model_name == 'YOLO-World-v2':
                config_path = os.path.join(BACKEND_DIR, 'configs/finetune_dior/yolo_world_v2_s_dior_fpn_enhanced_v2.py')
                model_path = os.path.join(BACKEND_DIR, 'checkpoints/YOLO-World-v2/best_coco_bbox_mAP_epoch_40.pth')
            else:
                return jsonify({
                    'status': 'error',
                    'message': f'不支持的模型: {model_name}'
                }), 400

            output_dir = os.path.join(temp_dir, 'outputs')
            os.makedirs(output_dir, exist_ok=True)
            
            # 构建命令
            cmd = [
                'python',
                os.path.join(BACKEND_DIR, 'image_demo.py'),
                config_path,
                model_path,
                image_path,
                text,
                '--output-dir', output_dir,
                '--threshold', '0.3',
                '--topk', '100'
            ]

            # 执行推理命令
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                cwd=BACKEND_DIR
            )

            # 获取输出图片路径
            output_image = os.path.join(output_dir, os.path.basename(image_path))
            
            if os.path.exists(output_image):
                # 将图片转换为base64
                with open(output_image, 'rb') as f:
                    image_base64 = base64.b64encode(f.read()).decode('utf-8')
                
                # 解析检测结果
                detections = []
                for line in result.stdout.split('\n'):
                    if 'class_id' in line and 'confidence' in line:
                        try:
                            # 解析输出中的检测结果
                            parts = line.split(',')
                            class_id = int(parts[0].split(':')[1].strip())
                            confidence = float(parts[1].split(':')[1].strip())
                            detections.append({
                                'class': text.split(',')[class_id].strip(),
                                'confidence': confidence
                            })
                        except:
                            continue

                return jsonify({
                    'status': 'success',
                    'message': '检测完成',
                    'data': {
                        'detections': detections,
                        'result_image': f'data:image/jpeg;base64,{image_base64}'
                    }
                })
            else:
                return jsonify({
                    'status': 'error',
                    'message': '未生成检测结果图片'
                }), 500

        except subprocess.CalledProcessError as e:
            return jsonify({
                'status': 'error',
                'message': f'检测失败: {e.stderr}'
            }), 500
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'检测失败: {str(e)}'
            }), 500
        finally:
            # 清理临时文件
            if os.path.exists(image_path):
                os.remove(image_path)
            if os.path.exists(output_dir):
                import shutil
                shutil.rmtree(output_dir)

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'处理请求失败: {str(e)}'
        }), 500 



