import os
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from utils.dataset_utils import VOCDatasetManager
import shutil
import zipfile

dataset_bp = Blueprint('dataset', __name__)

@dataset_bp.route('/api/datasets', methods=['GET'])
def get_datasets():
    """获取所有数据集列表"""
    datasets_dir = os.path.join(current_app.static_folder, 'datasets')
    datasets = []
    
    for dataset_name in os.listdir(datasets_dir):
        dataset_path = os.path.join(datasets_dir, dataset_name)
        if os.path.isdir(dataset_path):
            manager = VOCDatasetManager(dataset_path)
            datasets.append(manager.get_dataset_info())
    
    return jsonify({
        'status': 'success',
        'data': datasets
    })

@dataset_bp.route('/api/datasets/<dataset_name>', methods=['GET'])
def get_dataset_info(dataset_name):
    """获取指定数据集的详细信息"""
    dataset_path = os.path.join(current_app.static_folder, 'datasets', secure_filename(dataset_name))
    if not os.path.exists(dataset_path):
        return jsonify({
            'status': 'error',
            'message': '数据集不存在'
        }), 404
    
    manager = VOCDatasetManager(dataset_path)
    return jsonify({
        'status': 'success',
        'data': {
            'dataset_info': manager.get_dataset_info(),
            'class_names': manager.get_class_names()
        }
    })

@dataset_bp.route('/api/datasets/<dataset_name>/splits/<split_name>', methods=['GET'])
def get_split_images(dataset_name, split_name):
    """获取指定数据集划分的图像列表"""
    dataset_path = os.path.join(current_app.static_folder, 'datasets', secure_filename(dataset_name))
    if not os.path.exists(dataset_path):
        return jsonify({
            'status': 'error',
            'message': '数据集不存在'
        }), 404
    
    manager = VOCDatasetManager(dataset_path)
    image_ids = manager.get_split_images(split_name)
    
    # 获取图像详细信息
    images = []
    for image_id in image_ids:
        image_info = manager.get_image_info(image_id)
        if image_info:
            images.append(image_info)
    
    return jsonify({
        'status': 'success',
        'data': images
    })

@dataset_bp.route('/api/datasets', methods=['POST'])
def create_dataset():
    """创建新数据集"""
    if 'dataset' not in request.files:
        return jsonify({
            'status': 'error',
            'message': '未上传数据集文件'
        }), 400
    
    dataset_file = request.files['dataset']
    dataset_name = secure_filename(request.form.get('name', dataset_file.filename))
    
    # 创建目标目录
    target_dir = os.path.join(current_app.static_folder, 'datasets', dataset_name)
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir)
    
    # 保存上传的文件
    temp_zip = os.path.join(target_dir, 'temp.zip')
    dataset_file.save(temp_zip)
    
    try:
        # 创建临时目录用于解压
        temp_dir = os.path.join(target_dir, 'temp')
        os.makedirs(temp_dir)
        
        # 解压数据集
        with zipfile.ZipFile(temp_zip, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        # 查找解压后的数据集目录
        dataset_root = None
        for root, dirs, files in os.walk(temp_dir):
            if 'JPEGImages' in dirs and 'Annotations' in dirs:
                dataset_root = root
                break
        
        if dataset_root is None:
            raise ValueError("未找到有效的VOC格式数据集目录")
        
        # 导入数据集
        manager = VOCDatasetManager(target_dir)
        split_ratio = {
            'train': float(request.form.get('train_ratio', 0.7)),
            'val': float(request.form.get('val_ratio', 0.2)),
            'test': float(request.form.get('test_ratio', 0.1))
        }
        manager.import_dataset(dataset_root, split_ratio)
        
        # 验证数据集
        is_valid, errors = manager.validate_dataset()
        if not is_valid:
            shutil.rmtree(target_dir)
            return jsonify({
                'status': 'error',
                'message': '数据集验证失败',
                'errors': errors
            }), 400
        
        # 导出数据集信息
        info_file = os.path.join(target_dir, 'info.json')
        manager.export_dataset_info(info_file)
        
        return jsonify({
            'status': 'success',
            'message': '数据集创建成功',
            'data': manager.get_dataset_info()
        })
        
    except Exception as e:
        # 如果处理过程中出现错误，清理目录
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        return jsonify({
            'status': 'error',
            'message': f'处理数据集时出错: {str(e)}'
        }), 500
        
    finally:
        # 清理临时文件
        if os.path.exists(temp_zip):
            os.remove(temp_zip)
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

@dataset_bp.route('/api/datasets/<dataset_name>', methods=['DELETE'])
def delete_dataset(dataset_name):
    """删除数据集"""
    dataset_path = os.path.join(current_app.static_folder, 'datasets', secure_filename(dataset_name))
    if not os.path.exists(dataset_path):
        return jsonify({
            'status': 'error',
            'message': '数据集不存在'
        }), 404
    
    shutil.rmtree(dataset_path)
    
    return jsonify({
        'status': 'success',
        'message': '数据集删除成功'
    })

@dataset_bp.route('/api/datasets/<dataset_name>/validate', methods=['POST'])
def validate_dataset(dataset_name):
    """验证数据集"""
    dataset_path = os.path.join(current_app.static_folder, 'datasets', secure_filename(dataset_name))
    if not os.path.exists(dataset_path):
        return jsonify({
            'status': 'error',
            'message': '数据集不存在'
        }), 404
    
    manager = VOCDatasetManager(dataset_path)
    is_valid, errors = manager.validate_dataset()
    
    return jsonify({
        'status': 'success',
        'data': {
            'is_valid': is_valid,
            'errors': errors
        }
    }) 