import os

# 基础路径配置
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
DATASET_FOLDER = os.path.join(UPLOAD_FOLDER, 'datasets')

# 允许上传的文件类型
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tif', 'tiff'}
ALLOWED_ANNOTATION_EXTENSIONS = {'xml', 'json'}

# 数据集类型
DATASET_TYPES = {
    'optical': '光学图像',
    'sar': 'SAR图像',
    'infrared': '红外图像',
    'multimodal': '多模态混合'
}

# 标注格式
ANNOTATION_FORMATS = {
    'VOC': 'PASCAL VOC (XML)',
    'COCO': 'COCO (JSON)'
}

# 目标类别
OBJECT_CLASSES = {
    'vehicle': '车辆',
    'building': '建筑',
    'aircraft': '飞机',
    'ship': '船舶',
    'other': '其他'
}

# 数据集状态
DATASET_STATUS = {
    'uploading': '上传中',
    'processing': '处理中',
    'completed': '已完成',
    'error': '错误'
}

# 分页配置
ITEMS_PER_PAGE = 10 