import os
import json
import shutil
from datetime import datetime
from config import DATASET_FOLDER, DATASET_STATUS

class Dataset:
    def __init__(self, name, dataset_type, annotation_format):
        self.name = name
        self.type = dataset_type
        self.annotation_format = annotation_format
        self.created_at = datetime.now()
        self.status = DATASET_STATUS['uploading']
        self.sample_count = 0
        self.annotated_count = 0
        self.class_distribution = {}
        
        # 创建数据集目录
        self.dataset_path = os.path.join(DATASET_FOLDER, self.name)
        self.images_path = os.path.join(self.dataset_path, 'images')
        self.annotations_path = os.path.join(self.dataset_path, 'annotations')
        self._create_directories()
        
    def _create_directories(self):
        """创建数据集相关目录"""
        os.makedirs(self.images_path, exist_ok=True)
        os.makedirs(self.annotations_path, exist_ok=True)
        
    def save_metadata(self):
        """保存数据集元数据"""
        metadata = {
            'name': self.name,
            'type': self.type,
            'annotation_format': self.annotation_format,
            'created_at': self.created_at.isoformat(),
            'status': self.status,
            'sample_count': self.sample_count,
            'annotated_count': self.annotated_count,
            'class_distribution': self.class_distribution
        }
        
        metadata_path = os.path.join(self.dataset_path, 'metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)
            
    @classmethod
    def load_metadata(cls, dataset_name):
        """加载数据集元数据"""
        metadata_path = os.path.join(DATASET_FOLDER, dataset_name, 'metadata.json')
        if not os.path.exists(metadata_path):
            return None
            
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            
        dataset = cls(metadata['name'], metadata['type'], metadata['annotation_format'])
        dataset.created_at = datetime.fromisoformat(metadata['created_at'])
        dataset.status = metadata['status']
        dataset.sample_count = metadata['sample_count']
        dataset.annotated_count = metadata['annotated_count']
        dataset.class_distribution = metadata['class_distribution']
        return dataset
        
    @staticmethod
    def get_all_datasets():
        """获取所有数据集信息"""
        datasets = []
        if not os.path.exists(DATASET_FOLDER):
            return datasets
            
        for dataset_name in os.listdir(DATASET_FOLDER):
            dataset = Dataset.load_metadata(dataset_name)
            if dataset:
                datasets.append(dataset)
        return datasets
        
    def add_sample(self, image_file, annotation_file=None):
        """添加样本到数据集"""
        # 保存图像文件
        image_name = os.path.basename(image_file)
        shutil.copy2(image_file, os.path.join(self.images_path, image_name))
        self.sample_count += 1
        
        # 保存标注文件（如果有）
        if annotation_file:
            annotation_name = os.path.basename(annotation_file)
            shutil.copy2(annotation_file, os.path.join(self.annotations_path, annotation_name))
            self.annotated_count += 1
            
        # 更新元数据
        self.save_metadata()
        
    def update_status(self, status):
        """更新数据集状态"""
        if status in DATASET_STATUS:
            self.status = DATASET_STATUS[status]
            self.save_metadata()
            
    def delete(self):
        """删除数据集"""
        if os.path.exists(self.dataset_path):
            shutil.rmtree(self.dataset_path)
            
    def get_sample_preview(self, start_idx=0, count=10):
        """获取数据集样本预览"""
        samples = []
        image_files = os.listdir(self.images_path)[start_idx:start_idx + count]
        
        for image_file in image_files:
            image_path = os.path.join(self.images_path, image_file)
            annotation_file = os.path.splitext(image_file)[0] + \
                            ('.xml' if self.annotation_format == 'VOC' else '.json')
            annotation_path = os.path.join(self.annotations_path, annotation_file)
            
            sample = {
                'image': image_path,
                'has_annotation': os.path.exists(annotation_path)
            }
            samples.append(sample)
            
        return samples
        
    def analyze_class_distribution(self):
        """分析数据集类别分布"""
        self.class_distribution = {}
        annotation_files = os.listdir(self.annotations_path)
        
        for annotation_file in annotation_files:
            annotation_path = os.path.join(self.annotations_path, annotation_file)
            
            if self.annotation_format == 'VOC':
                self._analyze_voc_annotation(annotation_path)
            else:
                self._analyze_coco_annotation(annotation_path)
                
        self.save_metadata()
        
    def _analyze_voc_annotation(self, annotation_path):
        """分析VOC格式标注文件"""
        import xml.etree.ElementTree as ET
        
        tree = ET.parse(annotation_path)
        root = tree.getroot()
        
        for obj in root.findall('.//object'):
            class_name = obj.find('name').text
            self.class_distribution[class_name] = \
                self.class_distribution.get(class_name, 0) + 1
                
    def _analyze_coco_annotation(self, annotation_path):
        """分析COCO格式标注文件"""
        with open(annotation_path, 'r') as f:
            data = json.load(f)
            
        for annotation in data['annotations']:
            category_id = annotation['category_id']
            category_name = next(
                (cat['name'] for cat in data['categories'] if cat['id'] == category_id),
                'unknown'
            )
            self.class_distribution[category_name] = \
                self.class_distribution.get(category_name, 0) + 1 