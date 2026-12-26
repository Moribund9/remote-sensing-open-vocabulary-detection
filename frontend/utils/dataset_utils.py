import os
import shutil
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple
import json

class VOCDatasetManager:
    def __init__(self, dataset_root: str):
        """
        初始化VOC数据集管理器
        
        Args:
            dataset_root: 数据集根目录
        """
        self.dataset_root = dataset_root
        self.main_dir = os.path.join(dataset_root, 'ImageSets', 'Main')
        self.images_dir = os.path.join(dataset_root, 'JPEGImages')
        self.annotations_dir = os.path.join(dataset_root, 'Annotations')
        
        # 确保必要的目录存在
        os.makedirs(self.main_dir, exist_ok=True)
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.annotations_dir, exist_ok=True)

    def get_dataset_info(self) -> Dict:
        """
        获取数据集信息
        
        Returns:
            包含数据集信息的字典
        """
        info = {
            'name': os.path.basename(self.dataset_root),
            'total_images': len(os.listdir(self.images_dir)),
            'total_annotations': len(os.listdir(self.annotations_dir)),
            'splits': {}
        }
        
        # 获取数据集划分信息
        for split_file in os.listdir(self.main_dir):
            if split_file.endswith('.txt'):
                split_name = os.path.splitext(split_file)[0]
                with open(os.path.join(self.main_dir, split_file), 'r') as f:
                    image_ids = [line.strip() for line in f.readlines()]
                info['splits'][split_name] = len(image_ids)
        
        return info

    def get_class_names(self) -> List[str]:
        """
        从标注文件中获取所有类别名称
        
        Returns:
            类别名称列表
        """
        class_names = set()
        for xml_file in os.listdir(self.annotations_dir):
            if xml_file.endswith('.xml'):
                tree = ET.parse(os.path.join(self.annotations_dir, xml_file))
                root = tree.getroot()
                for obj in root.findall('object'):
                    class_name = obj.find('name').text
                    class_names.add(class_name)
        return sorted(list(class_names))

    def get_split_images(self, split_name: str) -> List[str]:
        """
        获取指定划分的图像ID列表
        
        Args:
            split_name: 划分名称（如'train', 'val', 'test'）
            
        Returns:
            图像ID列表
        """
        split_file = os.path.join(self.main_dir, f'{split_name}.txt')
        if not os.path.exists(split_file):
            return []
        
        with open(split_file, 'r') as f:
            return [line.strip() for line in f.readlines()]

    def get_image_info(self, image_id: str) -> Dict:
        """
        获取指定图像的详细信息
        
        Args:
            image_id: 图像ID
            
        Returns:
            包含图像信息的字典
        """
        image_path = os.path.join(self.images_dir, f'{image_id}.jpg')
        annotation_path = os.path.join(self.annotations_dir, f'{image_id}.xml')
        
        if not os.path.exists(image_path) or not os.path.exists(annotation_path):
            return None
        
        # 解析XML文件
        tree = ET.parse(annotation_path)
        root = tree.getroot()
        
        # 获取图像尺寸
        size = root.find('size')
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        
        # 获取标注信息
        objects = []
        for obj in root.findall('object'):
            bbox = obj.find('bndbox')
            objects.append({
                'class': obj.find('name').text,
                'bbox': {
                    'xmin': int(bbox.find('xmin').text),
                    'ymin': int(bbox.find('ymin').text),
                    'xmax': int(bbox.find('xmax').text),
                    'ymax': int(bbox.find('ymax').text)
                }
            })
        
        return {
            'id': image_id,
            'width': width,
            'height': height,
            'objects': objects,
            'path': image_path
        }

    def create_split(self, split_name: str, image_ids: List[str]):
        """
        创建数据集划分
        
        Args:
            split_name: 划分名称
            image_ids: 图像ID列表
        """
        split_file = os.path.join(self.main_dir, f'{split_name}.txt')
        with open(split_file, 'w') as f:
            for image_id in image_ids:
                f.write(f'{image_id}\n')

    def import_dataset(self, source_dir: str, split_ratio: Dict[str, float] = None):
        """
        导入VOC格式数据集
        
        Args:
            source_dir: 源数据集目录
            split_ratio: 数据集划分比例，如 {'train': 0.7, 'val': 0.2, 'test': 0.1}
        """
        if split_ratio is None:
            split_ratio = {'train': 0.7, 'val': 0.2, 'test': 0.1}
        
        # 复制图像和标注文件
        source_images = os.path.join(source_dir, 'JPEGImages')
        source_annotations = os.path.join(source_dir, 'Annotations')
        
        # 确保目标目录存在
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.annotations_dir, exist_ok=True)
        
        # 复制图像文件
        if os.path.exists(source_images):
            for file in os.listdir(source_images):
                if file.endswith('.jpg'):
                    src_path = os.path.join(source_images, file)
                    dst_path = os.path.join(self.images_dir, file)
                    if os.path.exists(src_path):
                        shutil.copy2(src_path, dst_path)
        
        # 复制标注文件
        if os.path.exists(source_annotations):
            for file in os.listdir(source_annotations):
                if file.endswith('.xml'):
                    src_path = os.path.join(source_annotations, file)
                    dst_path = os.path.join(self.annotations_dir, file)
                    if os.path.exists(src_path):
                        shutil.copy2(src_path, dst_path)
        
        # 获取所有图像ID（确保图像和标注文件都存在）
        image_ids = []
        for file in os.listdir(self.images_dir):
            if file.endswith('.jpg'):
                image_id = os.path.splitext(file)[0]
                xml_file = os.path.join(self.annotations_dir, f'{image_id}.xml')
                if os.path.exists(xml_file):
                    image_ids.append(image_id)
        
        total_images = len(image_ids)
        if total_images == 0:
            raise ValueError("没有找到有效的图像和标注文件对")
        
        # 随机打乱图像ID
        import random
        random.shuffle(image_ids)
        
        # 根据比例划分数据集
        start_idx = 0
        for split_name, ratio in split_ratio.items():
            end_idx = start_idx + int(total_images * ratio)
            if end_idx > start_idx:  # 确保至少有一个样本
                self.create_split(split_name, image_ids[start_idx:end_idx])
            start_idx = end_idx

    def export_dataset_info(self, output_file: str):
        """
        导出数据集信息到JSON文件
        
        Args:
            output_file: 输出文件路径
        """
        info = {
            'dataset_info': self.get_dataset_info(),
            'class_names': self.get_class_names(),
            'splits': {
                split_name: self.get_split_images(split_name)
                for split_name in ['train', 'val', 'test']
            }
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=4)

    def validate_dataset(self) -> Tuple[bool, List[str]]:
        """
        验证数据集的完整性
        
        Returns:
            (是否有效, 错误信息列表)
        """
        errors = []
        
        # 检查必要的目录
        for dir_path in [self.images_dir, self.annotations_dir, self.main_dir]:
            if not os.path.exists(dir_path):
                errors.append(f"目录不存在: {dir_path}")
        
        # 检查图像和标注文件是否匹配
        image_ids = {os.path.splitext(f)[0] for f in os.listdir(self.images_dir) if f.endswith('.jpg')}
        annotation_ids = {os.path.splitext(f)[0] for f in os.listdir(self.annotations_dir) if f.endswith('.xml')}
        
        if image_ids != annotation_ids:
            missing_images = annotation_ids - image_ids
            missing_annotations = image_ids - annotation_ids
            if missing_images:
                errors.append(f"缺少图像文件: {missing_images}")
            if missing_annotations:
                errors.append(f"缺少标注文件: {missing_annotations}")
        
        # 检查数据集划分文件
        for split_name in ['train', 'val', 'test']:
            split_file = os.path.join(self.main_dir, f'{split_name}.txt')
            if not os.path.exists(split_file):
                errors.append(f"缺少划分文件: {split_file}")
            else:
                with open(split_file, 'r') as f:
                    split_ids = {line.strip() for line in f.readlines()}
                invalid_ids = split_ids - image_ids
                if invalid_ids:
                    errors.append(f"划分文件 {split_name}.txt 包含无效的图像ID: {invalid_ids}")
        
        return len(errors) == 0, errors 