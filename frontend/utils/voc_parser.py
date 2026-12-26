import os
import xml.etree.ElementTree as ET
import json
from collections import Counter
from typing import Dict, List

def parse_voc_xml(xml_path: str) -> List[str]:
    """解析单个VOC格式的XML文件，返回包含的类别列表"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    classes = []
    
    for obj in root.findall('object'):
        class_name = obj.find('name').text
        classes.append(class_name)
    
    return classes

def generate_class_distribution(dataset_path: str, split: str) -> Dict[str, int]:
    """
    生成数据集中各类别的分布统计
    
    Args:
        dataset_path: 数据集根目录路径
        split: 数据集分割（train/val/test）
    
    Returns:
        Dict[str, int]: 类别分布统计
    """
    annotations_path = os.path.join(dataset_path, 'Annotations')
    imagesets_path = os.path.join(dataset_path, 'ImageSets', 'Main')
    split_file = os.path.join(imagesets_path, f'{split}.txt')
    
    if not os.path.exists(split_file):
        return {}
    
    # 读取分割文件中的图片ID列表
    with open(split_file, 'r') as f:
        image_ids = [line.strip() for line in f.readlines()]
    
    all_classes = []
    for image_id in image_ids:
        xml_path = os.path.join(annotations_path, f'{image_id}.xml')
        if os.path.exists(xml_path):
            classes = parse_voc_xml(xml_path)
            all_classes.extend(classes)
    
    # 统计各类别数量
    class_distribution = Counter(all_classes)
    
    return dict(class_distribution)

def generate_distribution_json(dataset_path: str) -> None:
    """
    为train/val/test生成类别分布JSON文件
    
    Args:
        dataset_path: 数据集根目录路径
    """
    splits = ['train', 'val', 'test']
    
    for split in splits:
        distribution = generate_class_distribution(dataset_path, split)
        if distribution:
            output_file = os.path.join(dataset_path, f'{split}_distribution.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(distribution, f, ensure_ascii=False, indent=4) 