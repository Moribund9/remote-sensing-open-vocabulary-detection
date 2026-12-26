#!/usr/bin/env python3
"""
DIOR数据集转换工具
将DIOR-VOC格式转换为YOLO-World训练所需的格式
"""

import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import argparse
from tqdm import tqdm

# DIOR数据集的20个类别
DIOR_CLASSES = [
    'airplane', 'airport', 'baseballfield', 'basketballcourt', 'bridge',
    'chimney', 'dam', 'Expressway-Service-area', 'Expressway-toll-station',
    'golffield', 'groundtrackfield', 'harbor', 'overpass', 'ship',
    'stadium', 'storagetank', 'tenniscourt', 'trainstation', 'vehicle',
    'windmill'
]

def parse_xml_annotation(xml_file):
    """解析VOC格式的XML标注文件"""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    # 获取图像信息
    img_info = {
        'filename': root.find('filename').text,
        'width': int(root.find('size/width').text),
        'height': int(root.find('size/height').text),
        'depth': int(root.find('size/depth').text)
    }
    
    # 获取所有目标
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in DIOR_CLASSES:
            continue
            
        bbox = obj.find('bndbox')
        xmin = int(float(bbox.find('xmin').text))
        ymin = int(float(bbox.find('ymin').text))
        xmax = int(float(bbox.find('xmax').text))
        ymax = int(float(bbox.find('ymax').text))
        
        # 检查边界框是否有效
        if xmax > xmin and ymax > ymin:
            objects.append({
                'name': name,
                'bbox': [xmin, ymin, xmax, ymax],
                'difficult': int(obj.find('difficult').text if obj.find('difficult') is not None else 0)
            })
    
    return img_info, objects

def create_coco_format(data_root, output_file, split='train'):
    """将DIOR数据集转换为COCO格式"""
    
    # 初始化COCO格式数据结构
    coco_data = {
        'info': {
            'description': 'DIOR Dataset in COCO format',
            'version': '1.0',
            'year': 2024,
        },
        'licenses': [],
        'images': [],
        'annotations': [],
        'categories': []
    }
    
    # 添加类别信息
    for i, class_name in enumerate(DIOR_CLASSES):
        coco_data['categories'].append({
            'id': i + 1,
            'name': class_name,
            'supercategory': 'object'
        })
    
    # 创建类别名称到ID的映射
    class_to_id = {name: i + 1 for i, name in enumerate(DIOR_CLASSES)}
    
    # 读取图像列表
    image_sets_file = os.path.join(data_root, 'ImageSets', 'Main', f'{split}.txt')
    if not os.path.exists(image_sets_file):
        print(f"警告: {image_sets_file} 不存在！")
        return
    
    with open(image_sets_file, 'r') as f:
        image_names = [line.strip() for line in f.readlines()]
    
    annotation_id = 1
    
    # 处理每张图像
    for img_id, img_name in enumerate(tqdm(image_names, desc=f"Processing {split} set")):
        xml_file = os.path.join(data_root, 'Annotations', f'{img_name}.xml')
        
        if not os.path.exists(xml_file):
            print(f"警告: {xml_file} 不存在！")
            continue
        
        # 解析XML标注
        img_info, objects = parse_xml_annotation(xml_file)
        
        # 添加图像信息
        coco_data['images'].append({
            'id': img_id + 1,
            'file_name': f'{img_name}.jpg',
            'width': img_info['width'],
            'height': img_info['height']
        })
        
        # 添加标注信息
        for obj in objects:
            bbox = obj['bbox']
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height
            
            coco_data['annotations'].append({
                'id': annotation_id,
                'image_id': img_id + 1,
                'category_id': class_to_id[obj['name']],
                'bbox': [bbox[0], bbox[1], width, height],  # COCO格式: [x, y, w, h]
                'area': area,
                'iscrowd': 0,
                'difficult': obj['difficult']
            })
            annotation_id += 1
    
    # 保存COCO格式的标注文件
    with open(output_file, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"转换完成！共处理 {len(coco_data['images'])} 张图像，{len(coco_data['annotations'])} 个标注")
    print(f"输出文件: {output_file}")

def generate_class_texts():
    """生成YOLO-World所需的类别文本文件"""
    class_texts = []
    
    # DIOR类别的文本描述（可以包含同义词）
    class_text_mapping = {
        'airplane': ['airplane', 'aircraft', 'plane'],
        'airport': ['airport', 'airfield', 'airstrip'],
        'baseballfield': ['baseball field', 'baseball diamond'],
        'basketballcourt': ['basketball court'],
        'bridge': ['bridge', 'overpass'],
        'chimney': ['chimney', 'smokestack'],
        'dam': ['dam', 'reservoir'],
        'Expressway-Service-area': ['expressway service area', 'service area'],
        'Expressway-toll-station': ['expressway toll station', 'toll station'],
        'golffield': ['golf course', 'golf field'],
        'groundtrackfield': ['ground track field', 'track field', 'stadium'],
        'harbor': ['harbor', 'port', 'wharf'],
        'overpass': ['overpass', 'flyover'],
        'ship': ['ship', 'vessel', 'boat'],
        'stadium': ['stadium', 'sports stadium'],
        'storagetank': ['storage tank', 'tank'],
        'tenniscourt': ['tennis court'],
        'trainstation': ['train station', 'railway station'],
        'vehicle': ['vehicle', 'car', 'automobile'],
        'windmill': ['windmill', 'wind turbine']
    }
    
    for class_name in DIOR_CLASSES:
        class_texts.append(class_text_mapping.get(class_name, [class_name]))
    
    return class_texts

def main():
    parser = argparse.ArgumentParser(description='Convert DIOR dataset to YOLO-World format')
    parser.add_argument('--data_root', type=str,default='../../data/DIOR-VOC/VOC2007',
                        help='Root directory of DIOR dataset')
    parser.add_argument('--output_dir', type=str, default='../../data/DIOR_converted',
                        help='Output directory for converted files')
    
    args = parser.parse_args()
    
    data_root = args.data_root
    output_dir = args.output_dir
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'annotations'), exist_ok=True)
    
    # 转换训练集和验证集
    for split in ['train', 'val', 'test']:
        if split == 'test':
            continue  # 跳过测试集，因为它通常没有标注
            
        output_file = os.path.join(output_dir, 'annotations', f'{split}.json')
        create_coco_format(data_root, output_file, split)
    
    # 生成类别文本文件
    class_texts = generate_class_texts()
    class_text_file = os.path.join(output_dir, 'dior_class_texts.json')
    with open(class_text_file, 'w') as f:
        json.dump(class_texts, f, indent=2, ensure_ascii=False)
    
    print(f"类别文本文件已保存到: {class_text_file}")
    print("转换完成！")

if __name__ == '__main__':
    main() 