import psutil
import platform
import subprocess
from datetime import datetime
import os
import json

class SystemMonitor:
    def __init__(self, dataset_folder):
        self.dataset_folder = dataset_folder
        self.recent_activities = []
        self.max_activities = 20
        self.activities_file = os.path.join('static', 'data', 'activities.json')
        self._load_activities()

    def _load_activities(self):
        """加载最近活动记录"""
        try:
            if os.path.exists(self.activities_file):
                with open(self.activities_file, 'r', encoding='utf-8') as f:
                    self.recent_activities = json.load(f)
        except Exception as e:
            print(f"Error loading activities: {str(e)}")
            self.recent_activities = []

    def _save_activities(self):
        """保存最近活动记录"""
        try:
            os.makedirs(os.path.dirname(self.activities_file), exist_ok=True)
            with open(self.activities_file, 'w', encoding='utf-8') as f:
                json.dump(self.recent_activities, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"Error saving activities: {str(e)}")

    def add_activity(self, activity_type, description):
        """添加活动记录"""
        activity = {
            'type': activity_type,
            'description': description,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        self.recent_activities.insert(0, activity)
        # 只保留最近20条记录
        if len(self.recent_activities) > self.max_activities:
            self.recent_activities.pop()
        self._save_activities()

    def get_gpu_usage(self):
        """获取GPU使用率"""
        try:
            # 使用nvidia-smi命令获取GPU信息
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], 
                                capture_output=True, text=True)
            if result.returncode == 0:
                # 成功获取GPU使用率
                gpu_usage = float(result.stdout.strip())
                return round(gpu_usage, 2)
        except Exception as e:
            print(f"Error getting GPU usage: {str(e)}")
        return 0  # 如果获取失败，返回0

    def get_memory_info(self):
        """获取内存信息"""
        memory = psutil.virtual_memory()
        return {
            'percent': round(memory.percent, 2),
            'used': round(memory.used / (1024**3), 2),  # 转换为GB
            'total': round(memory.total / (1024**3), 2)  # 转换为GB
        }

    def get_disk_info(self):
        """获取磁盘信息"""
        current_dir = os.path.abspath(os.getcwd())
        disk = psutil.disk_usage(current_dir)
        return {
            'percent': round(disk.percent, 2),
            'used': round(disk.used / (1024**3), 2),  # 转换为GB
            'free': round(disk.free / (1024**3), 2)  # 转换为GB
        }

    def get_dataset_stats(self):
        """获取数据集统计信息"""
        dataset_count = 0
        total_samples = 0
        total_annotations = 0
        
        try:
            for dataset_name in os.listdir(self.dataset_folder):
                dataset_path = os.path.join(self.dataset_folder, dataset_name)
                if os.path.isdir(dataset_path):
                    dataset_count += 1
                    images_path = os.path.join(dataset_path, 'Images')
                    annotations_path = os.path.join(dataset_path, 'Annotations')
                    if os.path.exists(images_path):
                        total_samples += len([f for f in os.listdir(images_path) if os.path.isfile(os.path.join(images_path, f))])
                    if os.path.exists(annotations_path):
                        total_annotations += len([f for f in os.listdir(annotations_path) if os.path.isfile(os.path.join(annotations_path, f))])
        except Exception as e:
            print(f"Error counting datasets: {str(e)}")
            # 如果统计出错，使用默认值
            dataset_count = 0
            total_samples = 0
            total_annotations = 0

        return {
            'total_datasets': dataset_count,
            'total_samples': total_samples,
            'total_annotations': total_annotations
        }

    def get_system_info(self):
        """获取系统基本信息"""
        return {
            'platform': platform.system(),
            'python_version': platform.python_version(),
            'uptime': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def get_status(self):
        """获取完整的系统状态信息"""
        try:
            # 获取GPU使用率
            gpu_percent = self.get_gpu_usage()
            
            # 获取内存信息
            memory_info = self.get_memory_info()
            
            # 获取磁盘信息
            disk_info = self.get_disk_info()
            
            # 获取数据集统计信息
            dataset_stats = self.get_dataset_stats()
            
            # 获取系统信息
            system_info = self.get_system_info()
            
            return {
                'status': 'success',
                'data': {
                    'system': {
                        'gpu_usage': gpu_percent,
                        'memory_usage': memory_info['percent'],
                        'memory_used': f"{memory_info['used']}GB",
                        'memory_total': f"{memory_info['total']}GB",
                        'disk_usage': disk_info['percent'],
                        'disk_used': f"{disk_info['used']}GB",
                        'disk_free': f"{disk_info['free']}GB",
                        'platform': system_info['platform'],
                        'python_version': system_info['python_version'],
                        'uptime': system_info['uptime']
                    },
                    'datasets': {
                        'total_datasets': dataset_stats['total_datasets'],
                        'total_samples': dataset_stats['total_samples'],
                        'total_annotations': dataset_stats['total_annotations'],
                        'storage_used': f"{disk_info['used']}GB",
                        'storage_free': f"{disk_info['free']}GB"
                    },
                    'recent_activities': self.recent_activities
                }
            }
        except Exception as e:
            print(f"System status error: {str(e)}")
            return {
                'status': 'error',
                'message': str(e)
            } 