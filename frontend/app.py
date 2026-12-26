from flask import Flask, render_template, request, jsonify, send_from_directory, current_app
import os
import sys
import shutil
from datetime import datetime

# Make the model package available when the app is started from frontend/.
BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)
import json
from utils.system_monitor import SystemMonitor
from routes.dataset_routes import dataset_bp
from routes.model_routes import model_bp
from routes.detection_routes import detection_bp

app = Flask(__name__)

# Keep runtime data outside the source tree by default.
FRONTEND_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNTIME_ROOT = os.getenv('RUNTIME_ROOT', os.path.join(FRONTEND_ROOT, 'runtime'))
app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', os.path.join(RUNTIME_ROOT, 'uploads'))
app.config['DATASET_FOLDER'] = os.getenv('DATASET_FOLDER', os.path.join(RUNTIME_ROOT, 'datasets'))
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 * 1024  # 16GB

# 确保必要的目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['DATASET_FOLDER'], exist_ok=True)
os.makedirs('static/results', exist_ok=True)

# 创建系统监控实例
system_monitor = SystemMonitor(app.config['DATASET_FOLDER'])

# 注册蓝图，不设置 url_prefix
app.register_blueprint(dataset_bp)
app.register_blueprint(model_bp)
app.register_blueprint(detection_bp)

@app.route('/')
def index():
    # 添加页面访问活动记录
    system_monitor.add_activity('page_view', '访问系统概览页面')
    return render_template('index.html', active_page='index')

@app.route('/dataset')
def dataset():
    system_monitor.add_activity('page_view', '访问数据集管理页面')
    return render_template('dataset.html', active_page='dataset')

@app.route('/data-processing')
def data_processing():
    system_monitor.add_activity('page_view', '访问数据预处理页面')
    return render_template('data-processing.html', active_page='data_processing')

@app.route('/detection')
def detection():
    system_monitor.add_activity('page_view', '访问目标检测页面')
    return render_template('detection.html', active_page='detection')

@app.route('/evaluation')
def evaluation():
    system_monitor.add_activity('page_view', '访问性能评估页面')
    return render_template('evaluation.html', active_page='evaluation')

@app.route('/api/system-status')
def get_system_status():
    """获取系统状态信息"""
    try:
        status = system_monitor.get_status()
        return jsonify(status)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':

    
    app.run(debug=os.getenv('FLASK_DEBUG', '0') == '1', port=int(os.getenv('FLASK_PORT', '5000'))) 

