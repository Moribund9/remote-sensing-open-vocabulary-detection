// 全局变量
let uploadFiles = new Map(); // 存储待上传的文件

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', function() {
    initializeUploader();
    initializeEventListeners();
    refreshDatasetList(); // 初始加载数据集列表
});

// 初始化上传器
function initializeUploader() {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    
    // 点击上传区域触发文件选择
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });
    
    // 处理文件选择
    fileInput.addEventListener('change', handleFileSelect);
    
    // 处理拖放事件
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        handleFileDrop(e.dataTransfer.items);
    });
}

// 初始化事件监听器
function initializeEventListeners() {
    // 表单提交
    document.getElementById('uploadForm').addEventListener('submit', handleFormSubmit);
    
    // 取消上传
    document.getElementById('cancelUpload').addEventListener('click', handleCancelUpload);
}

// 处理文件选择
function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        processFiles(files);
    }
}

// 处理文件拖放
function handleFileDrop(items) {
    const files = [];
    for (let i = 0; i < items.length; i++) {
        const item = items[i];
        if (item.kind === 'file') {
            const entry = item.webkitGetAsEntry();
            if (entry) {
                traverseFileTree(entry, files);
            }
        }
    }
    if (files.length > 0) {
        processFiles(files);
    }
}

// 遍历文件树
function traverseFileTree(item, files) {
    if (item.isFile) {
        item.file(file => {
            files.push(file);
        });
    } else if (item.isDirectory) {
        const dirReader = item.createReader();
        dirReader.readEntries(entries => {
            entries.forEach(entry => {
                traverseFileTree(entry, files);
            });
        });
    }
}

// 处理文件
function processFiles(files) {
    const fileList = document.getElementById('fileList');
    const selectedFiles = document.getElementById('selectedFiles');
    
    fileList.classList.remove('d-none');
    selectedFiles.innerHTML = '';
    
    // 清空之前的文件
    uploadFiles.clear();
    
    // 检查是否包含VOC格式的必要文件
    let hasVocStructure = false;
    let hasImageSets = false;
    let hasMain = false;
    
    // 处理新文件
    Array.from(files).forEach(file => {
        const path = file.webkitRelativePath || file.name;
        
        // 检查VOC格式结构
        if (path.includes('ImageSets/Main/')) {
            hasImageSets = true;
            hasMain = true;
        }
        
        // 只处理图像和标注文件
        if (isValidFile(file)) {
            uploadFiles.set(path, file);
            
            // 创建文件项
            const fileItem = createFileItem(file);
            selectedFiles.appendChild(fileItem);
        }
    });
    
    // 更新文件计数
    updateFileCount();
    
    // 检查VOC格式
    if (hasImageSets && hasMain) {
        showToast('info', '检测到VOC格式数据集', '将使用ImageSets/Main目录下的划分文件进行自动划分');
    } else {
        showToast('warning', '未检测到标准VOC格式', '请确保数据集包含ImageSets/Main目录及其划分文件');
    }
}

// 创建文件项
function createFileItem(file) {
    const div = document.createElement('div');
    div.className = 'file-item';
    
    const icon = document.createElement('i');
    icon.className = `file-icon fas ${getFileIcon(file)}`;
    
    const info = document.createElement('div');
    info.className = 'file-info';
    
    const name = document.createElement('div');
    name.className = 'file-name';
    name.textContent = file.webkitRelativePath || file.name;
    
    const size = document.createElement('div');
    size.className = 'file-size';
    size.textContent = formatFileSize(file.size);
    
    info.appendChild(name);
    info.appendChild(size);
    
    div.appendChild(icon);
    div.appendChild(info);
    
    return div;
}

// 获取文件图标
function getFileIcon(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    switch (ext) {
        case 'jpg':
        case 'jpeg':
        case 'png':
        case 'tif':
        case 'tiff':
            return 'fa-image';
        case 'xml':
            return 'fa-file-code';
        case 'json':
            return 'fa-file-alt';
        default:
            return 'fa-file';
    }
}

// 格式化文件大小
function formatFileSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// 验证文件类型
function isValidFile(file) {
    const validTypes = [
        'image/jpeg',
        'image/png',
        'image/tiff',
        'application/xml',
        'application/json'
    ];
    return validTypes.includes(file.type);
}

// 更新文件计数
function updateFileCount() {
    const count = uploadFiles.size;
    const message = document.querySelector('.upload-message p');
    message.textContent = `已选择 ${count} 个文件`;
}

// 处理表单提交
async function handleFormSubmit(e) {
    e.preventDefault();
    
    // 验证表单
    if (!validateForm()) {
        return;
    }
    
    // 准备上传
    const formData = new FormData();
    formData.append('name', document.getElementById('datasetName').value);
    formData.append('type', document.getElementById('datasetType').value);
    formData.append('description', document.getElementById('datasetDescription').value);
    formData.append('format', document.querySelector('input[name="annotationFormat"]:checked').id);
    
    // 添加文件
    uploadFiles.forEach(file => {
        formData.append('files[]', file);
    });
    
    // 显示进度条
    const progress = document.getElementById('uploadProgress');
    const progressBar = document.getElementById('progressBar');
    const uploadStatus = document.getElementById('uploadStatus');
    progress.classList.remove('d-none');
    
    try {
        const response = await fetch('/upload_voc_dataset', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            showToast('success', '上传成功', result.message);
            
            // 更新数据集划分信息
            if (result.stats) {
                document.getElementById('trainCount').textContent = result.stats.train;
                document.getElementById('valCount').textContent = result.stats.val;
                document.getElementById('testCount').textContent = result.stats.test;
            }
            
            resetForm();
        } else {
            throw new Error(result.error || '上传失败');
        }
    } catch (error) {
        console.error('上传失败:', error);
        showToast('error', '上传失败', error.message);
    } finally {
        progress.classList.add('d-none');
        progressBar.style.width = '0%';
        uploadStatus.textContent = '准备上传...';
    }
}

// 验证表单
function validateForm() {
    const name = document.getElementById('datasetName').value;
    const type = document.getElementById('datasetType').value;
    
    if (!name) {
        showToast('warning', '请输入数据集名称');
        return false;
    }
    
    if (!type) {
        showToast('warning', '请选择数据集类型');
        return false;
    }
    
    if (uploadFiles.size === 0) {
        showToast('warning', '请选择要上传的文件');
        return false;
    }
    
    // 检查是否包含VOC格式的必要文件
    let hasVocStructure = false;
    uploadFiles.forEach((file, path) => {
        if (path.includes('ImageSets/Main/')) {
            hasVocStructure = true;
        }
    });
    
    if (!hasVocStructure) {
        showToast('warning', '未检测到VOC格式数据集', '请确保上传的数据集包含ImageSets/Main目录及其划分文件');
        return false;
    }
    
    return true;
}

// 处理取消上传
function handleCancelUpload() {
    if (confirm('确定要取消上传吗？')) {
        resetForm();
    }
}

// 重置表单
function resetForm() {
    document.getElementById('uploadForm').reset();
    document.getElementById('fileList').classList.add('d-none');
    document.getElementById('selectedFiles').innerHTML = '';
    uploadFiles.clear();
    updateFileCount();
}

// 显示提示消息
function showToast(type, title, message = '') {
    const toast = document.createElement('div');
    toast.className = `toast align-items-center text-white bg-${type} border-0`;
    toast.setAttribute('role', 'alert');
    toast.setAttribute('aria-live', 'assertive');
    toast.setAttribute('aria-atomic', 'true');
    
    toast.innerHTML = `
        <div class="d-flex">
            <div class="toast-body">
                <strong>${title}</strong>
                ${message ? `<br>${message}` : ''}
            </div>
            <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
        </div>
    `;
    
    const container = document.getElementById('toastContainer');
    container.appendChild(toast);
    
    const bsToast = new bootstrap.Toast(toast);
    bsToast.show();
    
    toast.addEventListener('hidden.bs.toast', () => {
        container.removeChild(toast);
    });
}

// 刷新数据集列表
async function refreshDatasetList() {
    try {
        const response = await fetch('/api/datasets');
        const data = await response.json();
        
        const datasetList = document.getElementById('datasetList');
        if (!datasetList) return;
        
        if (data && data.length > 0) {
            let html = '';
            data.forEach(dataset => {
                html += `
                    <div class="item border-bottom py-3">
                        <div class="row justify-content-between align-items-center">
                            <div class="col">
                                <div class="item-label"><strong>${dataset.name}</strong></div>
                                <div class="item-meta">
                                    <span class="item-meta-date">${new Date(dataset.created_at * 1000).toLocaleString()}</span>
                                </div>
                            </div>
                            <div class="col-auto">
                                <div class="btn-group">
                                    <button class="btn btn-sm btn-outline-primary view-dataset" data-name="${dataset.name}">
                                        <i class="fas fa-eye"></i> 查看
                                    </button>
                                    <button class="btn btn-sm btn-outline-danger delete-dataset" data-name="${dataset.name}">
                                        <i class="fas fa-trash"></i> 删除
                                    </button>
                                </div>
                            </div>
                        </div>
                    </div>
                `;
            });
            datasetList.innerHTML = html;
            
            // 绑定按钮事件
            bindDatasetButtons();
        } else {
            datasetList.innerHTML = '<div class="alert alert-warning">暂无数据集</div>';
        }
    } catch (error) {
        console.error('获取数据集列表失败:', error);
        showToast('error', '获取数据集列表失败', '请检查网络连接或刷新页面重试');
    }
}

// 绑定数据集按钮事件
function bindDatasetButtons() {
    // 查看按钮
    document.querySelectorAll('.view-dataset').forEach(button => {
        button.addEventListener('click', function() {
            const datasetName = this.dataset.name;
            window.location.href = `/dataset/${datasetName}`;
        });
    });
    
    // 删除按钮
    document.querySelectorAll('.delete-dataset').forEach(button => {
        button.addEventListener('click', async function() {
            const datasetName = this.dataset.name;
            if (confirm(`确定要删除数据集 "${datasetName}" 吗？`)) {
                try {
                    const response = await fetch(`/delete_dataset/${datasetName}`, {
                        method: 'DELETE'
                    });
                    const data = await response.json();
                    
                    if (data.success) {
                        showToast('success', '删除成功', `数据集 "${datasetName}" 已删除`);
                        refreshDatasetList();
                    } else {
                        showToast('error', '删除失败', data.error || '删除数据集失败');
                    }
                } catch (error) {
                    console.error('删除数据集失败:', error);
                    showToast('error', '删除失败', '删除数据集时发生错误');
                }
            }
        });
    });
}