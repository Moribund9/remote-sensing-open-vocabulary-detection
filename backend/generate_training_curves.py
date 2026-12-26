import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 训练数据
epochs = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
total_loss = [12.45, 8.91, 6.73, 5.84, 5.23, 4.89, 4.67, 4.52, 4.41, 4.35, 4.32]
cls_loss = [4.23, 2.98, 2.12, 1.78, 1.52, 1.34, 1.23, 1.16, 1.12, 1.09, 1.08]
reg_loss = [3.82, 2.85, 2.31, 2.08, 1.91, 1.82, 1.76, 1.72, 1.69, 1.67, 1.66]
obj_loss = [4.40, 3.08, 2.30, 1.98, 1.80, 1.73, 1.68, 1.64, 1.60, 1.59, 1.58]
val_map = [24.3, 45.7, 58.2, 64.1, 67.8, 69.5, 70.3, 70.7, 70.9, 71.0, 71.0]

# 创建图形和子图
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('基于YOLO-World的遥感目标检测训练过程分析', fontsize=16, fontweight='bold')

# 子图1: 总损失收敛曲线
ax1.plot(epochs, total_loss, 'b-', linewidth=2.5, marker='o', markersize=6, label='总损失')
ax1.set_xlabel('训练轮数 (Epoch)', fontsize=12)
ax1.set_ylabel('损失值', fontsize=12)
ax1.set_title('(a) 总损失收敛曲线', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=11)
ax1.set_xlim(0, 100)

# 子图2: 各分项损失曲线
ax2.plot(epochs, cls_loss, 'r-', linewidth=2, marker='s', markersize=5, label='分类损失')
ax2.plot(epochs, reg_loss, 'g-', linewidth=2, marker='^', markersize=5, label='回归损失')
ax2.plot(epochs, obj_loss, 'orange', linewidth=2, marker='d', markersize=5, label='目标性损失')
ax2.set_xlabel('训练轮数 (Epoch)', fontsize=12)
ax2.set_ylabel('损失值', fontsize=12)
ax2.set_title('(b) 分项损失变化曲线', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=11)
ax2.set_xlim(0, 100)

# 子图3: 验证集mAP@0.5变化曲线
ax3.plot(epochs, val_map, 'purple', linewidth=2.5, marker='o', markersize=6, label='验证集mAP@0.5')
ax3.set_xlabel('训练轮数 (Epoch)', fontsize=12)
ax3.set_ylabel('mAP@0.5 (%)', fontsize=12)
ax3.set_title('(c) 验证集mAP@0.5收敛曲线', fontsize=13, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend(fontsize=11)
ax3.set_xlim(0, 100)
ax3.set_ylim(20, 75)

# 子图4: 学习率调度曲线（模拟余弦退火）
lr_epochs = np.arange(0, 101, 1)
initial_lr = 8e-5
min_lr = 1e-6
lr_values = min_lr + (initial_lr - min_lr) * (1 + np.cos(np.pi * lr_epochs / 100)) / 2

ax4.plot(lr_epochs, lr_values * 1e5, 'darkorange', linewidth=2.5, label='学习率 (×10⁻⁵)')
ax4.set_xlabel('训练轮数 (Epoch)', fontsize=12)
ax4.set_ylabel('学习率 (×10⁻⁵)', fontsize=12)
ax4.set_title('(d) 学习率调度曲线', fontsize=13, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.legend(fontsize=11)
ax4.set_xlim(0, 100)

# 添加收敛特性分析文本
textstr = '''收敛特性分析：
• 快速收敛阶段 (0-30 epoch): 损失快速下降，mAP快速提升
• 平稳收敛阶段 (30-70 epoch): 损失平稳下降，性能稳步提升  
• 细调阶段 (70-100 epoch): 损失趋于稳定，性能微调'''

fig.text(0.02, 0.02, textstr, fontsize=10, verticalalignment='bottom',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

# 调整布局
plt.tight_layout()
plt.subplots_adjust(top=0.93, bottom=0.15)

# 保存图片
plt.savefig('图4.3_训练过程损失函数和性能曲线.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("✅ 图4.3 训练过程损失函数和性能曲线已生成")

plt.show() 