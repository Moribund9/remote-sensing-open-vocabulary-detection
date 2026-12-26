# FFCA模块实现：Feature Enhancement, Feature Fusion, Context Aware
# 基于FFCA-YOLO论文的PyTorch实现

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmengine.model import BaseModule
from mmyolo.registry import MODELS


@MODELS.register_module()
class FEM(BaseModule):
    """Feature Enhancement Module (特征增强模块)
    
    用于增强小目标特征，通过多尺度特征提取和注意力机制
    """
    def __init__(self, 
                 channels: int,
                 reduction: int = 16,
                 dilations: tuple = (1, 3, 5),
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)
        self.channels = channels
        self.reduction = reduction
        
        # 多尺度特征提取
        self.dilated_convs = nn.ModuleList([
            ConvModule(
                channels, channels // 4, 3, 
                padding=dilation, dilation=dilation,
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type='ReLU'))
            for dilation in dilations
        ])
        
        # 特征融合
        self.fusion_conv = ConvModule(
            channels + len(dilations) * (channels // 4), channels,
            1, norm_cfg=dict(type='BN'), act_cfg=dict(type='ReLU'))
        
        # 通道注意力
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_attention = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 保存输入
        identity = x
        
        # 多尺度特征提取
        dilated_features = []
        for conv in self.dilated_convs:
            dilated_features.append(conv(x))
        
        # 拼接多尺度特征
        multi_scale = torch.cat([x] + dilated_features, dim=1)
        
        # 特征融合
        fused = self.fusion_conv(multi_scale)
        
        # 通道注意力
        b, c, _, _ = fused.size()
        ca_weight = self.global_pool(fused).view(b, c)
        ca_weight = self.channel_attention(ca_weight).view(b, c, 1, 1)
        
        # 应用注意力并添加残差连接
        enhanced = fused * ca_weight + identity
        
        return enhanced


@MODELS.register_module()
class FFM_Concat2(BaseModule):
    """Feature Fusion Module for 2 inputs (双分支特征融合模块)"""
    
    def __init__(self, 
                 dim: int = 1,
                 use_attention: bool = True,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)
        self.dim = dim
        self.use_attention = use_attention
        
        if use_attention:
            # 假设两个输入特征具有相同的通道数
            self.attention = nn.Sequential(
                nn.Conv2d(2, 1, 7, padding=3, bias=False),
                nn.Sigmoid()
            )
    
    def forward(self, inputs):
        assert len(inputs) == 2, "FFM_Concat2 expects exactly 2 inputs"
        
        x1, x2 = inputs
        
        if self.use_attention:
            # 计算空间注意力权重
            concat_features = torch.cat([x1, x2], dim=self.dim)
            
            # 计算每个位置的重要性
            avg_pool = torch.mean(concat_features, dim=1, keepdim=True)
            max_pool, _ = torch.max(concat_features, dim=1, keepdim=True)
            spatial_input = torch.cat([avg_pool, max_pool], dim=1)
            attention_weight = self.attention(spatial_input)
            
            # 应用注意力权重
            weighted_concat = concat_features * attention_weight
            return weighted_concat
        else:
            return torch.cat([x1, x2], dim=self.dim)


@MODELS.register_module()
class FFM_Concat3(BaseModule):
    """Feature Fusion Module for 3 inputs (三分支特征融合模块)"""
    
    def __init__(self, 
                 dim: int = 1,
                 use_attention: bool = True,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)
        self.dim = dim
        self.use_attention = use_attention
        
        if use_attention:
            self.attention = nn.Sequential(
                nn.Conv2d(2, 1, 7, padding=3, bias=False),
                nn.Sigmoid()
            )
    
    def forward(self, inputs):
        assert len(inputs) == 3, "FFM_Concat3 expects exactly 3 inputs"
        
        x1, x2, x3 = inputs
        
        if self.use_attention:
            # 拼接所有特征
            concat_features = torch.cat([x1, x2, x3], dim=self.dim)
            
            # 计算空间注意力
            avg_pool = torch.mean(concat_features, dim=1, keepdim=True)
            max_pool, _ = torch.max(concat_features, dim=1, keepdim=True)
            spatial_input = torch.cat([avg_pool, max_pool], dim=1)
            attention_weight = self.attention(spatial_input)
            
            # 应用注意力权重
            weighted_concat = concat_features * attention_weight
            return weighted_concat
        else:
            return torch.cat([x1, x2, x3], dim=self.dim)


@MODELS.register_module()
class SCAM(BaseModule):
    """Spatial Channel Attention Module (空间通道注意力模块)
    
    同时建模空间和通道维度的注意力，增强上下文感知能力
    """
    
    def __init__(self, 
                 channels: int,
                 reduction: int = 16,
                 kernel_size: int = 7,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)
        self.channels = channels
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False),
            nn.Sigmoid()
        )
        
        # 交互注意力：通道和空间注意力的交互
        self.interaction = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # 保存输入
        identity = x
        
        # 通道注意力
        ca_weight = self.channel_attention(x)
        x_ca = x * ca_weight
        
        # 空间注意力
        avg_pool = torch.mean(x_ca, dim=1, keepdim=True)
        max_pool, _ = torch.max(x_ca, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_pool, max_pool], dim=1)
        sa_weight = self.spatial_attention(spatial_input)
        x_sa = x_ca * sa_weight
        
        # 特征交互
        x_interact = self.interaction(x_sa)
        
        # 残差连接
        output = x_interact + identity
        
        return output


class FFCAFusion(nn.Module):
    """FFCA整体特征融合策略
    
    整合FEM、FFM、SCAM的完整特征融合模块
    """
    
    def __init__(self,
                 use_attention_fusion: bool = True,
                 cross_scale_fusion: bool = True):
        super().__init__()
        self.use_attention_fusion = use_attention_fusion
        self.cross_scale_fusion = cross_scale_fusion
        
        # 这个模块主要作为配置标识，具体融合逻辑在neck中实现
        
    def forward(self, features):
        """
        Args:
            features: List of feature maps from different scales
        """
        # 这里可以实现具体的多尺度特征融合逻辑
        # 目前先简单返回原特征，具体逻辑在PAFPN中实现
        return features


# FFCA模块已通过@MODELS.register_module()装饰器自动注册 