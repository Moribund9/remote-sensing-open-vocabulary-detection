import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmdet.utils import ConfigType, OptMultiConfig
from mmdet.registry import MODELS
from mmyolo.models.necks import YOLOv8PAFPN
from typing import List, Tuple, Union


@MODELS.register_module()
class SmallObjectEnhancedPAFPN(YOLOv8PAFPN):
    """针对小目标检测优化的PAFPN网络
    
    主要改进：
    1. 添加额外的P2层检测头
    2. 引入特征金字塔注意力机制
    3. 增加小目标特征增强模块
    4. 实现自适应特征融合
    """
    
    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 num_csp_blocks: int = 3,
                 freeze_all: bool = False,
                 norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None,
                 # 新增参数
                 use_p2: bool = True,
                 use_attention: bool = True,
                 attention_channels: int = 256):
        
        # 如果使用P2层，需要调整输入通道
        if use_p2 and len(in_channels) == 3:
            in_channels = [128] + in_channels  # 添加P2的通道数
            
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            deepen_factor=deepen_factor,
            widen_factor=widen_factor,
            num_csp_blocks=num_csp_blocks,
            freeze_all=freeze_all,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            init_cfg=init_cfg
        )
        
        self.use_p2 = use_p2
        self.use_attention = use_attention
        self.attention_channels = attention_channels
        
        if self.use_attention:
            self._build_attention_modules()
            
        if self.use_p2:
            self._build_p2_modules()
    
    def _build_attention_modules(self):
        """构建注意力模块"""
        self.spatial_attention = nn.ModuleList()
        self.channel_attention = nn.ModuleList()
        
        for i in range(len(self.out_channels)):
            # 空间注意力
            spatial_att = SpatialAttentionModule(self.out_channels[i])
            self.spatial_attention.append(spatial_att)
            
            # 通道注意力  
            channel_att = ChannelAttentionModule(self.out_channels[i])
            self.channel_attention.append(channel_att)
    
    def _build_p2_modules(self):
        """构建P2层相关模块"""
        if not hasattr(self, 'p2_conv'):
            # P2层的额外卷积
            self.p2_conv = ConvModule(
                self.out_channels[0],
                self.out_channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
    
    def forward(self, inputs: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        """前向传播"""
        assert len(inputs) == len(self.in_channels)
        
        # 基础PAFPN前向传播
        feats = super().forward(inputs)
        
        # 应用注意力机制
        if self.use_attention:
            enhanced_feats = []
            for i, feat in enumerate(feats):
                # 应用空间注意力
                spatial_att_feat = self.spatial_attention[i](feat)
                # 应用通道注意力
                channel_att_feat = self.channel_attention[i](spatial_att_feat)
                enhanced_feats.append(channel_att_feat)
            feats = enhanced_feats
        
        # P2层后处理
        if self.use_p2 and len(feats) > 0:
            feats[0] = self.p2_conv(feats[0])
        
        return tuple(feats)


class SpatialAttentionModule(nn.Module):
    """空间注意力模块，专门增强小目标的空间特征"""
    
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, 
                             padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 计算通道维度的平均值和最大值
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # 拼接并生成注意力图
        attention_map = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.conv(attention_map)
        attention_map = self.sigmoid(attention_map)
        
        return x * attention_map


class ChannelAttentionModule(nn.Module):
    """通道注意力模块，增强重要特征通道"""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 全局平均池化和最大池化
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        
        # 生成通道注意力权重
        attention_weight = self.sigmoid(avg_out + max_out)
        
        return x * attention_weight


@MODELS.register_module()
class FeaturePyramidAttention(nn.Module):
    """特征金字塔注意力模块
    
    通过跨尺度特征交互来增强小目标检测
    """
    
    def __init__(self, 
                 in_channels: List[int],
                 attention_channels: int = 256,
                 num_outs: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.attention_channels = attention_channels
        self.num_outs = num_outs
        
        # 特征对齐卷积
        self.align_convs = nn.ModuleList()
        for channels in in_channels:
            self.align_convs.append(
                nn.Conv2d(channels, attention_channels, 1)
            )
        
        # 跨尺度注意力
        self.cross_scale_attention = CrossScaleAttention(
            attention_channels, num_outs
        )
        
        # 输出卷积
        self.output_convs = nn.ModuleList()
        for i, channels in enumerate(in_channels):
            self.output_convs.append(
                nn.Conv2d(attention_channels, channels, 1)
            )
    
    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """前向传播"""
        # 特征对齐
        aligned_feats = []
        for i, feat in enumerate(feats):
            aligned_feat = self.align_convs[i](feat)
            aligned_feats.append(aligned_feat)
        
        # 跨尺度注意力
        enhanced_feats = self.cross_scale_attention(aligned_feats)
        
        # 输出转换
        output_feats = []
        for i, enhanced_feat in enumerate(enhanced_feats):
            output_feat = self.output_convs[i](enhanced_feat)
            output_feats.append(output_feat)
        
        return output_feats


class CrossScaleAttention(nn.Module):
    """跨尺度注意力机制"""
    
    def __init__(self, channels: int, num_scales: int):
        super().__init__()
        self.channels = channels
        self.num_scales = num_scales
        
        # Query, Key, Value 投影
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        
        # 输出投影
        self.out_proj = nn.Conv2d(channels, channels, 1)
        
        # 尺度权重
        self.scale_weights = nn.Parameter(torch.ones(num_scales))
        
    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """跨尺度注意力计算"""
        B = feats[0].shape[0]
        
        # 将所有特征调整到相同尺寸（使用最大尺寸）
        max_h = max(feat.shape[2] for feat in feats)
        max_w = max(feat.shape[3] for feat in feats)
        
        # 上采样到统一尺寸
        resized_feats = []
        for feat in feats:
            if feat.shape[2:] != (max_h, max_w):
                feat = F.interpolate(feat, size=(max_h, max_w), 
                                   mode='bilinear', align_corners=False)
            resized_feats.append(feat)
        
        # 计算注意力
        queries = [self.q_proj(feat) for feat in resized_feats]
        keys = [self.k_proj(feat) for feat in resized_feats]
        values = [self.v_proj(feat) for feat in resized_feats]
        
        # 跨尺度注意力计算
        enhanced_feats = []
        for i in range(len(feats)):
            query = queries[i]
            enhanced_feat = query  # 残差连接
            
            for j in range(len(feats)):
                if i != j:
                    key = keys[j] 
                    value = values[j]
                    
                    # 计算注意力权重
                    attention = torch.matmul(
                        query.flatten(2).transpose(1, 2),
                        key.flatten(2)
                    )
                    attention = F.softmax(attention / (self.channels ** 0.5), dim=-1)
                    
                    # 应用注意力
                    attended_value = torch.matmul(
                        attention,
                        value.flatten(2).transpose(1, 2)
                    )
                    attended_value = attended_value.transpose(1, 2).view_as(value)
                    
                    # 加权融合
                    enhanced_feat = enhanced_feat + self.scale_weights[j] * attended_value
            
            enhanced_feat = self.out_proj(enhanced_feat)
            
            # 调整回原始尺寸
            original_h, original_w = feats[i].shape[2:]
            if (original_h, original_w) != (max_h, max_w):
                enhanced_feat = F.interpolate(
                    enhanced_feat, size=(original_h, original_w),
                    mode='bilinear', align_corners=False
                )
            
            enhanced_feats.append(enhanced_feat)
        
        return enhanced_feats 