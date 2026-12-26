# FFCA增强的YOLO-World PAFPN
# 在现有架构基础上添加FEM、FFM、SCAM模块

import torch
import torch.nn as nn
from typing import List, Tuple, Union
from mmdet.utils import ConfigType, OptMultiConfig
from yolo_world.models.necks.yolo_world_pafpn import YOLOWorldPAFPN
from yolo_world.models.layers.ffca_modules import FEM, SCAM, FFM_Concat2, FFM_Concat3


# 原始类定义已经被注册版本替换


# 🔧修复：使用mmyolo.registry注册，和原始YOLOWorldPAFPN保持一致
from mmyolo.registry import MODELS

@MODELS.register_module()
class YOLOWorldPAFPN_FFCA(YOLOWorldPAFPN):
    """FFCA增强的YOLO-World PAFPN - 重新定义以确保正确注册"""
    
    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 guide_channels: int,
                 embed_channels: List[int],
                 num_heads: List[int],
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),
                 # FFCA相关参数
                 use_ffca: bool = True,
                 fem_positions: List[int] = [1, 2],  # 在哪些层使用FEM
                 use_ffm: bool = True,               # 是否使用FFM智能融合
                 use_scam: bool = True,              # 是否使用SCAM注意力
                 **kwargs):
        
        # 🔧修复：确保out_channels是列表格式，以匹配YOLOWorldPAFPN的期望
        if isinstance(out_channels, int):
            out_channels = [out_channels] * len(in_channels)
        
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels, 
            guide_channels=guide_channels,
            embed_channels=embed_channels,
            num_heads=num_heads,
            block_cfg=block_cfg,
            **kwargs)
        
        self.use_ffca = use_ffca
        self.fem_positions = fem_positions
        self.use_ffm = use_ffm
        self.use_scam = use_scam
        
        if self.use_ffca:
            self._build_ffca_modules()
    
    def _build_ffca_modules(self):
        """构建FFCA模块"""
        
        # 1. FEM模块：在指定位置增强特征
        self.fem_modules = nn.ModuleDict()
        for i in self.fem_positions:
            if i < len(self.embed_channels):
                self.fem_modules[f'fem_{i}'] = FEM(
                    channels=self.embed_channels[i],
                    reduction=16,
                    dilations=(1, 3, 5))
        
        # 2. FFM模块：智能特征融合
        if self.use_ffm:
            self.ffm_concat2 = FFM_Concat2(dim=1, use_attention=True)
            self.ffm_concat3 = FFM_Concat3(dim=1, use_attention=True)
        
        # 3. SCAM模块：每个输出层都添加上下文感知
        if self.use_scam:
            self.scam_modules = nn.ModuleList([
                SCAM(channels=self.out_channels[i], reduction=16)
                for i in range(len(self.in_channels))
            ])
    
    def forward(self, img_feats: Tuple[torch.Tensor], 
                txt_feats: torch.Tensor) -> Tuple[torch.Tensor]:
        """FFCA增强的前向传播"""
        
        # 先执行原始的YOLOWorldPAFPN前向传播
        neck_feats = super().forward(img_feats, txt_feats)
        
        if not self.use_ffca:
            return neck_feats
        
        # 应用FFCA增强
        enhanced_feats = []
        
        for i, feat in enumerate(neck_feats):
            current_feat = feat
            
            # 1. 应用FEM特征增强（如果该层需要）
            if i in self.fem_positions and f'fem_{i}' in self.fem_modules:
                current_feat = self.fem_modules[f'fem_{i}'](current_feat)
            
            # 2. 应用SCAM上下文感知注意力
            if self.use_scam and i < len(self.scam_modules):
                current_feat = self.scam_modules[i](current_feat)
            
            enhanced_feats.append(current_feat)
        
        # 3. 如果使用FFM，对多尺度特征进行智能融合
        if self.use_ffm and len(enhanced_feats) >= 2:
            enhanced_feats = self._apply_ffm_fusion(enhanced_feats)
        
        return tuple(enhanced_feats)
    
    def _apply_ffm_fusion(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """应用FFM智能特征融合"""
        # 这里可以实现更复杂的跨尺度特征融合逻辑
        # 目前先保持原有特征，避免破坏现有架构
        return feats

print("✅ YOLOWorldPAFPN_FFCA registered to mmyolo.registry successfully!") 