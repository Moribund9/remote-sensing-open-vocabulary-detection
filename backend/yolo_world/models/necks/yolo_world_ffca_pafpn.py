# Copyright (c) 2024. All rights reserved.
"""
YOLO-World FFCA-Enhanced PAFPN
结合FFCA-YOLO的特征增强和融合策略的PAFPN实现
针对遥感图像小目标检测优化
"""

import copy
from typing import List, Union

import torch
import torch.nn as nn
from torch import Tensor
from mmdet.utils import ConfigType, OptMultiConfig

from mmyolo.registry import MODELS
from mmyolo.models.utils import make_divisible, make_round
from mmyolo.models.necks.yolov8_pafpn import YOLOv8PAFPN
from mmyolo.models.layers import CSPLayerWithTwoConv

from ..layers import (
    MaxSigmoidAttnBlock, 
    MaxSigmoidCSPLayerWithTwoConv,
    FEM, 
    FFM_Concat2, 
    FFM_Concat3,
    SCAM
)


@MODELS.register_module()
class YOLOWorldFFCAPAFPN(YOLOv8PAFPN):
    """YOLO-World FFCA-Enhanced PAFPN
    
    集成FFCA-YOLO改进的PAFPN，包含：
    1. FEM模块用于特征增强
    2. FFM模块用于多尺度特征融合
    3. SCAM模块用于注意力增强
    4. 保持原有的文本-图像融合能力
    
    Args:
        in_channels (List[int]): 输入通道数列表
        out_channels (Union[List[int], int]): 输出通道数
        guide_channels (int): 文本引导通道数
        embed_channels (List[int]): 嵌入通道数列表
        num_heads (List[int]): 注意力头数列表
        use_fem (bool): 是否使用FEM模块
        use_scam (bool): 是否使用SCAM模块
        fem_reduction_ratio (int): FEM中的通道压缩比例
        scam_reduction_ratio (int): SCAM中的通道压缩比例
        其他参数继承自YOLOv8PAFPN
    """
    
    def __init__(self,
                 in_channels: List[int],
                 out_channels: Union[List[int], int],
                 guide_channels: int,
                 embed_channels: List[int],
                 num_heads: List[int],
                 use_fem: bool = True,
                 use_scam: bool = True,
                 fem_reduction_ratio: int = 16,
                 scam_reduction_ratio: int = 16,
                 deepen_factor: float = 1.0,
                 widen_factor: float = 1.0,
                 num_csp_blocks: int = 3,
                 freeze_all: bool = False,
                 block_cfg: ConfigType = dict(type='CSPLayerWithTwoConv'),
                 norm_cfg: ConfigType = dict(type='BN',
                                             momentum=0.03,
                                             eps=0.001),
                 act_cfg: ConfigType = dict(type='SiLU', inplace=True),
                 init_cfg: OptMultiConfig = None) -> None:
        
        self.guide_channels = guide_channels
        self.embed_channels = embed_channels
        self.num_heads = num_heads
        self.block_cfg = block_cfg
        self.use_fem = use_fem
        self.use_scam = use_scam
        self.fem_reduction_ratio = fem_reduction_ratio
        self.scam_reduction_ratio = scam_reduction_ratio
        
        super().__init__(in_channels=in_channels,
                         out_channels=out_channels,
                         deepen_factor=deepen_factor,
                         widen_factor=widen_factor,
                         num_csp_blocks=num_csp_blocks,
                         freeze_all=freeze_all,
                         norm_cfg=norm_cfg,
                         act_cfg=act_cfg,
                         init_cfg=init_cfg)
        
        # 🚀 重要：构建FFCA增强层
        self.build_layers()
    
    def _build_reduce_layer(self, idx: int) -> nn.Module:
        """构建降维层"""
        if idx == len(self.in_channels) - 1:
            layer = nn.Identity()
        else:
            layer = nn.Conv2d(self.in_channels[idx], self.in_channels[idx + 1], 1)
        
        if self.freeze_all:
            layer.requires_grad_(False)
        return layer
    
    def _build_upsample_layer(self, idx: int) -> nn.Module:
        """构建上采样层"""
        layer = nn.ConvTranspose2d(
            in_channels=self.in_channels[idx],
            out_channels=self.in_channels[idx - 1],
            kernel_size=2,
            stride=2,
            bias=False
        )
        if self.freeze_all:
            layer.requires_grad_(False)
        return layer
    
    def _build_top_down_layer(self, idx: int) -> nn.Module:
        """构建自顶向下融合层"""
        # 🚀 FFCA修复：使用标准的通道计算，避免groups问题
        in_ch = make_divisible(self.in_channels[idx - 1] * self.widen_factor, 8)
        out_ch = make_divisible(self.in_channels[idx - 1] * self.widen_factor, 8)
        
        if self.block_cfg.type == 'MaxSigmoidCSPLayerWithTwoConv':
            layer = MaxSigmoidCSPLayerWithTwoConv(
                in_channels=in_ch,
                out_channels=out_ch,
                guide_channels=self.guide_channels,
                embed_channels=self.embed_channels[idx - 1],
                num_heads=self.num_heads[idx - 1],
                num_blocks=make_round(self.num_csp_blocks * self.deepen_factor),
                add_identity=False,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
        else:
            layer = CSPLayerWithTwoConv(
                in_channels=in_ch,
                out_channels=out_ch,
                num_blocks=make_round(self.num_csp_blocks * self.deepen_factor),
                add_identity=False,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
        
        if self.freeze_all:
            layer.requires_grad_(False)
        return layer
    
    def _build_bottom_up_layer(self, idx: int) -> nn.Module:
        """构建自底向上融合层"""
        # 🚀 FFCA修复：使用标准的通道计算，避免groups问题
        in_ch = make_divisible(self.in_channels[idx + 1] * self.widen_factor, 8)
        out_ch = make_divisible(self.in_channels[idx + 1] * self.widen_factor, 8)
        
        if self.block_cfg.type == 'MaxSigmoidCSPLayerWithTwoConv':
            layer = MaxSigmoidCSPLayerWithTwoConv(
                in_channels=in_ch,
                out_channels=out_ch,
                guide_channels=self.guide_channels,
                embed_channels=self.embed_channels[idx + 1],
                num_heads=self.num_heads[idx + 1],
                num_blocks=make_round(self.num_csp_blocks * self.deepen_factor),
                add_identity=False,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
        else:
            layer = CSPLayerWithTwoConv(
                in_channels=in_ch,
                out_channels=out_ch,
                num_blocks=make_round(self.num_csp_blocks * self.deepen_factor),
                add_identity=False,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
        
        if self.freeze_all:
            layer.requires_grad_(False)
        return layer
    
    def _build_out_layer(self, idx: int) -> nn.Module:
        """构建输出层"""
        layer = nn.Conv2d(
            in_channels=make_divisible(self.in_channels[idx] * self.widen_factor, 8),
            out_channels=self.out_channels[idx] if isinstance(self.out_channels, list) else self.out_channels,
            kernel_size=1
        )
        if self.freeze_all:
            layer.requires_grad_(False)
        return layer
    
    def build_layers(self) -> None:
        """构建网络层"""
        num_levels = len(self.in_channels)
        
        # 构建FEM模块（用于特征增强）
        if self.use_fem:
            self.fem_modules = nn.ModuleList()
            for i in range(num_levels):
                fem = FEM(
                    channels=make_divisible(self.in_channels[i] * self.widen_factor, 8),
                    reduction=self.fem_reduction_ratio
                )
                if self.freeze_all:
                    fem.requires_grad_(False)
                self.fem_modules.append(fem)
        
        # 构建FFM融合模块
        self.ffm_concat2_modules = nn.ModuleList()
        self.ffm_concat3_modules = nn.ModuleList()
        
        # 构建降维层
        self.reduce_layers = nn.ModuleList()
        for i in range(num_levels):
            self.reduce_layers.append(self._build_reduce_layer(i))
        
        # 构建上采样层
        self.upsample_layers = nn.ModuleList()
        for i in range(num_levels - 1, 0, -1):
            self.upsample_layers.append(self._build_upsample_layer(i))
        
        # 构建自顶向下融合层
        self.top_down_layers = nn.ModuleList()
        # 🚀 FFCA修复：添加通道调整层
        self.channel_adjust_layers = nn.ModuleList()
        for i in range(num_levels - 1, 0, -1):
            self.top_down_layers.append(self._build_top_down_layer(i))
            # 为每个融合层添加FFM_Concat2
            self.ffm_concat2_modules.append(FFM_Concat2())
            # 添加通道调整层，将FFM融合后的特征调整到期望的通道数
            expected_ch = make_divisible(self.in_channels[i - 1] * self.widen_factor, 8)
            self.channel_adjust_layers.append(nn.Conv2d(
                in_channels=make_divisible(self.in_channels[i - 1] * self.widen_factor, 8) * 2,  # FFM会拼接两个特征
                out_channels=expected_ch,
                kernel_size=1,
                bias=False
            ))
        
        # 构建自底向上融合层
        self.bottom_up_layers = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        for i in range(num_levels - 1):
            # 下采样层
            downsample = nn.Conv2d(
                in_channels=make_divisible(self.in_channels[i] * self.widen_factor, 8),
                out_channels=make_divisible(self.in_channels[i] * self.widen_factor, 8),
                kernel_size=3,
                stride=2,
                padding=1
            )
            if self.freeze_all:
                downsample.requires_grad_(False)
            self.downsample_layers.append(downsample)
            
            # 融合层
            self.bottom_up_layers.append(self._build_bottom_up_layer(i))
            # 为bottom_up添加FFM_Concat3 (包含原特征、top_down特征、和当前特征)
            if i == 1:  # 中间层使用FFM_Concat3
                self.ffm_concat3_modules.append(FFM_Concat3())
            else:
                self.ffm_concat3_modules.append(FFM_Concat2())
        
        # 构建输出层
        self.out_layers = nn.ModuleList()
        for i in range(num_levels):
            self.out_layers.append(self._build_out_layer(i))
        
        # 构建SCAM注意力模块
        if self.use_scam:
            self.scam_modules = nn.ModuleList()
            for i in range(num_levels):
                scam = SCAM(
                    channels=self.out_channels[i] if isinstance(self.out_channels, list) else self.out_channels,
                    reduction=self.scam_reduction_ratio
                )
                if self.freeze_all:
                    scam.requires_grad_(False)
                self.scam_modules.append(scam)
    
    def forward(self, inputs: List[Tensor], txt_feats: Tensor = None) -> tuple:
        """前向传播
        
        Args:
            inputs: 输入特征图列表 [P3, P4, P5]
            txt_feats: 文本特征（用于文本-图像融合）
            
        Returns:
            输出特征图元组
        """
        num_levels = len(inputs)
        assert num_levels == len(self.in_channels), f"Expected {len(self.in_channels)} inputs, got {num_levels}"
        
        # Step 1: 特征增强（FEM）
        if self.use_fem:
            enhanced_inputs = []
            for i, (x, fem) in enumerate(zip(inputs, self.fem_modules)):
                enhanced_inputs.append(fem(x))
            inputs = enhanced_inputs
        
        # Step 2: 自顶向下路径（Top-down pathway）
        inner_outs = [inputs[-1]]  # 从最高层开始
        
        for i in range(num_levels - 2, -1, -1):  # 从倒数第二层到第一层
            # 上采样
            inner_top = inner_outs[0]
            inner_top_upsampled = nn.functional.interpolate(
                inner_top, size=inputs[i].shape[2:], mode='nearest'
            )
            
            # 使用FFM_Concat2融合特征
            ffm_idx = num_levels - 2 - i
            if ffm_idx < len(self.ffm_concat2_modules):
                fused_feat = self.ffm_concat2_modules[ffm_idx]([inner_top_upsampled, inputs[i]])
            else:
                fused_feat = torch.cat([inner_top_upsampled, inputs[i]], dim=1)
            
            # 🚀 FFCA修复：调整通道数
            if ffm_idx < len(self.channel_adjust_layers):
                fused_feat = self.channel_adjust_layers[ffm_idx](fused_feat)
            
            # 通过融合层
            if self.block_cfg.type == 'MaxSigmoidCSPLayerWithTwoConv' and txt_feats is not None:
                inner_out = self.top_down_layers[ffm_idx](fused_feat, txt_feats)
            else:
                inner_out = self.top_down_layers[ffm_idx](fused_feat)
            
            inner_outs.insert(0, inner_out)
        
        # Step 3: 自底向上路径（Bottom-up pathway）
        outs = [inner_outs[0]]
        
        for i in range(1, len(inner_outs)):
            # 下采样前一层输出
            feat_low = self.downsample_layers[i-1](outs[-1])
            
            # 特征融合
            if i == 1 and len(self.ffm_concat3_modules) > 0:
                # 中间层使用FFM_Concat3：包含下采样特征、inner_out特征、原始输入特征
                fused_feat = self.ffm_concat3_modules[0]([feat_low, inner_outs[i], inputs[i]])
            else:
                # 其他层使用FFM_Concat2
                ffm_idx = min(i-1, len(self.ffm_concat3_modules)-1)
                if isinstance(self.ffm_concat3_modules[ffm_idx], FFM_Concat3):
                    fused_feat = self.ffm_concat3_modules[ffm_idx]([feat_low, inner_outs[i], inputs[i]])
                else:
                    fused_feat = self.ffm_concat3_modules[ffm_idx]([feat_low, inner_outs[i]])
            
            # 通过融合层
            if self.block_cfg.type == 'MaxSigmoidCSPLayerWithTwoConv' and txt_feats is not None:
                out = self.bottom_up_layers[i-1](fused_feat, txt_feats)
            else:
                out = self.bottom_up_layers[i-1](fused_feat)
            
            outs.append(out)
        
        # Step 4: 输出层处理
        results = []
        for i, (out, out_layer) in enumerate(zip(outs, self.out_layers)):
            result = out_layer(out)
            results.append(result)
        
        # Step 5: SCAM注意力增强
        if self.use_scam:
            enhanced_results = []
            for i, (result, scam) in enumerate(zip(results, self.scam_modules)):
                enhanced_results.append(scam(result))
            results = enhanced_results
        
        return tuple(results)