"""
Patch Alignment (PA) Module

Aligns detection feature maps with fusion feature patches by slicing
corresponding regions. This ensures proper spatial correspondence between
detection and fusion features before cross-dimensional embedding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class PatchAlignment(nn.Module):
    """
    Patch Alignment module for aligning detection features with fusion patches.
    
    When using a detection network that processes the full visible image,
    the detection features may not spatially correspond to cropped fusion patches.
    This module handles:
    1. Spatial slicing of detection features to match fusion patch location
    2. Resolution matching via interpolation
    3. Channel alignment if dimensions differ
    
    Args:
        det_channels (int): Number of channels in detection features
        fusion_channels (int): Number of channels in fusion features
        align_mode (str): Interpolation mode for resizing ('bilinear' or 'nearest')
    """
    
    def __init__(
        self,
        det_channels: int = 256,
        fusion_channels: int = 256,
        align_mode: str = 'bilinear'
    ):
        super().__init__()
        self.det_channels = det_channels
        self.fusion_channels = fusion_channels
        self.align_mode = align_mode
        
        # Channel alignment if needed
        if det_channels != fusion_channels:
            self.channel_align = nn.Conv2d(det_channels, fusion_channels, 1)
        else:
            self.channel_align = nn.Identity()
        
        # Learnable position encoding for spatial alignment
        self.use_position_encoding = True
        if self.use_position_encoding:
            self.pos_embed = nn.Conv2d(fusion_channels, fusion_channels, 3, padding=1)
    
    def forward(
        self,
        det_feat: torch.Tensor,
        target_size: Tuple[int, int],
        patch_coords: Optional[Tuple[int, int, int, int]] = None
    ) -> torch.Tensor:
        """
        Align detection features to match fusion feature dimensions.
        
        Args:
            det_feat: Detection feature map (B, C_det, H_det, W_det)
            target_size: Target spatial size (H, W) to match fusion features
            patch_coords: Optional (x1, y1, x2, y2) normalized coords for slicing.
                         If None, uses full feature map.
                         
        Returns:
            Aligned detection features (B, C_fusion, H, W)
        """
        B, C, H_det, W_det = det_feat.shape
        H_target, W_target = target_size
        
        # Step 1: Slice patch if coordinates provided
        if patch_coords is not None:
            x1, y1, x2, y2 = patch_coords
            # Convert normalized coords to pixel coords
            h1 = int(y1 * H_det)
            h2 = int(y2 * H_det)
            w1 = int(x1 * W_det)
            w2 = int(x2 * W_det)
            
            # Ensure valid bounds
            h1 = max(0, min(h1, H_det - 1))
            h2 = max(h1 + 1, min(h2, H_det))
            w1 = max(0, min(w1, W_det - 1))
            w2 = max(w1 + 1, min(w2, W_det))
            
            det_feat = det_feat[:, :, h1:h2, w1:w2]
        
        # Step 2: Resize to target spatial dimensions
        if det_feat.shape[-2:] != (H_target, W_target):
            det_feat = F.interpolate(
                det_feat,
                size=(H_target, W_target),
                mode=self.align_mode,
                align_corners=False if self.align_mode == 'bilinear' else None
            )
        
        # Step 3: Align channels
        aligned = self.channel_align(det_feat)
        
        # Step 4: Add position encoding
        if self.use_position_encoding:
            aligned = aligned + self.pos_embed(aligned)
        
        return aligned


class AdaptivePatchAlignment(nn.Module):
    """
    Adaptive Patch Alignment with learned spatial transformations.
    
    Uses spatial transformer networks concepts to learn optimal
    alignment between detection and fusion features.
    """
    
    def __init__(
        self,
        det_channels: int = 256,
        fusion_channels: int = 256,
        use_deformable: bool = True
    ):
        super().__init__()
        self.det_channels = det_channels
        self.fusion_channels = fusion_channels
        self.use_deformable = use_deformable
        
        # Channel projection
        self.channel_proj = nn.Conv2d(det_channels, fusion_channels, 1)
        
        if use_deformable:
            # Deformable convolution for flexible alignment
            self.offset_conv = nn.Conv2d(fusion_channels, 18, 3, padding=1)  # 2*3*3=18 offsets
            self.deform_conv = DeformConv2d(fusion_channels, fusion_channels, 3, padding=1)
        
        # Spatial attention for alignment weights
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(fusion_channels * 2, fusion_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fusion_channels, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        det_feat: torch.Tensor,
        fusion_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Adaptively align detection features guided by fusion features.
        
        Args:
            det_feat: Detection features (B, C_det, H, W)
            fusion_feat: Fusion features to guide alignment (B, C_fus, H, W)
            
        Returns:
            Aligned detection features (B, C_fusion, H, W)
        """
        B, _, H, W = fusion_feat.shape
        
        # Resize detection features if needed
        if det_feat.shape[-2:] != (H, W):
            det_feat = F.interpolate(det_feat, size=(H, W), mode='bilinear', align_corners=False)
        
        # Project channels
        det_proj = self.channel_proj(det_feat)
        
        if self.use_deformable:
            # Compute deformable offsets based on fusion features
            offsets = self.offset_conv(det_proj)
            aligned = self.deform_conv(det_proj, offsets)
        else:
            aligned = det_proj
        
        # Compute spatial attention weights
        concat = torch.cat([aligned, fusion_feat], dim=1)
        attn_weights = self.spatial_attention(concat)
        
        # Apply attention
        out = aligned * attn_weights + det_proj * (1 - attn_weights)
        
        return out


class DeformConv2d(nn.Module):
    """
    Simplified deformable convolution for alignment.
    Uses regular convolution with offset-based sampling.
    """
    
    def __init__(self, in_channels, out_channels, kernel_size, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        
    def forward(self, x, offset):
        """
        For simplicity, we use regular convolution here.
        In production, use torchvision.ops.deform_conv2d
        """
        # Simplified: just use regular convolution
        # Real deformable conv would sample at offset positions
        return self.conv(x)


class MultiScalePatchAlignment(nn.Module):
    """
    Multi-scale patch alignment for FPN-style detection features.
    
    Aligns detection features from multiple scales (P3, P4, P5) 
    to corresponding fusion feature scales.
    """
    
    def __init__(
        self,
        det_channels: list = [256, 256, 256],
        fusion_channels: list = [128, 256, 512]
    ):
        super().__init__()
        
        assert len(det_channels) == len(fusion_channels)
        self.num_levels = len(det_channels)
        
        # Alignment module for each scale
        self.aligners = nn.ModuleList([
            PatchAlignment(d_ch, f_ch)
            for d_ch, f_ch in zip(det_channels, fusion_channels)
        ])
        
    def forward(
        self,
        det_feats: list,
        target_sizes: list,
        patch_coords: Optional[Tuple[int, int, int, int]] = None
    ) -> list:
        """
        Align multi-scale detection features.
        
        Args:
            det_feats: List of detection features at different scales
            target_sizes: List of target sizes for each scale
            patch_coords: Optional patch coordinates (shared across scales)
            
        Returns:
            List of aligned detection features
        """
        aligned_feats = []
        for aligner, det_feat, target_size in zip(self.aligners, det_feats, target_sizes):
            aligned = aligner(det_feat, target_size, patch_coords)
            aligned_feats.append(aligned)
        
        return aligned_feats
