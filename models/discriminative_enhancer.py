"""
Discriminative Enhancer (DE) Module

Implements the surround modulation mechanism from DCEvo paper (Equation 3):
    x_enhanced = x * sigmoid(y² / μ_y)
    
Where y = sigmoid(x) and μ_y is the mean value of y.

This module enhances object vs background features by modulating
pixel importance based on deviation from the mean.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminativeEnhancer(nn.Module):
    """
    Discriminative Enhancer (DE) module for object-background feature enhancement.
    
    The DE module enhances feature representation by applying surround modulation.
    It computes importance weights based on each pixel's deviation from the mean,
    effectively amplifying object regions (which typically have higher values in
    infrared imagery) while suppressing background.
    
    Mathematical formulation (from paper):
        For feature map X ∈ R^(H×W):
        1. Apply sigmoid to get y = S(x) ∈ (0, 1)
        2. Compute mean μ_y of y
        3. Enhanced pixel: x_i' = x_i * S(y_i² / μ_y)
    
    Args:
        channels (int): Number of input/output channels
        use_learnable_scale (bool): Whether to use learnable scaling factor
    """
    
    def __init__(self, channels: int, use_learnable_scale: bool = True):
        super().__init__()
        self.channels = channels
        self.use_learnable_scale = use_learnable_scale
        
        # Optional learnable scaling factor for enhanced modulation
        if use_learnable_scale:
            self.scale = nn.Parameter(torch.ones(1, channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        
        # Optional channel attention for adaptive enhancement
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply discriminative enhancement to input feature map.
        
        Args:
            x: Input feature map of shape (B, C, H, W)
            
        Returns:
            Enhanced feature map of same shape
        """
        B, C, H, W = x.shape
        
        # Step 1: Apply sigmoid to map features to (0, 1)
        y = torch.sigmoid(x)
        
        # Step 2: Compute mean value per channel
        # Shape: (B, C, 1, 1)
        mu_y = y.mean(dim=[2, 3], keepdim=True) + 1e-8  # Avoid division by zero
        
        # Step 3: Compute importance weight using squared activation / mean
        # This amplifies pixels that deviate from the mean
        importance = y ** 2 / mu_y
        
        # Step 4: Apply sigmoid to bound the importance weight
        weight = torch.sigmoid(importance)
        
        # Step 5: Apply channel attention for adaptive per-channel modulation
        channel_weight = self.channel_attention(x)
        weight = weight * channel_weight
        
        # Step 6: Enhance original features
        enhanced = x * weight
        
        # Optional learnable scaling
        if self.use_learnable_scale:
            enhanced = enhanced * self.scale + self.bias
        
        return enhanced


class DiscriminativeEnhancerV2(nn.Module):
    """
    Enhanced version of DE with additional spatial attention.
    
    This version adds explicit spatial attention mechanism to better
    capture object regions in complex scenes.
    """
    
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.channels = channels
        
        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        
        # Spatial attention based on surround modulation
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 3, padding=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, 1),
            nn.Sigmoid()
        )
        
        # Fusion weight
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Surround modulation (core DE mechanism)
        y = torch.sigmoid(x)
        mu_y = y.mean(dim=[2, 3], keepdim=True) + 1e-8
        surround_weight = torch.sigmoid(y ** 2 / mu_y)
        
        # Channel attention
        ca = self.channel_attention(x).view(B, C, 1, 1)
        
        # Spatial attention
        sa = self.spatial_conv(x)
        
        # Combined attention
        attention = surround_weight * ca * sa
        
        # Apply enhancement with residual connection
        enhanced = x * attention
        out = x + self.gamma * enhanced
        
        return out


class MultiScaleDE(nn.Module):
    """
    Multi-scale Discriminative Enhancer for hierarchical feature enhancement.
    
    Applies DE at multiple scales and fuses the results for more robust
    object-background separation.
    """
    
    def __init__(self, channels: int, scales: int = 3):
        super().__init__()
        self.scales = scales
        
        # DE modules for each scale
        self.de_modules = nn.ModuleList([
            DiscriminativeEnhancer(channels, use_learnable_scale=True)
            for _ in range(scales)
        ])
        
        # Scale-wise pooling
        self.pool_sizes = [1, 2, 4]
        
        # Fusion convolution
        self.fusion = nn.Conv2d(channels * scales, channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        enhanced_features = []
        for i, (de, pool_size) in enumerate(zip(self.de_modules, self.pool_sizes)):
            if pool_size > 1:
                # Downsample, enhance, upsample
                x_down = F.avg_pool2d(x, pool_size)
                x_enhanced = de(x_down)
                x_up = F.interpolate(x_enhanced, size=(H, W), mode='bilinear', align_corners=False)
            else:
                x_up = de(x)
            enhanced_features.append(x_up)
        
        # Concatenate and fuse
        concat = torch.cat(enhanced_features, dim=1)
        out = self.fusion(concat)
        
        return out
