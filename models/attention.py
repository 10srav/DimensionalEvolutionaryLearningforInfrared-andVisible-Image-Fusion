"""
Attention Modules

Self-attention and multi-head attention implementations for feature processing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math


class SelfAttention(nn.Module):
    """
    Self-attention module for feature refinement.
    
    Applies self-attention to capture long-range dependencies
    within feature maps.
    
    Args:
        channels (int): Number of input/output channels
        num_heads (int): Number of attention heads
        dropout (float): Dropout probability
    """
    
    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        # QKV projection
        self.qkv = nn.Linear(channels, channels * 3)
        
        # Output projection
        self.proj = nn.Linear(channels, channels)
        
        # Dropout
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        
        # Layer norm
        self.norm = nn.LayerNorm(channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output tensor (B, C, H, W)
        """
        B, C, H, W = x.shape
        
        # Reshape to sequence
        x_flat = rearrange(x, 'b c h w -> b (h w) c')
        x_norm = self.norm(x_flat)
        
        # QKV projection
        qkv = self.qkv(x_norm)
        qkv = rearrange(qkv, 'b n (three h d) -> three b h n d', three=3, h=self.num_heads)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        
        # Output projection
        out = self.proj(out)
        out = self.proj_drop(out)
        
        # Residual
        out = out + x_flat
        
        # Reshape back
        out = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)
        
        return out


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention module.
    
    Standard multi-head attention that can be used for
    cross-attention between different feature sources.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            query: (B, N_q, C)
            key: (B, N_k, C)
            value: (B, N_v, C)
            attn_mask: Optional attention mask
            
        Returns:
            Output: (B, N_q, C)
        """
        B, N_q, C = query.shape
        N_k = key.shape[1]
        
        # Project
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        # Reshape for multi-head
        q = rearrange(q, 'b n (h d) -> b h n d', h=self.num_heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.num_heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.num_heads)
        
        # Attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        
        # Output projection
        out = self.out_proj(out)
        
        return out


class EfficientAttention(nn.Module):
    """
    Memory-efficient attention using linear complexity approximation.
    
    Useful for high-resolution feature maps where standard attention
    would be too memory-intensive.
    """
    
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = channels
        
        # Linear projections with reduced dimensionality
        self.key_conv = nn.Conv2d(channels, channels // reduction, 1)
        self.query_conv = nn.Conv2d(channels, channels // reduction, 1)
        self.value_conv = nn.Conv2d(channels, channels, 1)
        
        # Output
        self.out_conv = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Project to Q, K, V
        query = self.query_conv(x).view(B, -1, H * W)  # (B, C', N)
        key = self.key_conv(x).view(B, -1, H * W)      # (B, C', N)
        value = self.value_conv(x).view(B, C, H * W)   # (B, C, N)
        
        # Efficient attention: softmax over spatial, then matmul
        # This gives O(N) instead of O(N^2) complexity
        key = F.softmax(key, dim=-1)
        query = F.softmax(query, dim=1)
        
        # Context: (B, C', C)
        context = torch.bmm(key, value.transpose(1, 2))
        
        # Output: (B, C', N) -> (B, C, N)
        out = torch.bmm(query.transpose(1, 2), context).transpose(1, 2)
        out = out.view(B, C, H, W)
        
        out = self.out_conv(out)
        out = self.gamma * out + x
        
        return out


class SpatialChannelAttention(nn.Module):
    """
    Combined spatial and channel attention (CBAM-style).
    
    Applies channel attention followed by spatial attention
    for comprehensive feature refinement.
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        
        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Channel attention
        ca = self.channel_attention(x).view(B, C, 1, 1)
        x = x * ca
        
        # Spatial attention
        avg_pool = x.mean(dim=1, keepdim=True)
        max_pool = x.max(dim=1, keepdim=True)[0]
        spatial_input = torch.cat([avg_pool, max_pool], dim=1)
        sa = self.spatial_attention(spatial_input)
        x = x * sa
        
        return x
