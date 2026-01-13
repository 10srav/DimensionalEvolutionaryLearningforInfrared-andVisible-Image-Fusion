"""
Cross-Dimensional Embedding (CDE) Module

Implements the cross-dimensional feature embedding mechanism from DCEvo paper.
Integrates high-dimensional detection features into low-dimensional fusion features
using Q/K/V style attention (Equation 4).

F_ca = CDE(Q, K, V) where:
    Q = Detection features (F_pdet)
    K = Infrared features (F_ir)  
    V = Visible features (F_vis)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math


class CrossDimensionalEmbedding(nn.Module):
    """
    Cross-Dimensional Embedding (CDE) module.
    
    This module integrates detection features with fusion features using
    cross-attention mechanism. It enables object awareness in the fusion
    process by leveraging semantic information from the detection network.
    
    The attention flow:
        Q (Query): Detection features - provide object semantic information
        K (Key): IR features - thermal patterns
        V (Value): Visible features - texture/color details
        
    Output: Object-aware fused features combining all three modalities.
    
    Args:
        embed_dim (int): Embedding dimension
        num_heads (int): Number of attention heads
        dropout (float): Dropout probability
        qkv_bias (bool): Whether to use bias in QKV projections
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        qkv_bias: bool = True
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # Separate projections for Q, K, V from different sources
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)  # Detection
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)  # IR
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)  # Visible
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        # Layer normalization
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_k = nn.LayerNorm(embed_dim)
        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_out = nn.LayerNorm(embed_dim)
        
        # Learnable fusion weight
        self.fusion_weight = nn.Parameter(torch.ones(3) / 3)
        
    def forward(
        self,
        det_feat: torch.Tensor,
        ir_feat: torch.Tensor,
        vis_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Perform cross-dimensional embedding.
        
        Args:
            det_feat: Detection features (B, C, H, W) - serves as Query
            ir_feat: IR encoder features (B, C, H, W) - serves as Key
            vis_feat: Visible encoder features (B, C, H, W) - serves as Value
            
        Returns:
            Fused features (B, C, H, W) with object awareness
        """
        B, C, H, W = ir_feat.shape
        N = H * W  # Number of spatial tokens
        
        # Ensure all features have same spatial dimensions
        if det_feat.shape[-2:] != (H, W):
            det_feat = F.interpolate(det_feat, size=(H, W), mode='bilinear', align_corners=False)
        if vis_feat.shape[-2:] != (H, W):
            vis_feat = F.interpolate(vis_feat, size=(H, W), mode='bilinear', align_corners=False)
        
        # Reshape to (B, N, C) for attention
        det_tokens = rearrange(det_feat, 'b c h w -> b (h w) c')
        ir_tokens = rearrange(ir_feat, 'b c h w -> b (h w) c')
        vis_tokens = rearrange(vis_feat, 'b c h w -> b (h w) c')
        
        # Normalize
        det_tokens = self.norm_q(det_tokens)
        ir_tokens = self.norm_k(ir_tokens)
        vis_tokens = self.norm_v(vis_tokens)
        
        # Project to Q, K, V
        Q = self.q_proj(det_tokens)  # (B, N, C) - from detection
        K = self.k_proj(ir_tokens)   # (B, N, C) - from IR
        V = self.v_proj(vis_tokens)  # (B, N, C) - from visible
        
        # Reshape for multi-head attention
        Q = rearrange(Q, 'b n (h d) -> b h n d', h=self.num_heads)
        K = rearrange(K, 'b n (h d) -> b h n d', h=self.num_heads)
        V = rearrange(V, 'b n (h d) -> b h n d', h=self.num_heads)
        
        # Scaled dot-product attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, h, N, N)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention to values
        out = torch.matmul(attn, V)  # (B, h, N, d)
        
        # Reshape back
        out = rearrange(out, 'b h n d -> b n (h d)')
        
        # Output projection
        out = self.out_proj(out)
        out = self.proj_dropout(out)
        
        # Add residual connection with weighted sum of original features
        weights = F.softmax(self.fusion_weight, dim=0)
        residual = weights[0] * det_tokens + weights[1] * ir_tokens + weights[2] * vis_tokens
        out = self.norm_out(out + residual)
        
        # Reshape back to spatial format
        out = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)
        
        return out


class CrossDimensionalEmbeddingV2(nn.Module):
    """
    Enhanced CDE with bidirectional cross-attention.
    
    This version performs attention in both directions:
    1. Detection → Fusion: Object semantics guide fusion
    2. Fusion → Detection: Fusion features refine detection understanding
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_bidirectional: bool = True
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_bidirectional = use_bidirectional
        
        # Forward attention: Det(Q) x IR(K) x Vis(V)
        self.forward_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # Backward attention: Fusion(Q) x Det(K) x Det(V)
        if use_bidirectional:
            self.backward_attn = nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=True
            )
        
        # Feature projection layers
        self.proj_det = nn.Conv2d(embed_dim, embed_dim, 1)
        self.proj_ir = nn.Conv2d(embed_dim, embed_dim, 1)
        self.proj_vis = nn.Conv2d(embed_dim, embed_dim, 1)
        
        # Output fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(embed_dim * 2 if use_bidirectional else embed_dim, embed_dim, 3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 1)
        )
        
        # Normalization
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(
        self,
        det_feat: torch.Tensor,
        ir_feat: torch.Tensor,
        vis_feat: torch.Tensor
    ) -> torch.Tensor:
        B, C, H, W = ir_feat.shape
        
        # Project features
        det = self.proj_det(det_feat)
        ir = self.proj_ir(ir_feat)
        vis = self.proj_vis(vis_feat)
        
        # Resize if needed
        if det.shape[-2:] != (H, W):
            det = F.interpolate(det, size=(H, W), mode='bilinear', align_corners=False)
        
        # Flatten for attention
        det_flat = rearrange(det, 'b c h w -> b (h w) c')
        ir_flat = rearrange(ir, 'b c h w -> b (h w) c')
        vis_flat = rearrange(vis, 'b c h w -> b (h w) c')
        
        # Forward attention: Detection guides fusion of IR+Vis
        # Concatenate IR and Vis for combined K, V
        fusion_kv = (ir_flat + vis_flat) / 2
        forward_out, _ = self.forward_attn(det_flat, fusion_kv, fusion_kv)
        
        outputs = [forward_out]
        
        if self.use_bidirectional:
            # Backward attention: Fusion refines with detection
            backward_out, _ = self.backward_attn(forward_out, det_flat, det_flat)
            outputs.append(backward_out)
        
        # Combine outputs
        combined = torch.cat(outputs, dim=-1)  # (B, N, C*2) or (B, N, C)
        combined = rearrange(combined, 'b (h w) c -> b c h w', h=H, w=W)
        
        # Final fusion
        out = self.fusion(combined)
        
        return out


class HierarchicalCDE(nn.Module):
    """
    Hierarchical Cross-Dimensional Embedding for multi-scale feature fusion.
    
    Applies CDE at multiple feature pyramid levels and fuses results.
    This is particularly useful when detection network provides multi-scale
    features (e.g., FPN with P3, P4, P5).
    """
    
    def __init__(
        self,
        embed_dims: list = [128, 256, 512],
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_levels = len(embed_dims)
        
        # CDE module for each level
        self.cde_modules = nn.ModuleList([
            CrossDimensionalEmbedding(dim, num_heads, dropout)
            for dim in embed_dims
        ])
        
        # Upsampling and channel alignment for feature pyramid
        self.upsample_convs = nn.ModuleList([
            nn.Conv2d(dim, embed_dims[0], 1)
            for dim in embed_dims
        ])
        
        # Final fusion
        self.final_fusion = nn.Conv2d(embed_dims[0] * len(embed_dims), embed_dims[0], 1)
        
    def forward(
        self,
        det_feats: list,  # [P3, P4, P5] from FPN
        ir_feats: list,   # Multi-scale IR features
        vis_feats: list   # Multi-scale Vis features
    ) -> torch.Tensor:
        """
        Args:
            det_feats: List of detection features at different scales
            ir_feats: List of IR features at different scales
            vis_feats: List of visible features at different scales
            
        Returns:
            Fused feature at the highest resolution
        """
        target_size = ir_feats[0].shape[-2:]
        
        fused_outputs = []
        for i, (cde, upsample) in enumerate(zip(self.cde_modules, self.upsample_convs)):
            # Apply CDE at each level
            fused = cde(det_feats[i], ir_feats[i], vis_feats[i])
            
            # Upsample to target size and align channels
            fused = upsample(fused)
            if fused.shape[-2:] != target_size:
                fused = F.interpolate(fused, size=target_size, mode='bilinear', align_corners=False)
            
            fused_outputs.append(fused)
        
        # Concatenate and fuse
        concat = torch.cat(fused_outputs, dim=1)
        out = self.final_fusion(concat)
        
        return out
