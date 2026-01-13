"""
Intensity Loss

Ensures fused image preserves maximum intensity from source images.
L_int = (1/HW) * ||I_f - max(I_ir, I_vis)||
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntensityLoss(nn.Module):
    """
    Intensity Loss for preserving maximum intensity.
    
    Ensures the fused image has intensity values close to the
    maximum of the source images at each pixel.
    
    Args:
        reduction (str): 'mean' or 'sum'
        p (int): Norm degree (1 for L1, 2 for L2)
    """
    
    def __init__(self, reduction: str = 'mean', p: int = 1):
        super().__init__()
        self.reduction = reduction
        self.p = p
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute intensity loss.
        
        Args:
            ir: Infrared image (B, 1, H, W)
            vis: Visible image (B, 3, H, W)
            fused: Fused image (B, C, H, W)
            
        Returns:
            Intensity loss value
        """
        # Convert to same number of channels
        if ir.shape[1] == 1 and vis.shape[1] == 3:
            # Repeat IR to 3 channels for comparison
            ir_expanded = ir.repeat(1, 3, 1, 1)
        else:
            ir_expanded = ir
        
        if fused.shape[1] != vis.shape[1]:
            if fused.shape[1] == 1:
                fused = fused.repeat(1, vis.shape[1], 1, 1)
        
        # Compute maximum intensity target
        target = torch.max(ir_expanded, vis)
        
        # Compute loss
        if self.p == 1:
            loss = torch.abs(fused - target)
        else:
            loss = (fused - target) ** 2
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class AdaptiveIntensityLoss(nn.Module):
    """
    Adaptive Intensity Loss with learned weighting.
    
    Learns to weight intensity contributions from different sources
    based on local content.
    """
    
    def __init__(self, in_channels: int = 4, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        
        # Weight prediction network
        self.weight_net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, 1),
            nn.Softmax(dim=1)
        )
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        # Prepare inputs for weight prediction
        if ir.shape[1] == 1:
            ir_input = ir
        else:
            ir_input = ir.mean(dim=1, keepdim=True)
        
        vis_gray = vis.mean(dim=1, keepdim=True) if vis.shape[1] > 1 else vis
        
        # Concatenate for weight prediction
        concat = torch.cat([ir_input, vis_gray, fused.mean(dim=1, keepdim=True), 
                           torch.abs(ir_input - vis_gray)], dim=1)
        
        # Predict weights
        weights = self.weight_net(concat)
        w_ir = weights[:, 0:1]
        w_vis = weights[:, 1:2]
        
        # Weighted intensity target
        if ir.shape[1] == 1:
            ir_expanded = ir.repeat(1, fused.shape[1], 1, 1)
        else:
            ir_expanded = ir
        
        target = w_ir * ir_expanded + w_vis * vis
        
        # Loss
        loss = torch.abs(fused - target)
        
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()


class MaxIntensityLoss(nn.Module):
    """
    Max-pooled intensity loss focusing on salient regions.
    """
    
    def __init__(self, pool_size: int = 4, reduction: str = 'mean'):
        super().__init__()
        self.pool_size = pool_size
        self.reduction = reduction
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        # Max pool to focus on salient regions
        ir_pool = F.max_pool2d(ir, self.pool_size)
        vis_pool = F.max_pool2d(vis.mean(dim=1, keepdim=True), self.pool_size)
        fused_pool = F.max_pool2d(fused.mean(dim=1, keepdim=True), self.pool_size)
        
        # Target is max of pooled sources
        target = torch.max(ir_pool, vis_pool)
        
        loss = torch.abs(fused_pool - target)
        
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()
