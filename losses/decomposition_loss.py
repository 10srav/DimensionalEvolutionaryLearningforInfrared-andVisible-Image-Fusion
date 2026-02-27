"""
Decomposition Loss

Correlates basic features from cross-modal inputs.
From CDDFuse paper, adapted for DCEvo.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecompositionLoss(nn.Module):
    """
    Decomposition Loss for feature correlation.
    
    Encourages the fused features to maintain correlation
    with decomposed base and detail layers from source images.
    
    Args:
        reduction (str): 'mean' or 'sum'
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        
        # Gaussian kernel for base layer extraction
        self.register_buffer('gaussian', self._create_gaussian_kernel(5, 1.5))
    
    def _create_gaussian_kernel(self, size: int, sigma: float) -> torch.Tensor:
        """Create 2D Gaussian kernel."""
        coords = torch.arange(size).float() - size // 2
        g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g1d = g1d / g1d.sum()
        g2d = g1d.unsqueeze(1) @ g1d.unsqueeze(0)
        return g2d.unsqueeze(0).unsqueeze(0)
    
    def _decompose(self, img: torch.Tensor) -> tuple:
        """Decompose image into base and detail layers."""
        C = img.shape[1]
        kernel = self.gaussian.to(img.device).repeat(C, 1, 1, 1)

        # Base layer: low-frequency component
        base = F.conv2d(img, kernel, padding=2, groups=C)
        
        # Detail layer: high-frequency component
        detail = img - base
        
        return base, detail
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute decomposition loss.
        
        Args:
            ir: Infrared image
            vis: Visible image
            fused: Fused image
            
        Returns:
            Decomposition loss value
        """
        # Expand IR to match fused channels if needed
        if ir.shape[1] == 1 and fused.shape[1] > 1:
            ir = ir.repeat(1, fused.shape[1], 1, 1)
        
        # Decompose all images
        ir_base, ir_detail = self._decompose(ir)
        vis_base, vis_detail = self._decompose(vis)
        fused_base, fused_detail = self._decompose(fused)
        
        # Base layer loss: fused base should average sources
        base_target = (ir_base + vis_base) / 2
        loss_base = torch.abs(fused_base - base_target)
        
        # Detail layer loss: fused detail should preserve max details
        detail_target = torch.max(torch.abs(ir_detail), torch.abs(vis_detail))
        loss_detail = torch.abs(torch.abs(fused_detail) - detail_target)
        
        # Combine losses
        loss = loss_base + loss_detail
        
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()


class CorrelationLoss(nn.Module):
    """
    Feature correlation loss between modalities.
    
    Ensures features from IR and visible are properly
    correlated in the fused output.
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize tensor to zero mean and unit variance."""
        mean = x.mean(dim=[2, 3], keepdim=True)
        std = x.std(dim=[2, 3], keepdim=True) + 1e-8
        return (x - mean) / std
    
    def forward(
        self,
        ir_feat: torch.Tensor,
        vis_feat: torch.Tensor,
        fused_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute feature correlation loss.
        
        Args:
            ir_feat: IR features
            vis_feat: Visible features  
            fused_feat: Fused features
            
        Returns:
            Correlation loss value
        """
        # Normalize features
        ir_norm = self._normalize(ir_feat)
        vis_norm = self._normalize(vis_feat)
        fused_norm = self._normalize(fused_feat)
        
        # Compute correlations
        corr_ir = (fused_norm * ir_norm).mean(dim=[2, 3])
        corr_vis = (fused_norm * vis_norm).mean(dim=[2, 3])
        
        # Fused should be correlated with both sources
        # Maximize both correlations (minimize negative)
        loss = 2 - (corr_ir.abs().mean() + corr_vis.abs().mean())
        
        return loss


class MultiScaleDecompositionLoss(nn.Module):
    """
    Multi-scale decomposition loss.
    
    Applies decomposition loss at multiple scales for
    better frequency preservation.
    """
    
    def __init__(self, num_scales: int = 3, reduction: str = 'mean'):
        super().__init__()
        self.num_scales = num_scales
        self.reduction = reduction
        
        self.decomp_loss = DecompositionLoss(reduction='none')
        
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        """Compute multi-scale decomposition loss."""
        total_loss = 0.0
        
        for scale in range(self.num_scales):
            loss = self.decomp_loss(ir, vis, fused)
            
            if self.reduction == 'mean':
                total_loss = total_loss + loss.mean()
            else:
                total_loss = total_loss + loss.sum()
            
            # Downsample for next scale
            if scale < self.num_scales - 1:
                ir = F.avg_pool2d(ir, 2)
                vis = F.avg_pool2d(vis, 2)
                fused = F.avg_pool2d(fused, 2)
        
        return total_loss / self.num_scales
