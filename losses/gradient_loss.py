"""
Gradient Loss

Preserves edge and texture information in fused images.
L_grad = (1/HW) * ||∇I_f - max(∇I_ir, ∇I_vis)||
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientLoss(nn.Module):
    """
    Gradient Loss for preserving edges and textures.
    
    Computes the difference between gradients of fused image
    and maximum gradients from source images.
    
    Args:
        reduction (str): 'mean' or 'sum'
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        
        # Sobel kernels for gradient computation
        self.register_buffer('sobel_x', torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ]).float().view(1, 1, 3, 3))
        
        self.register_buffer('sobel_y', torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ]).float().view(1, 1, 3, 3))
    
    def _compute_gradient(self, img: torch.Tensor) -> torch.Tensor:
        """Compute gradient magnitude of image."""
        B, C, H, W = img.shape
        
        # Expand kernels for all channels
        sobel_x = self.sobel_x.to(img.device).repeat(C, 1, 1, 1)
        sobel_y = self.sobel_y.to(img.device).repeat(C, 1, 1, 1)
        
        # Compute gradients
        grad_x = F.conv2d(img, sobel_x, padding=1, groups=C)
        grad_y = F.conv2d(img, sobel_y, padding=1, groups=C)
        
        # Gradient magnitude
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        return grad_mag
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gradient loss.
        
        Args:
            ir: Infrared image (B, 1, H, W)
            vis: Visible image (B, 3, H, W)
            fused: Fused image (B, C, H, W)
            
        Returns:
            Gradient loss value
        """
        # Handle channel mismatch by converting to grayscale
        if ir.shape[1] == 1:
            ir_gray = ir
        else:
            ir_gray = 0.299 * ir[:, 0:1] + 0.587 * ir[:, 1:2] + 0.114 * ir[:, 2:3]
        
        if vis.shape[1] == 3:
            vis_gray = 0.299 * vis[:, 0:1] + 0.587 * vis[:, 1:2] + 0.114 * vis[:, 2:3]
        else:
            vis_gray = vis
        
        if fused.shape[1] == 3:
            fused_gray = 0.299 * fused[:, 0:1] + 0.587 * fused[:, 1:2] + 0.114 * fused[:, 2:3]
        else:
            fused_gray = fused
        
        # Compute gradients
        grad_ir = self._compute_gradient(ir_gray)
        grad_vis = self._compute_gradient(vis_gray)
        grad_fused = self._compute_gradient(fused_gray)
        
        # Target: maximum gradient from sources
        grad_max = torch.max(grad_ir, grad_vis)
        
        # Loss: difference between fused gradient and max gradient
        loss = torch.abs(grad_fused - grad_max)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class LaplacianGradientLoss(nn.Module):
    """
    Laplacian-based gradient loss for sharper edges.
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        
        # Laplacian kernel
        self.register_buffer('laplacian', torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ]).float().view(1, 1, 3, 3))
    
    def _compute_laplacian(self, img: torch.Tensor) -> torch.Tensor:
        """Compute Laplacian of image."""
        C = img.shape[1]
        kernel = self.laplacian.to(img.device).repeat(C, 1, 1, 1)
        return F.conv2d(img, kernel, padding=1, groups=C)
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        """Compute Laplacian gradient loss."""
        lap_ir = self._compute_laplacian(ir if ir.shape[1] == 1 else ir.mean(dim=1, keepdim=True))
        lap_vis = self._compute_laplacian(vis.mean(dim=1, keepdim=True) if vis.shape[1] > 1 else vis)
        lap_fused = self._compute_laplacian(fused.mean(dim=1, keepdim=True) if fused.shape[1] > 1 else fused)
        
        # Max absolute Laplacian
        lap_max = torch.max(torch.abs(lap_ir), torch.abs(lap_vis))
        
        loss = torch.abs(torch.abs(lap_fused) - lap_max)
        
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()
