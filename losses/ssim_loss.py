"""
SSIM Loss

Structural Similarity Index loss for image fusion quality.
L_SSIM = L_SSIM(I_ir, I_f) + L_SSIM(I_vis, I_f)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SSIMLoss(nn.Module):
    """
    Structural Similarity Index Measure (SSIM) Loss.
    
    Computes SSIM between two images and returns 1 - SSIM as loss.
    Used to ensure the fused image preserves structural information
    from both source modalities.
    
    Args:
        window_size (int): Size of the Gaussian window
        sigma (float): Standard deviation of Gaussian window
        reduction (str): 'mean' or 'sum' or 'none'
    """
    
    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        reduction: str = 'mean',
        val_range: float = 1.0
    ):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.reduction = reduction
        self.val_range = val_range
        
        # Create Gaussian window
        self.register_buffer('window', self._create_window(window_size, sigma))
        
        # SSIM constants
        self.C1 = (0.01 * val_range) ** 2
        self.C2 = (0.03 * val_range) ** 2
        
    def _create_window(self, window_size: int, sigma: float) -> torch.Tensor:
        """Create 2D Gaussian window."""
        coords = torch.arange(window_size).float() - window_size // 2
        g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g1d = g1d / g1d.sum()
        g2d = g1d.unsqueeze(1) @ g1d.unsqueeze(0)
        return g2d.unsqueeze(0).unsqueeze(0)
    
    def _ssim(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute SSIM and contrast sensitivity."""
        # Handle different number of channels
        C = img1.shape[1]
        window = self.window.repeat(C, 1, 1, 1).to(img1.device)
        
        # Compute means
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=C)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=C)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Compute variances
        sigma1_sq = F.conv2d(img1 ** 2, window, padding=self.window_size // 2, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(img2 ** 2, window, padding=self.window_size // 2, groups=C) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=C) - mu1_mu2
        
        # SSIM formula
        ssim_num = (2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)
        ssim_den = (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2)
        ssim_map = ssim_num / ssim_den
        
        # Contrast sensitivity
        cs_map = (2 * sigma12 + self.C2) / (sigma1_sq + sigma2_sq + self.C2)
        
        return ssim_map, cs_map
    
    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        as_loss: bool = True
    ) -> torch.Tensor:
        """
        Compute SSIM loss between two images.
        
        Args:
            img1: First image (B, C, H, W)
            img2: Second image (B, C, H, W)
            as_loss: If True, returns 1 - SSIM; else returns SSIM
            
        Returns:
            SSIM loss or SSIM value
        """
        # Handle channel mismatch
        if img1.shape[1] != img2.shape[1]:
            if img1.shape[1] == 1:
                img1 = img1.repeat(1, img2.shape[1], 1, 1)
            elif img2.shape[1] == 1:
                img2 = img2.repeat(1, img1.shape[1], 1, 1)
        
        ssim_map, _ = self._ssim(img1, img2)
        
        if self.reduction == 'mean':
            ssim = ssim_map.mean()
        elif self.reduction == 'sum':
            ssim = ssim_map.sum()
        else:
            ssim = ssim_map
        
        if as_loss:
            return 1 - ssim
        return ssim


class MS_SSIMLoss(nn.Module):
    """
    Multi-Scale SSIM Loss.
    
    Computes SSIM at multiple scales for better quality assessment.
    """
    
    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        weights: list = None,
        val_range: float = 1.0
    ):
        super().__init__()
        
        if weights is None:
            weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        
        self.weights = weights
        self.num_scales = len(weights)
        
        self.ssim = SSIMLoss(window_size, sigma, reduction='none', val_range=val_range)
        
    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """Compute MS-SSIM loss."""
        device = img1.device
        
        msssim_vals = []
        cs_vals = []
        
        for i in range(self.num_scales):
            ssim_map, cs_map = self.ssim._ssim(img1, img2)
            
            # Average over spatial dimensions
            ssim_val = ssim_map.mean(dim=[2, 3])
            cs_val = cs_map.mean(dim=[2, 3])
            
            msssim_vals.append(ssim_val)
            cs_vals.append(cs_val)
            
            # Downsample for next scale
            if i < self.num_scales - 1:
                img1 = F.avg_pool2d(img1, 2)
                img2 = F.avg_pool2d(img2, 2)
        
        # Combine scales
        weights = torch.tensor(self.weights, device=device)
        
        # Use CS for all scales except last, use SSIM for last
        ms_ssim = torch.ones_like(msssim_vals[0])
        for i in range(self.num_scales - 1):
            ms_ssim = ms_ssim * (cs_vals[i] ** weights[i])
        ms_ssim = ms_ssim * (msssim_vals[-1] ** weights[-1])
        
        # Return as loss
        return 1 - ms_ssim.mean()


class FusionSSIMLoss(nn.Module):
    """
    SSIM loss specifically for fusion: combines SSIM with both source images.
    
    L_SSIM = L_SSIM(I_ir, I_f) + L_SSIM(I_vis, I_f)
    """
    
    def __init__(self, **kwargs):
        super().__init__()
        self.ssim = SSIMLoss(**kwargs)
        
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute fusion SSIM loss.
        
        Args:
            ir: Infrared image
            vis: Visible image
            fused: Fused image
            
        Returns:
            Combined SSIM loss
        """
        loss_ir = self.ssim(ir, fused)
        loss_vis = self.ssim(vis, fused)
        
        return loss_ir + loss_vis
