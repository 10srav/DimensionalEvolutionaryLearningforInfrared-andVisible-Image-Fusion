"""
Combined Loss for DCEvo Training

L_total = α1*L_SSIM + α2*L_deco + α3*L_grad + α4*L_int + β1*L_cls + β2*L_box + β3*L_dfl

Coefficients are optimized by the Evolutionary Algorithm.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
import numpy as np

from .ssim_loss import SSIMLoss, FusionSSIMLoss
from .gradient_loss import GradientLoss
from .intensity_loss import IntensityLoss
from .decomposition_loss import DecompositionLoss
from .detection_losses import DetectionLoss


class CombinedLoss(nn.Module):
    """
    Combined Loss for DCEvo.
    
    Combines fusion losses and detection losses with learnable
    or EA-optimized coefficients.
    
    Fusion Loss: L_Fu = L_SSIM + L_deco + L_grad + L_int
    Detection Loss: L_Det = L_cls + L_box + L_dfl
    
    Args:
        coefficients (dict): Initial loss coefficients
        use_detection (bool): Whether to include detection losses
    """
    
    def __init__(
        self,
        coefficients: Dict[str, float] = None,
        use_detection: bool = True
    ):
        super().__init__()
        
        # Default coefficients
        if coefficients is None:
            coefficients = {
                'alpha_ssim': 1.0,
                'alpha_deco': 0.5,
                'alpha_grad': 0.5,
                'alpha_int': 0.5,
                'beta_cls': 1.0,
                'beta_box': 1.0,
                'beta_dfl': 0.5
            }
        
        self.coefficients = coefficients
        self.use_detection = use_detection
        
        # Fusion losses
        self.ssim_loss = FusionSSIMLoss()
        self.deco_loss = DecompositionLoss()
        self.grad_loss = GradientLoss()
        self.int_loss = IntensityLoss()
        
        # Detection losses
        if use_detection:
            self.det_loss = DetectionLoss()
    
    def set_coefficients(self, coefficients: Dict[str, float]):
        """Update loss coefficients (called by EA)."""
        self.coefficients.update(coefficients)
    
    def get_coefficients(self) -> Dict[str, float]:
        """Get current coefficients."""
        return self.coefficients.copy()
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor,
        det_predictions: Optional[Dict] = None,
        det_targets: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            ir: Infrared image
            vis: Visible image
            fused: Fused output image
            det_predictions: Detection predictions (optional)
            det_targets: Detection targets (optional)
            
        Returns:
            Dictionary with individual losses and total
        """
        losses = {}
        device = fused.device
        
        # ============ Fusion Losses ============
        # SSIM loss
        losses['ssim'] = self.ssim_loss(ir, vis, fused)
        
        # Decomposition loss
        losses['deco'] = self.deco_loss(ir, vis, fused)
        
        # Gradient loss
        losses['grad'] = self.grad_loss(ir, vis, fused)
        
        # Intensity loss
        losses['int'] = self.int_loss(ir, vis, fused)
        
        # Weighted fusion loss
        losses['fusion'] = (
            self.coefficients['alpha_ssim'] * losses['ssim'] +
            self.coefficients['alpha_deco'] * losses['deco'] +
            self.coefficients['alpha_grad'] * losses['grad'] +
            self.coefficients['alpha_int'] * losses['int']
        )
        
        # ============ Detection Losses ============
        if self.use_detection and det_predictions is not None and det_targets is not None:
            det_losses = self.det_loss(det_predictions, det_targets)
            
            losses['cls'] = det_losses['cls']
            losses['box'] = det_losses['box']
            losses['dfl'] = det_losses['dfl']
            
            losses['detection'] = (
                self.coefficients['beta_cls'] * losses['cls'] +
                self.coefficients['beta_box'] * losses['box'] +
                self.coefficients['beta_dfl'] * losses['dfl']
            )
        else:
            losses['cls'] = torch.tensor(0.0, device=device)
            losses['box'] = torch.tensor(0.0, device=device)
            losses['dfl'] = torch.tensor(0.0, device=device)
            losses['detection'] = torch.tensor(0.0, device=device)
        
        # ============ Total Loss ============
        losses['total'] = losses['fusion'] + losses['detection']
        
        return losses


class AdaptiveCombinedLoss(nn.Module):
    """
    Adaptive Combined Loss with learned coefficients.
    
    Uses learnable parameters for loss weighting instead of
    or in addition to EA optimization.
    """
    
    def __init__(
        self,
        num_fusion_terms: int = 4,
        num_det_terms: int = 3,
        use_uncertainty: bool = True
    ):
        super().__init__()
        
        self.use_uncertainty = use_uncertainty
        
        if use_uncertainty:
            # Homoscedastic uncertainty weighting
            self.log_vars_fusion = nn.Parameter(torch.zeros(num_fusion_terms))
            self.log_vars_det = nn.Parameter(torch.zeros(num_det_terms))
        else:
            # Direct learnable weights
            self.fusion_weights = nn.Parameter(torch.ones(num_fusion_terms))
            self.det_weights = nn.Parameter(torch.ones(num_det_terms))
        
        # Individual losses
        self.ssim_loss = FusionSSIMLoss()
        self.deco_loss = DecompositionLoss()
        self.grad_loss = GradientLoss()
        self.int_loss = IntensityLoss()
        self.det_loss = DetectionLoss()
    
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        fused: torch.Tensor,
        det_predictions: Optional[Dict] = None,
        det_targets: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """Compute adaptively weighted loss."""
        losses = {}
        device = fused.device
        
        # Compute individual losses
        fusion_losses = [
            self.ssim_loss(ir, vis, fused),
            self.deco_loss(ir, vis, fused),
            self.grad_loss(ir, vis, fused),
            self.int_loss(ir, vis, fused)
        ]
        
        # Weight and combine
        if self.use_uncertainty:
            # Uncertainty weighting: loss_i / (2 * var_i) + 0.5 * log(var_i)
            weighted_fusion = sum([
                loss / (2 * torch.exp(log_var)) + 0.5 * log_var
                for loss, log_var in zip(fusion_losses, self.log_vars_fusion)
            ])
        else:
            # Softmax normalized weights
            weights = torch.softmax(self.fusion_weights, dim=0)
            weighted_fusion = sum([w * l for w, l in zip(weights, fusion_losses)])
        
        losses['fusion'] = weighted_fusion
        losses['ssim'] = fusion_losses[0]
        losses['deco'] = fusion_losses[1]
        losses['grad'] = fusion_losses[2]
        losses['int'] = fusion_losses[3]
        
        # Detection losses
        if det_predictions is not None and det_targets is not None:
            det_losses_dict = self.det_loss(det_predictions, det_targets)
            det_losses = [det_losses_dict['cls'], det_losses_dict['box'], det_losses_dict['dfl']]
            
            if self.use_uncertainty:
                weighted_det = sum([
                    loss / (2 * torch.exp(log_var)) + 0.5 * log_var
                    for loss, log_var in zip(det_losses, self.log_vars_det)
                ])
            else:
                weights = torch.softmax(self.det_weights, dim=0)
                weighted_det = sum([w * l for w, l in zip(weights, det_losses)])
            
            losses['detection'] = weighted_det
            losses['cls'] = det_losses[0]
            losses['box'] = det_losses[1]
            losses['dfl'] = det_losses[2]
        else:
            losses['detection'] = torch.tensor(0.0, device=device)
        
        losses['total'] = losses['fusion'] + losses.get('detection', 0)
        
        return losses
