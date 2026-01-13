# DCEvo Losses Package
"""
Loss functions for DCEvo training.

Fusion losses:
- SSIM loss
- Gradient loss
- Intensity loss
- Decomposition loss

Detection losses:
- Classification loss
- Box regression loss (CIoU)
- Distribution Focal Loss (DFL)
"""

from .ssim_loss import SSIMLoss, MS_SSIMLoss
from .gradient_loss import GradientLoss
from .intensity_loss import IntensityLoss
from .decomposition_loss import DecompositionLoss
from .detection_losses import DetectionLoss, ClassificationLoss, BoxLoss, DFLLoss
from .combined_loss import CombinedLoss

__all__ = [
    'SSIMLoss',
    'MS_SSIMLoss',
    'GradientLoss',
    'IntensityLoss', 
    'DecompositionLoss',
    'DetectionLoss',
    'ClassificationLoss',
    'BoxLoss',
    'DFLLoss',
    'CombinedLoss',
]
