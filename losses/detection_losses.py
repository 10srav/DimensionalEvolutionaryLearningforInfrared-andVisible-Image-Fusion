"""
Detection Losses

Classification, Box (CIoU), and Distribution Focal Loss for object detection.
L_Det = L_cls + L_box + L_dfl
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import math


class ClassificationLoss(nn.Module):
    """
    Classification Loss (Binary Cross-Entropy).
    
    L_cls = -sum[y*log(1+e^(-ŷ)) + (1-y)*log(1+e^ŷ)]
    
    Args:
        reduction (str): 'mean' or 'sum'
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction=reduction)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute classification loss.
        
        Args:
            pred: Predicted logits (B, num_classes, H, W) or (B, N, num_classes)
            target: Target labels (same shape as pred or one-hot)
            
        Returns:
            Classification loss
        """
        return self.bce(pred, target.float())


class BoxLoss(nn.Module):
    """
    Box Regression Loss using CIoU (Complete IoU).
    
    CIoU = IoU - d²/c² - αv
    Where:
        d = Euclidean distance between box centers
        c = diagonal of smallest enclosing box
        v = aspect ratio consistency term
        α = weighting factor
    
    Args:
        reduction (str): 'mean' or 'sum'
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def _box_iou(
        self,
        box1: torch.Tensor,
        box2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute IoU and union area between boxes.
        
        Boxes in format [x1, y1, x2, y2].
        """
        # Intersection
        inter_x1 = torch.max(box1[..., 0], box2[..., 0])
        inter_y1 = torch.max(box1[..., 1], box2[..., 1])
        inter_x2 = torch.min(box1[..., 2], box2[..., 2])
        inter_y2 = torch.min(box1[..., 3], box2[..., 3])
        
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h
        
        # Areas
        area1 = (box1[..., 2] - box1[..., 0]) * (box1[..., 3] - box1[..., 1])
        area2 = (box2[..., 2] - box2[..., 0]) * (box2[..., 3] - box2[..., 1])
        
        union = area1 + area2 - inter_area
        
        iou = inter_area / (union + 1e-7)
        
        return iou, union
    
    def _ciou(
        self,
        pred_box: torch.Tensor,
        target_box: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute CIoU loss.
        
        Args:
            pred_box: Predicted boxes [x1, y1, x2, y2]
            target_box: Target boxes [x1, y1, x2, y2]
            
        Returns:
            CIoU values
        """
        # Basic IoU
        iou, _ = self._box_iou(pred_box, target_box)
        
        # Center distance
        pred_cx = (pred_box[..., 0] + pred_box[..., 2]) / 2
        pred_cy = (pred_box[..., 1] + pred_box[..., 3]) / 2
        target_cx = (target_box[..., 0] + target_box[..., 2]) / 2
        target_cy = (target_box[..., 1] + target_box[..., 3]) / 2
        
        d_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2
        
        # Enclosing box diagonal
        enc_x1 = torch.min(pred_box[..., 0], target_box[..., 0])
        enc_y1 = torch.min(pred_box[..., 1], target_box[..., 1])
        enc_x2 = torch.max(pred_box[..., 2], target_box[..., 2])
        enc_y2 = torch.max(pred_box[..., 3], target_box[..., 3])
        
        c_sq = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7
        
        # Aspect ratio term
        pred_w = pred_box[..., 2] - pred_box[..., 0]
        pred_h = pred_box[..., 3] - pred_box[..., 1]
        target_w = target_box[..., 2] - target_box[..., 0]
        target_h = target_box[..., 3] - target_box[..., 1]
        
        v = (4 / (math.pi ** 2)) * (
            torch.atan(target_w / (target_h + 1e-7)) - 
            torch.atan(pred_w / (pred_h + 1e-7))
        ) ** 2
        
        alpha = v / (1 - iou + v + 1e-7)
        
        ciou = iou - d_sq / c_sq - alpha * v
        
        return ciou
    
    def forward(
        self,
        pred_box: torch.Tensor,
        target_box: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute CIoU loss.
        
        Args:
            pred_box: Predicted boxes
            target_box: Target boxes
            
        Returns:
            CIoU loss (1 - CIoU)
        """
        ciou = self._ciou(pred_box, target_box)
        loss = 1 - ciou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class DFLLoss(nn.Module):
    """
    Distribution Focal Loss.
    
    Learns distributions over box offsets instead of point estimates.
    
    Args:
        reg_max (int): Maximum regression range
        reduction (str): 'mean' or 'sum'
    """
    
    def __init__(self, reg_max: int = 16, reduction: str = 'mean'):
        super().__init__()
        self.reg_max = reg_max
        self.reduction = reduction
    
    def forward(
        self,
        pred_dist: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute DFL loss.
        
        Args:
            pred_dist: Predicted distribution (B, N, 4, reg_max)
            target: Target box offsets (B, N, 4)
            
        Returns:
            DFL loss
        """
        # Convert target to distribution targets
        target_left = target.long().clamp(0, self.reg_max - 1)
        target_right = (target_left + 1).clamp(0, self.reg_max - 1)
        
        weight_left = target_right.float() - target
        weight_right = target - target_left.float()
        
        # Cross-entropy style loss
        loss_left = F.cross_entropy(
            pred_dist.view(-1, self.reg_max),
            target_left.view(-1),
            reduction='none'
        ) * weight_left.view(-1)
        
        loss_right = F.cross_entropy(
            pred_dist.view(-1, self.reg_max),
            target_right.view(-1),
            reduction='none'
        ) * weight_right.view(-1)
        
        loss = loss_left + loss_right
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class DetectionLoss(nn.Module):
    """
    Combined Detection Loss.
    
    L_Det = L_cls + L_box + L_dfl
    
    Args:
        num_classes (int): Number of detection classes
        reg_max (int): Maximum regression range for DFL
        cls_weight (float): Weight for classification loss
        box_weight (float): Weight for box loss
        dfl_weight (float): Weight for DFL loss
    """
    
    def __init__(
        self,
        num_classes: int = 80,
        reg_max: int = 16,
        cls_weight: float = 1.0,
        box_weight: float = 1.0,
        dfl_weight: float = 0.5
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight
        
        self.cls_loss = ClassificationLoss()
        self.box_loss = BoxLoss()
        self.dfl_loss = DFLLoss(reg_max=reg_max)
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined detection loss.
        
        Args:
            predictions: Dict with 'cls', 'box', 'dfl' predictions
            targets: Dict with 'cls', 'box' targets
            
        Returns:
            Dictionary with individual and total losses
        """
        losses = {}
        
        # Classification loss
        if 'cls' in predictions and 'cls' in targets:
            losses['cls'] = self.cls_weight * self.cls_loss(
                predictions['cls'], targets['cls']
            )
        else:
            losses['cls'] = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        
        # Box loss
        if 'box' in predictions and 'box' in targets:
            losses['box'] = self.box_weight * self.box_loss(
                predictions['box'], targets['box']
            )
        else:
            losses['box'] = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        
        # DFL loss
        if 'dfl' in predictions and 'box' in targets:
            losses['dfl'] = self.dfl_weight * self.dfl_loss(
                predictions['dfl'], targets['box']
            )
        else:
            losses['dfl'] = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        
        # Total
        losses['total'] = losses['cls'] + losses['box'] + losses['dfl']
        
        return losses


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL = -α(1-p)^γ * log(p) for positive class
    FL = -(1-α)p^γ * log(1-p) for negative class
    """
    
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """Compute focal loss."""
        # Sigmoid activation
        pred_prob = torch.sigmoid(pred)
        
        # Focal weight
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Alpha weighting
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        
        # BCE loss
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Focal loss
        loss = alpha_t * focal_weight * bce
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
