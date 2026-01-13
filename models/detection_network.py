"""
Detection Network Integration

Wrapper for YOLOv8s detection network to extract features
for cross-dimensional embedding and compute detection losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


class DetectionBackbone(nn.Module):
    """
    Detection network backbone for feature extraction.
    
    Wraps YOLOv8s to extract FPN features (P3, P4, P5) that will
    be used for cross-dimensional embedding with fusion features.
    
    Args:
        model_name (str): YOLO model variant
        pretrained (bool): Load pretrained weights
        feature_levels (list): Which FPN levels to extract
        freeze_backbone (bool): Whether to freeze backbone weights
    """
    
    def __init__(
        self,
        model_name: str = 'yolov8s',
        pretrained: bool = True,
        feature_levels: List[str] = ['P3', 'P4', 'P5'],
        freeze_backbone: bool = False
    ):
        super().__init__()
        self.model_name = model_name
        self.feature_levels = feature_levels
        
        # Try to load YOLOv8 from ultralytics
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(f'{model_name}.pt' if pretrained else f'{model_name}.yaml')
            self.yolo_available = True
        except ImportError:
            print("Warning: ultralytics not installed. Using placeholder backbone.")
            self.yolo_available = False
            self._create_placeholder_backbone()
        
        if freeze_backbone and self.yolo_available:
            self._freeze_backbone()
        
        # Feature channel dimensions for YOLOv8s FPN
        self.feature_channels = {
            'P3': 256,
            'P4': 512,
            'P5': 1024
        }
        
    def _create_placeholder_backbone(self):
        """Create a simple placeholder backbone for testing without YOLO."""
        self.placeholder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        # Simplified feature channels
        self.feature_channels = {
            'P3': 256,
            'P4': 256,
            'P5': 256
        }
        
    def _freeze_backbone(self):
        """Freeze backbone parameters."""
        if hasattr(self.yolo, 'model'):
            for param in self.yolo.model.parameters():
                param.requires_grad = False
    
    def _extract_yolo_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract FPN features from YOLO backbone."""
        features = {}
        
        if not self.yolo_available:
            # Use placeholder
            feat = self.placeholder(x)
            for level in self.feature_levels:
                features[level] = feat
            return features
        
        try:
            # Access YOLO model internals
            model = self.yolo.model
            
            # Run through backbone and neck
            # This varies by YOLO version, so we'll use a general approach
            with torch.no_grad():
                # Get intermediate features through hooks
                intermediate_features = []
                
                def hook_fn(module, input, output):
                    intermediate_features.append(output)
                
                # Register hooks on specific layers
                hooks = []
                layer_indices = [4, 6, 9]  # Approximate indices for P3, P4, P5 in YOLOv8
                
                for idx in layer_indices:
                    if idx < len(model.model):
                        hook = model.model[idx].register_forward_hook(hook_fn)
                        hooks.append(hook)
                
                # Forward pass
                _ = model(x)
                
                # Remove hooks
                for hook in hooks:
                    hook.remove()
                
                # Map to feature levels
                for i, level in enumerate(self.feature_levels):
                    if i < len(intermediate_features):
                        features[level] = intermediate_features[i]
                    else:
                        # Fallback: use last feature
                        features[level] = intermediate_features[-1]
                        
        except Exception as e:
            print(f"Warning: Failed to extract YOLO features: {e}")
            # Fallback to placeholder
            feat = self.placeholder(x) if hasattr(self, 'placeholder') else x
            for level in self.feature_levels:
                features[level] = feat
        
        return features
    
    def forward(
        self,
        x: torch.Tensor,
        return_detections: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Extract features and optionally run detection.
        
        Args:
            x: Input image (B, 3, H, W)
            return_detections: Whether to also return detection results
            
        Returns:
            Dictionary with FPN features and optional detections
        """
        # Extract backbone features
        features = self._extract_yolo_features(x)
        
        output = {'features': features}
        
        if return_detections and self.yolo_available:
            # Run full detection
            with torch.no_grad():
                results = self.yolo(x)
                output['detections'] = results
        
        return output
    
    def get_feature_channels(self) -> Dict[str, int]:
        """Get channel dimensions for each feature level."""
        return self.feature_channels


class DetectionHead(nn.Module):
    """
    Detection head for computing detection losses.
    
    Simplified detection head that can be trained jointly with
    the fusion network when YOLO weights are frozen.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 80,
        num_anchors: int = 3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Classification head
        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * num_classes, 1)
        )
        
        # Box regression head
        self.box_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * 4, 1)
        )
        
        # Distribution for DFL
        self.reg_max = 16
        self.dfl_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * 4 * self.reg_max, 1)
        )
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through detection head.
        
        Args:
            features: Input features (B, C, H, W)
            
        Returns:
            Dictionary with cls, box, and dfl predictions
        """
        cls_pred = self.cls_head(features)
        box_pred = self.box_head(features)
        dfl_pred = self.dfl_head(features)
        
        return {
            'cls': cls_pred,
            'box': box_pred,
            'dfl': dfl_pred
        }


class FeatureExtractor(nn.Module):
    """
    Simplified feature extractor for when YOLO is not available.
    
    Provides multi-scale features similar to FPN for testing.
    """
    
    def __init__(self, in_channels: int = 3, out_channels: List[int] = [256, 512, 1024]):
        super().__init__()
        
        # Build feature pyramid
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        
        self.layer1 = self._make_layer(64, 128, 2)
        self.layer2 = self._make_layer(128, 256, 2)
        self.layer3 = self._make_layer(256, 512, 2)
        self.layer4 = self._make_layer(512, 1024, 2)
        
        # Lateral connections for FPN
        self.lateral3 = nn.Conv2d(256, out_channels[0], 1)
        self.lateral4 = nn.Conv2d(512, out_channels[1], 1)
        self.lateral5 = nn.Conv2d(1024, out_channels[2], 1)
        
    def _make_layer(self, in_ch, out_ch, stride):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.conv1(x)
        
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        
        # FPN features
        p3 = self.lateral3(c3)
        p4 = self.lateral4(c4)
        p5 = self.lateral5(c5)
        
        return {
            'P3': p3,
            'P4': p4,
            'P5': p5
        }
