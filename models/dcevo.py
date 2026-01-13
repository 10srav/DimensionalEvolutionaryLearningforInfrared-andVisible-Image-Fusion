"""
DCEvo: Main Model

Discriminative Cross-Dimensional Evolutionary Learning for
Infrared and Visible Image Fusion.

This is the main model that integrates all components:
- Dual-branch encoder with Discriminative Enhancer (DE)
- Cross-Dimensional Embedding (CDE) for detection feature integration
- Detection network (YOLOv8s) for semantic guidance
- Fusion decoder for output generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional

from .encoder_decoder import FusionEncoder, FusionDecoder
from .discriminative_enhancer import DiscriminativeEnhancer
from .cross_dimensional_embedding import CrossDimensionalEmbedding
from .patch_alignment import PatchAlignment
from .detection_network import DetectionBackbone, FeatureExtractor
from .attention import SelfAttention


class DCEvo(nn.Module):
    """
    DCEvo: Discriminative Cross-Dimensional Evolutionary Learning.
    
    Main model for infrared and visible image fusion with task-driven
    learning guided by object detection features.
    
    Architecture:
        1. Dual-branch encoder processes IR and visible images separately
        2. Detection network extracts semantic features from visible image
        3. CDE module integrates detection features with fusion features
        4. Decoder generates fused output image
    
    Args:
        config (dict): Model configuration
        ir_channels (int): Input channels for IR images
        vis_channels (int): Input channels for visible images
        output_channels (int): Output image channels
        base_channels (int): Base channel count for encoder
        use_detection (bool): Whether to use detection network for CDE
        pretrained_det (bool): Use pretrained detection weights
    """
    
    def __init__(
        self,
        config: dict = None,
        ir_channels: int = 1,
        vis_channels: int = 3,
        output_channels: int = 3,
        base_channels: int = 64,
        use_detection: bool = True,
        pretrained_det: bool = True
    ):
        super().__init__()
        
        # Parse config if provided
        if config is not None:
            model_cfg = config.get('model', {})
            fusion_cfg = model_cfg.get('fusion', {})
            det_cfg = model_cfg.get('detection', {})
            cde_cfg = model_cfg.get('cde', {})
            
            ir_channels = fusion_cfg.get('input_channels', {}).get('ir', ir_channels)
            vis_channels = fusion_cfg.get('input_channels', {}).get('vis', vis_channels)
            output_channels = fusion_cfg.get('output_channels', output_channels)
            base_channels = fusion_cfg.get('encoder_channels', [64])[0]
            use_detection = fusion_cfg.get('use_cross_dim_embedding', use_detection)
        else:
            cde_cfg = {}
        
        self.use_detection = use_detection
        channel_multipliers = [1, 2, 4, 8]
        channels = [base_channels * m for m in channel_multipliers]
        
        # ============ Fusion Encoder ============
        self.encoder = FusionEncoder(
            ir_channels=ir_channels,
            vis_channels=vis_channels,
            base_channels=base_channels,
            channel_multipliers=channel_multipliers,
            use_de=True
        )
        
        # ============ Detection Network ============
        if use_detection:
            try:
                self.detection = DetectionBackbone(
                    model_name='yolov8s',
                    pretrained=pretrained_det,
                    feature_levels=['P3', 'P4', 'P5'],
                    freeze_backbone=True
                )
            except:
                # Fallback to simple feature extractor
                self.detection = FeatureExtractor(
                    in_channels=vis_channels,
                    out_channels=[256, 512, 1024]
                )
            
            # Patch alignment to match detection features with fusion features
            self.patch_align = PatchAlignment(
                det_channels=256,  # P3 channels
                fusion_channels=channels[-1]
            )
            
            # Cross-Dimensional Embedding
            self.cde = CrossDimensionalEmbedding(
                embed_dim=channels[-1],
                num_heads=cde_cfg.get('num_heads', 8),
                dropout=cde_cfg.get('dropout', 0.1)
            )
        
        # ============ Bottleneck Fusion ============
        # Fuse IR and visible bottleneck features
        self.bottleneck_fusion = nn.Sequential(
            nn.Conv2d(channels[-1] * 2, channels[-1], 1),
            nn.BatchNorm2d(channels[-1]),
            nn.ReLU(inplace=True),
            DiscriminativeEnhancer(channels[-1]),
            SelfAttention(channels[-1], num_heads=8)
        )
        
        # ============ Fusion Decoder ============
        self.decoder = FusionDecoder(
            channels=channels,
            output_channels=output_channels,
            use_de=True
        )
        
        # Store channels for loss computation
        self.channels = channels
        
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of DCEvo.
        
        Args:
            ir: Infrared image (B, 1, H, W)
            vis: Visible image (B, 3, H, W)
            return_features: Whether to return intermediate features
            
        Returns:
            Dictionary containing:
                - 'fused': Fused output image (B, C_out, H, W)
                - 'ir_features': IR encoder features (if return_features)
                - 'vis_features': Visible encoder features (if return_features)
                - 'det_features': Detection features (if return_features and use_detection)
        """
        outputs = {}
        
        # ============ Encode IR and Visible ============
        ir_features, vis_features, ir_bottleneck, vis_bottleneck = self.encoder(ir, vis)
        
        # ============ Get Detection Features ============
        if self.use_detection:
            # Use visible image for detection (could also use fused)
            det_output = self.detection(vis)
            
            if isinstance(det_output, dict):
                det_features = det_output.get('features', det_output)
            else:
                det_features = det_output
            
            # Get P3 features and align with fusion bottleneck
            if isinstance(det_features, dict):
                det_feat = det_features.get('P3', list(det_features.values())[0])
            else:
                det_feat = det_features
            
            aligned_det = self.patch_align(det_feat, ir_bottleneck.shape[-2:])
            
            # Cross-Dimensional Embedding
            fused_bottleneck = self.cde(aligned_det, ir_bottleneck, vis_bottleneck)
            
            if return_features:
                outputs['det_features'] = det_features
        else:
            # Simple concatenation fusion without CDE
            fused_bottleneck = torch.cat([ir_bottleneck, vis_bottleneck], dim=1)
            fused_bottleneck = self.bottleneck_fusion(fused_bottleneck)
        
        # ============ Decode to Fused Image ============
        fused = self.decoder(fused_bottleneck, ir_features, vis_features)
        
        outputs['fused'] = fused
        
        if return_features:
            outputs['ir_features'] = ir_features
            outputs['vis_features'] = vis_features
            outputs['bottleneck'] = fused_bottleneck
        
        return outputs
    
    def fuse(self, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        """
        Simple fusion interface - returns only fused image.
        
        Args:
            ir: Infrared image (B, 1, H, W)
            vis: Visible image (B, 3, H, W)
            
        Returns:
            Fused image (B, C_out, H, W)
        """
        outputs = self.forward(ir, vis, return_features=False)
        return outputs['fused']
    
    def get_detection_predictions(
        self,
        fused: torch.Tensor
    ) -> Optional[Dict]:
        """
        Run detection on fused image.
        
        Args:
            fused: Fused image (B, 3, H, W)
            
        Returns:
            Detection results if available
        """
        if self.use_detection and hasattr(self.detection, 'yolo_available'):
            if self.detection.yolo_available:
                output = self.detection(fused, return_detections=True)
                return output.get('detections')
        return None


class DCEvoLite(nn.Module):
    """
    Lightweight version of DCEvo for faster inference.
    
    Reduces model complexity by:
    - Using fewer channels
    - Simplified attention
    - Optional detection bypass
    """
    
    def __init__(
        self,
        ir_channels: int = 1,
        vis_channels: int = 3,
        output_channels: int = 3,
        base_channels: int = 32
    ):
        super().__init__()
        
        channels = [base_channels, base_channels * 2, base_channels * 4]
        
        # Simple shared encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(ir_channels + vis_channels, channels[0], 3, padding=1),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            DiscriminativeEnhancer(channels[0]),
            
            nn.Conv2d(channels[0], channels[1], 3, stride=2, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            DiscriminativeEnhancer(channels[1]),
            
            nn.Conv2d(channels[1], channels[2], 3, stride=2, padding=1),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
        )
        
        # Simple decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(channels[2], channels[1], 2, stride=2),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            DiscriminativeEnhancer(channels[1]),
            
            nn.ConvTranspose2d(channels[1], channels[0], 2, stride=2),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(channels[0], output_channels, 3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, ir: torch.Tensor, vis: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Concatenate inputs
        x = torch.cat([ir, vis], dim=1)
        
        # Encode and decode
        features = self.encoder(x)
        fused = self.decoder(features)
        
        return {'fused': fused}


def build_dcevo(config: dict = None, **kwargs) -> DCEvo:
    """
    Factory function to build DCEvo model.
    
    Args:
        config: Configuration dictionary
        **kwargs: Override config values
        
    Returns:
        DCEvo model instance
    """
    model = DCEvo(config=config, **kwargs)
    return model


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
