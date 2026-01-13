"""
Encoder-Decoder Architecture for Fusion Network

Dual-branch encoder for IR and visible images, with shared decoder
for generating fused output. Includes DE module integration points.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from .discriminative_enhancer import DiscriminativeEnhancer
from .attention import SelfAttention, EfficientAttention


class ConvBlock(nn.Module):
    """Basic convolution block with BatchNorm and activation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_bn: bool = True,
        activation: str = 'relu'
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn)
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        
        if activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == 'silu':
            layers.append(nn.SiLU(inplace=True))
        elif activation == 'none':
            pass
            
        self.block = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Residual block with optional Discriminative Enhancer."""
    
    def __init__(
        self,
        channels: int,
        use_de: bool = True,
        activation: str = 'relu'
    ):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, activation=activation)
        self.conv2 = ConvBlock(channels, channels, activation='none')
        
        self.use_de = use_de
        if use_de:
            self.de = DiscriminativeEnhancer(channels)
        
        self.activation = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        
        if self.use_de:
            out = self.de(out)
        
        out = out + residual
        out = self.activation(out)
        return out


class DownBlock(nn.Module):
    """Downsampling block for encoder."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_de: bool = True,
        num_residual: int = 2
    ):
        super().__init__()
        
        # Downsampling conv
        self.down = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        
        # Residual blocks
        self.residuals = nn.Sequential(*[
            ResidualBlock(out_channels, use_de=use_de)
            for _ in range(num_residual)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.residuals(x)
        return x


class UpBlock(nn.Module):
    """Upsampling block for decoder."""
    
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_de: bool = True,
        num_residual: int = 2
    ):
        super().__init__()
        
        # Upsampling
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2)
        
        # Skip connection fusion
        self.skip_conv = nn.Conv2d(skip_channels, in_channels // 2, 1)
        
        # After concatenation
        self.conv = ConvBlock(in_channels, out_channels)
        
        # Residual blocks with DE
        self.residuals = nn.Sequential(*[
            ResidualBlock(out_channels, use_de=use_de)
            for _ in range(num_residual)
        ])
        
    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = self.up(x)
        
        if skip is not None:
            skip = self.skip_conv(skip)
            # Handle size mismatch
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        
        x = self.conv(x)
        x = self.residuals(x)
        return x


class FusionEncoder(nn.Module):
    """
    Dual-branch encoder for IR and visible images.
    
    Each branch processes its modality independently, producing
    multi-scale feature maps for skip connections and fusion.
    
    Args:
        ir_channels (int): Input channels for IR (usually 1)
        vis_channels (int): Input channels for visible (usually 3)
        base_channels (int): Base channel count
        channel_multipliers (list): Channel multipliers for each level
        use_de (bool): Whether to use Discriminative Enhancer
    """
    
    def __init__(
        self,
        ir_channels: int = 1,
        vis_channels: int = 3,
        base_channels: int = 64,
        channel_multipliers: List[int] = [1, 2, 4, 8],
        use_de: bool = True
    ):
        super().__init__()
        self.num_levels = len(channel_multipliers)
        
        channels = [base_channels * m for m in channel_multipliers]
        
        # Initial convolution for IR branch
        self.ir_stem = nn.Sequential(
            ConvBlock(ir_channels, base_channels, kernel_size=7, padding=3),
            ResidualBlock(base_channels, use_de=use_de)
        )
        
        # Initial convolution for visible branch
        self.vis_stem = nn.Sequential(
            ConvBlock(vis_channels, base_channels, kernel_size=7, padding=3),
            ResidualBlock(base_channels, use_de=use_de)
        )
        
        # Downsampling blocks for IR
        self.ir_downs = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.ir_downs.append(
                DownBlock(channels[i], channels[i + 1], use_de=use_de)
            )
        
        # Downsampling blocks for visible
        self.vis_downs = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.vis_downs.append(
                DownBlock(channels[i], channels[i + 1], use_de=use_de)
            )
        
        # Bottleneck attention
        self.ir_attention = EfficientAttention(channels[-1])
        self.vis_attention = EfficientAttention(channels[-1])
        
        self.channels = channels
        
    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Forward pass through both encoder branches.
        
        Args:
            ir: Infrared image (B, 1, H, W)
            vis: Visible image (B, 3, H, W)
            
        Returns:
            ir_features: List of IR features at each scale
            vis_features: List of visible features at each scale
            ir_bottleneck: IR bottleneck features
            vis_bottleneck: Visible bottleneck features
        """
        # Stem
        ir_feat = self.ir_stem(ir)
        vis_feat = self.vis_stem(vis)
        
        ir_features = [ir_feat]
        vis_features = [vis_feat]
        
        # Downsampling
        for ir_down, vis_down in zip(self.ir_downs, self.vis_downs):
            ir_feat = ir_down(ir_feat)
            vis_feat = vis_down(vis_feat)
            ir_features.append(ir_feat)
            vis_features.append(vis_feat)
        
        # Bottleneck attention
        ir_bottleneck = self.ir_attention(ir_features[-1])
        vis_bottleneck = self.vis_attention(vis_features[-1])
        
        return ir_features, vis_features, ir_bottleneck, vis_bottleneck


class FusionDecoder(nn.Module):
    """
    Decoder for generating fused image from encoded features.
    
    Takes fused features from bottleneck and skip connections
    to progressively upsample and generate the fused output.
    
    Args:
        channels (list): Channel counts at each level (from encoder)
        output_channels (int): Output image channels (1 or 3)
        use_de (bool): Whether to use Discriminative Enhancer
    """
    
    def __init__(
        self,
        channels: List[int] = [64, 128, 256, 512],
        output_channels: int = 3,
        use_de: bool = True
    ):
        super().__init__()
        
        # Reverse channels for decoder
        dec_channels = channels[::-1]
        
        # Upsampling blocks
        self.ups = nn.ModuleList()
        for i in range(len(dec_channels) - 1):
            self.ups.append(
                UpBlock(
                    dec_channels[i],
                    dec_channels[i + 1] * 2,  # Skip from both branches
                    dec_channels[i + 1],
                    use_de=use_de
                )
            )
        
        # Final output convolution
        self.output_conv = nn.Sequential(
            ConvBlock(dec_channels[-1], dec_channels[-1] // 2),
            nn.Conv2d(dec_channels[-1] // 2, output_channels, 3, padding=1),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
    def forward(
        self,
        bottleneck: torch.Tensor,
        ir_skips: List[torch.Tensor],
        vis_skips: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Decode fused features to output image.
        
        Args:
            bottleneck: Fused bottleneck features
            ir_skips: Skip connections from IR encoder (reversed order)
            vis_skips: Skip connections from visible encoder (reversed order)
            
        Returns:
            Fused output image (B, C_out, H, W)
        """
        x = bottleneck
        
        # Reverse skips for decoder order
        ir_skips = ir_skips[::-1][1:]  # Exclude bottleneck
        vis_skips = vis_skips[::-1][1:]
        
        for up, ir_skip, vis_skip in zip(self.ups, ir_skips, vis_skips):
            # Concatenate skips from both branches
            skip = torch.cat([ir_skip, vis_skip], dim=1)
            x = up(x, skip)
        
        # Final output
        out = self.output_conv(x)
        
        return out


class SharedEncoder(nn.Module):
    """
    Shared encoder for processing both modalities together.
    
    Alternative to dual-branch: concatenates IR and visible
    and processes through a single encoder.
    """
    
    def __init__(
        self,
        in_channels: int = 4,  # 1 IR + 3 visible
        base_channels: int = 64,
        channel_multipliers: List[int] = [1, 2, 4, 8],
        use_de: bool = True
    ):
        super().__init__()
        
        channels = [base_channels * m for m in channel_multipliers]
        
        # Stem
        self.stem = nn.Sequential(
            ConvBlock(in_channels, base_channels, kernel_size=7, padding=3),
            ResidualBlock(base_channels, use_de=use_de)
        )
        
        # Downsampling
        self.downs = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.downs.append(
                DownBlock(channels[i], channels[i + 1], use_de=use_de)
            )
        
        self.attention = EfficientAttention(channels[-1])
        self.channels = channels
        
    def forward(self, ir: torch.Tensor, vis: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        # Concatenate modalities
        x = torch.cat([ir, vis], dim=1)
        
        x = self.stem(x)
        features = [x]
        
        for down in self.downs:
            x = down(x)
            features.append(x)
        
        bottleneck = self.attention(features[-1])
        
        return features, bottleneck
