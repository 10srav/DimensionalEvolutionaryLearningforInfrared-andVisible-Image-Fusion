# DCEvo Models Package
"""
DCEvo: Discriminative Cross-Dimensional Evolutionary Learning
for Infrared and Visible Image Fusion

Core model components:
- FusionNet: Main encoder-decoder fusion network
- DiscriminativeEnhancer: Object-background feature enhancement
- CrossDimensionalEmbedding: Detection-fusion feature integration
- PatchAlignment: Feature map alignment module
"""

from .discriminative_enhancer import DiscriminativeEnhancer
from .cross_dimensional_embedding import CrossDimensionalEmbedding
from .patch_alignment import PatchAlignment
from .encoder_decoder import FusionEncoder, FusionDecoder
from .attention import SelfAttention, MultiHeadAttention
from .detection_network import DetectionBackbone
from .dcevo import DCEvo

__all__ = [
    'DCEvo',
    'DiscriminativeEnhancer',
    'CrossDimensionalEmbedding',
    'PatchAlignment',
    'FusionEncoder',
    'FusionDecoder',
    'SelfAttention',
    'MultiHeadAttention',
    'DetectionBackbone',
]
