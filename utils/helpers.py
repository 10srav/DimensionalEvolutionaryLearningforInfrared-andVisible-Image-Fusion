"""
Helper Functions

Common utilities for image loading, saving, and tensor operations.
"""

import numpy as np
import torch
from pathlib import Path
from typing import Union, Tuple, Optional
from PIL import Image


def load_image(
    path: Union[str, Path],
    grayscale: bool = False,
    size: Optional[Tuple[int, int]] = None,
    normalize: bool = True
) -> np.ndarray:
    """
    Load image from file.
    
    Args:
        path: Path to image file
        grayscale: Convert to grayscale
        size: Optional resize (H, W)
        normalize: Normalize to [0, 1]
        
    Returns:
        Image as numpy array
    """
    img = Image.open(path)
    
    if grayscale:
        img = img.convert('L')
    else:
        img = img.convert('RGB')
    
    if size is not None:
        img = img.resize((size[1], size[0]), Image.BILINEAR)
    
    arr = np.array(img, dtype=np.float32)
    
    if normalize:
        arr = arr / 255.0
    
    return arr


def save_image(
    img: Union[np.ndarray, torch.Tensor],
    path: Union[str, Path],
    normalize: bool = True
):
    """
    Save image to file.
    
    Args:
        img: Image as numpy array or tensor
        path: Save path
        normalize: If True, assumes input is in [0, 1]
    """
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    
    # Handle batch dimension
    if len(img.shape) == 4:
        img = img[0]
    
    # Handle channel dimension
    if len(img.shape) == 3:
        if img.shape[0] in [1, 3]:
            img = img.transpose(1, 2, 0)
        if img.shape[2] == 1:
            img = img.squeeze(2)
    
    # Denormalize
    if normalize and img.max() <= 1:
        img = img * 255
    
    img = img.clip(0, 255).astype(np.uint8)
    
    if len(img.shape) == 2:
        pil_img = Image.fromarray(img, mode='L')
    else:
        pil_img = Image.fromarray(img, mode='RGB')
    
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(path)


def to_device(
    data: Union[torch.Tensor, dict, list],
    device: torch.device
) -> Union[torch.Tensor, dict, list]:
    """
    Move data to device recursively.
    
    Args:
        data: Tensor, dict, or list of tensors
        device: Target device
        
    Returns:
        Data on target device
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [to_device(item, device) for item in data]
    else:
        return data


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert PyTorch tensor to numpy array."""
    return tensor.detach().cpu().numpy()


def numpy_to_tensor(
    arr: np.ndarray,
    device: torch.device = None
) -> torch.Tensor:
    """Convert numpy array to PyTorch tensor."""
    tensor = torch.from_numpy(arr)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Get available device."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_time(seconds: float) -> str:
    """Format seconds to human readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


class AverageMeter:
    """Tracks running average of values."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping handler."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
    
    def __call__(self, loss: float) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop
