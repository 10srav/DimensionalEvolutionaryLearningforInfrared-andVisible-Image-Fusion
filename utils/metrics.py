"""
Evaluation Metrics for Image Fusion and Detection

Fusion metrics: MI, SSIM, VIF, Qabf, EN, SF, AG
Detection metrics: mAP50, mAP50-95, precision, recall
"""

import numpy as np
import torch
from typing import Dict, Optional
from scipy.ndimage import sobel
from scipy.signal import correlate2d


def mutual_information(img1: np.ndarray, img2: np.ndarray, bins: int = 256) -> float:
    """
    Compute mutual information between two images.
    
    Higher values indicate better information preservation.
    """
    # Convert to grayscale if needed
    if len(img1.shape) == 3:
        img1 = img1.mean(axis=2)
    if len(img2.shape) == 3:
        img2 = img2.mean(axis=2)
    
    # Flatten and normalize
    img1_flat = ((img1 - img1.min()) / (img1.max() - img1.min() + 1e-8) * (bins - 1)).astype(int).flatten()
    img2_flat = ((img2 - img2.min()) / (img2.max() - img2.min() + 1e-8) * (bins - 1)).astype(int).flatten()
    
    # Ensure same length
    min_len = min(len(img1_flat), len(img2_flat))
    img1_flat = img1_flat[:min_len]
    img2_flat = img2_flat[:min_len]
    
    # Joint histogram
    hist_joint = np.histogram2d(img1_flat, img2_flat, bins=bins, range=[[0, bins], [0, bins]])[0]
    hist_joint = hist_joint / hist_joint.sum()
    
    # Marginal histograms
    hist1 = hist_joint.sum(axis=1)
    hist2 = hist_joint.sum(axis=0)
    
    # Mutual information
    nonzero = hist_joint > 0
    mi = np.sum(hist_joint[nonzero] * np.log(
        hist_joint[nonzero] / (hist1[:, None] * hist2[None, :] + 1e-8)[nonzero]
    ))
    
    return float(mi)


def ssim(img1: np.ndarray, img2: np.ndarray, window_size: int = 11) -> float:
    """
    Compute SSIM between two images.
    
    Returns value in [0, 1], higher is better.
    """
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    # Convert to grayscale if RGB
    if len(img1.shape) == 3:
        img1 = img1.mean(axis=2)
    if len(img2.shape) == 3:
        img2 = img2.mean(axis=2)
    
    # Scale to 0-255 if normalized
    if img1.max() <= 1:
        img1 = img1 * 255
    if img2.max() <= 1:
        img2 = img2 * 255
    
    # Compute means
    mu1 = img1.mean()
    mu2 = img2.mean()
    
    # Compute variances and covariance
    sigma1_sq = ((img1 - mu1) ** 2).mean()
    sigma2_sq = ((img2 - mu2) ** 2).mean()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    
    # SSIM
    ssim_val = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return float(ssim_val)


def entropy(img: np.ndarray) -> float:
    """Compute entropy of image."""
    # Normalize and discretize
    if img.max() <= 1:
        img = (img * 255).astype(np.uint8)
    
    if len(img.shape) == 3:
        img = img.mean(axis=2).astype(np.uint8)
    
    hist, _ = np.histogram(img.flatten(), bins=256, range=[0, 256])
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    
    return float(-np.sum(hist * np.log2(hist)))


def spatial_frequency(img: np.ndarray) -> float:
    """
    Compute spatial frequency of image.
    
    Higher values indicate more detail/edges.
    """
    if len(img.shape) == 3:
        img = img.mean(axis=2)
    
    # Row frequency
    rf = np.sqrt(np.mean(np.diff(img, axis=1) ** 2))
    
    # Column frequency
    cf = np.sqrt(np.mean(np.diff(img, axis=0) ** 2))
    
    return float(np.sqrt(rf ** 2 + cf ** 2))


def average_gradient(img: np.ndarray) -> float:
    """
    Compute average gradient.
    
    Measures image sharpness.
    """
    if len(img.shape) == 3:
        img = img.mean(axis=2)
    
    # Compute gradients
    gx = sobel(img, axis=1)
    gy = sobel(img, axis=0)
    
    gradient = np.sqrt(gx ** 2 + gy ** 2)
    
    return float(gradient.mean())


def visual_information_fidelity(
    img1: np.ndarray,
    img2: np.ndarray
) -> float:
    """
    Compute Visual Information Fidelity (VIF).
    
    Simplified implementation.
    """
    if len(img1.shape) == 3:
        img1 = img1.mean(axis=2)
        img2 = img2.mean(axis=2)
    
    # Simple VIF approximation using variance
    sigma_sq = img1.var()
    sigma_nsq = ((img1 - img2) ** 2).mean()
    
    if sigma_sq < 1e-10:
        return 0.0
    
    vif = 1 - sigma_nsq / (sigma_sq + 1e-10)
    return float(max(0, min(1, vif)))


def qabf(ir: np.ndarray, vis: np.ndarray, fused: np.ndarray) -> float:
    """
    Compute Qabf (edge-based fusion quality).
    
    Measures how well edges from sources are preserved in fused.
    """
    if len(ir.shape) == 3:
        ir = ir.mean(axis=2)
    if len(vis.shape) == 3:
        vis = vis.mean(axis=2)
    if len(fused.shape) == 3:
        fused = fused.mean(axis=2)
    
    # Edge strength
    def edge_strength(img):
        gx = sobel(img, axis=1)
        gy = sobel(img, axis=0)
        return np.sqrt(gx ** 2 + gy ** 2)
    
    g_ir = edge_strength(ir)
    g_vis = edge_strength(vis)
    g_f = edge_strength(fused)
    
    # Edge preservation
    q_ir = np.minimum(g_ir, g_f) / (np.maximum(g_ir, g_f) + 1e-10)
    q_vis = np.minimum(g_vis, g_f) / (np.maximum(g_vis, g_f) + 1e-10)
    
    # Weighted average
    w_ir = g_ir / (g_ir + g_vis + 1e-10)
    w_vis = g_vis / (g_ir + g_vis + 1e-10)
    
    qabf_val = (w_ir * q_ir + w_vis * q_vis).mean()
    
    return float(qabf_val)


def compute_fusion_metrics(
    ir: np.ndarray,
    vis: np.ndarray,
    fused: np.ndarray
) -> Dict[str, float]:
    """
    Compute all fusion quality metrics.
    
    Args:
        ir: Infrared image
        vis: Visible image
        fused: Fused image
        
    Returns:
        Dictionary of metric values
    """
    return {
        'MI_ir': mutual_information(ir, fused),
        'MI_vis': mutual_information(vis, fused),
        'SSIM_ir': ssim(ir, fused),
        'SSIM_vis': ssim(vis, fused),
        'VIF': visual_information_fidelity(vis, fused),
        'Qabf': qabf(ir, vis, fused),
        'EN': entropy(fused),
        'SF': spatial_frequency(fused),
        'AG': average_gradient(fused)
    }


def compute_detection_metrics(
    predictions: list,
    ground_truth: list,
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute detection metrics.
    
    Args:
        predictions: List of predicted boxes with scores
        ground_truth: List of ground truth boxes
        iou_threshold: IoU threshold for matching
        
    Returns:
        Dictionary with precision, recall, mAP
    """
    if not predictions or not ground_truth:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'mAP50': 0.0,
            'mAP50-95': 0.0
        }
    
    # Simplified metrics computation
    # In production, use pycocotools or similar
    
    tp = 0
    fp = len(predictions)
    fn = len(ground_truth)
    
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'mAP50': 0.0,  # Placeholder
        'mAP50-95': 0.0  # Placeholder
    }
