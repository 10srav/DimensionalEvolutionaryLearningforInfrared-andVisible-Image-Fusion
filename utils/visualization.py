"""
Visualization Utilities

Create comparison visualizations of fusion results.
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Dict
from PIL import Image, ImageDraw, ImageFont


def visualize_fusion(
    ir: np.ndarray,
    vis: np.ndarray,
    fused: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "DCEvo Fusion Result"
) -> np.ndarray:
    """
    Create side-by-side visualization of fusion.
    
    Args:
        ir: Infrared image
        vis: Visible image
        fused: Fused image
        save_path: Optional path to save image
        title: Title for visualization
        
    Returns:
        Visualization as numpy array
    """
    # Ensure all images are in 0-255 range
    def normalize(img):
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        return img
    
    ir = normalize(ir)
    vis = normalize(vis)
    fused = normalize(fused)
    
    # Convert grayscale to RGB
    if len(ir.shape) == 2:
        ir = np.stack([ir] * 3, axis=-1)
    if len(fused.shape) == 2:
        fused = np.stack([fused] * 3, axis=-1)
    
    # Resize to same height
    H = min(ir.shape[0], vis.shape[0], fused.shape[0])
    W = ir.shape[1]
    
    # Create canvas
    padding = 10
    total_width = W * 3 + padding * 4
    total_height = H + padding * 2 + 30  # Extra space for labels
    
    canvas = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255
    
    # Place images
    y_offset = padding + 25
    canvas[y_offset:y_offset + H, padding:padding + W] = ir[:H, :W]
    canvas[y_offset:y_offset + H, padding * 2 + W:padding * 2 + W * 2] = vis[:H, :W]
    canvas[y_offset:y_offset + H, padding * 3 + W * 2:padding * 3 + W * 3] = fused[:H, :W]
    
    # Convert to PIL for text
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    
    # Add labels
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    labels = ["Infrared", "Visible", "Fused"]
    for i, label in enumerate(labels):
        x = padding + i * (W + padding) + W // 2 - 30
        draw.text((x, 5), label, fill=(0, 0, 0), font=font)
    
    result = np.array(img)
    
    if save_path:
        img.save(save_path)
    
    return result


def visualize_attention(
    attention_map: np.ndarray,
    source_image: np.ndarray,
    save_path: Optional[str] = None,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay attention map on source image.
    
    Args:
        attention_map: Attention weights (H, W)
        source_image: Source image
        save_path: Optional save path
        alpha: Blend alpha
        
    Returns:
        Visualization as numpy array
    """
    # Normalize attention to 0-1
    attn = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
    
    # Create heatmap colormap
    cmap = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        cmap[i] = [int(255 * i / 255), 0, int(255 * (1 - i / 255))]  # Blue to Red
    
    # Apply colormap
    attn_idx = (attn * 255).astype(np.uint8)
    heatmap = cmap[attn_idx]
    
    # Resize heatmap to source size
    if heatmap.shape[:2] != source_image.shape[:2]:
        heatmap_img = Image.fromarray(heatmap)
        heatmap_img = heatmap_img.resize((source_image.shape[1], source_image.shape[0]))
        heatmap = np.array(heatmap_img)
    
    # Ensure source is RGB
    if len(source_image.shape) == 2:
        source_image = np.stack([source_image] * 3, axis=-1)
    
    if source_image.max() <= 1:
        source_image = (source_image * 255).astype(np.uint8)
    
    # Blend
    result = (alpha * heatmap + (1 - alpha) * source_image).astype(np.uint8)
    
    if save_path:
        Image.fromarray(result).save(save_path)
    
    return result


def save_comparison(
    images: Dict[str, np.ndarray],
    save_path: str,
    titles: Optional[List[str]] = None,
    ncols: int = 4
):
    """
    Save comparison grid of multiple images.
    
    Args:
        images: Dictionary of name -> image
        save_path: Path to save
        titles: Optional titles (uses keys if None)
        ncols: Number of columns
    """
    names = list(images.keys())
    n = len(names)
    nrows = (n + ncols - 1) // ncols
    
    # Determine cell size
    cell_h = 200
    cell_w = 200
    padding = 5
    
    total_h = nrows * (cell_h + padding) + 30
    total_w = ncols * (cell_w + padding)
    
    canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255
    
    for i, name in enumerate(names):
        img = images[name]
        
        # Normalize
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        
        # Resize
        pil_img = Image.fromarray(img).resize((cell_w - padding * 2, cell_h - padding * 2))
        img = np.array(pil_img)
        
        # Position
        row = i // ncols
        col = i % ncols
        y = row * (cell_h + padding) + 25
        x = col * (cell_w + padding) + padding
        
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    
    # Add titles
    final_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(final_img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except:
        font = ImageFont.load_default()
    
    for i, name in enumerate(names):
        row = i // ncols
        col = i % ncols
        x = col * (cell_w + padding) + padding
        draw.text((x, row * (cell_h + padding) + 8), name[:15], fill=(0, 0, 0), font=font)
    
    final_img.save(save_path)


def create_evolution_plot(history: List[Dict], save_path: str):
    """
    Create plot showing evolution of GA fitness over generations.
    
    Args:
        history: List of generation statistics
        save_path: Path to save plot
    """
    try:
        import matplotlib.pyplot as plt
        
        generations = list(range(len(history)))
        best_fitness = [h['best'] for h in history]
        mean_fitness = [h['mean'] for h in history]
        
        plt.figure(figsize=(10, 6))
        plt.plot(generations, best_fitness, 'b-', label='Best Fitness')
        plt.plot(generations, mean_fitness, 'r--', label='Mean Fitness')
        plt.xlabel('Generation')
        plt.ylabel('Fitness (Negative Loss)')
        plt.title('Evolutionary Algorithm Progress')
        plt.legend()
        plt.grid(True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except ImportError:
        print("matplotlib not installed, skipping evolution plot")
