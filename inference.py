"""
DCEvo Inference Script

Fuse infrared and visible images using trained DCEvo model.

Usage:
    python inference.py --ir ir_image.png --vis vis_image.png --output fused.png
    python inference.py --ir_dir ./ir --vis_dir ./vis --output_dir ./fused
"""

import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import yaml
import sys

sys.path.insert(0, str(Path(__file__).parent))

from models import DCEvo
from utils import load_image, save_image, compute_fusion_metrics, visualize_fusion


def load_model(checkpoint_path: str, config_path: str, device: torch.device):
    """Load trained model."""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create model
    model = DCEvo(config=config)
    
    # Load weights
    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        result = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if result.missing_keys:
            print(f"Note: {len(result.missing_keys)} keys not in checkpoint (e.g. detection/CDE modules) - using initialized weights")
        if result.unexpected_keys:
            print(f"Warning: {len(result.unexpected_keys)} unexpected keys in checkpoint")
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print("Warning: No checkpoint found, using random weights")
    
    model.to(device)
    model.eval()
    
    return model, config


def preprocess(ir_path: str, vis_path: str, img_size: tuple):
    """Load and preprocess image pair."""
    ir = load_image(ir_path, grayscale=True, size=img_size)
    vis = load_image(vis_path, grayscale=False, size=img_size)
    
    # Convert to tensors
    ir_tensor = torch.from_numpy(ir).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
    vis_tensor = torch.from_numpy(vis).permute(2, 0, 1).unsqueeze(0).float()  # (1, 3, H, W)
    
    return ir_tensor, vis_tensor, ir, vis


def fuse_single(
    model: DCEvo,
    ir_path: str,
    vis_path: str,
    output_path: str,
    device: torch.device,
    img_size: tuple = (640, 640),
    save_comparison: bool = False
):
    """Fuse single image pair."""
    # Preprocess
    ir_tensor, vis_tensor, ir_np, vis_np = preprocess(ir_path, vis_path, img_size)
    
    ir_tensor = ir_tensor.to(device)
    vis_tensor = vis_tensor.to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(ir_tensor, vis_tensor)
        fused = outputs['fused']
    
    # Convert to numpy
    fused_np = fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # Save output
    save_image(fused_np, output_path)
    print(f"Saved fused image to {output_path}")
    
    # Compute metrics
    metrics = compute_fusion_metrics(ir_np, vis_np, fused_np)
    print("Fusion Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    # Optional comparison visualization
    if save_comparison:
        comp_path = str(Path(output_path).with_suffix('')) + '_comparison.png'
        visualize_fusion(ir_np, vis_np, fused_np, save_path=comp_path)
        print(f"Saved comparison to {comp_path}")
    
    return fused_np, metrics


def fuse_batch(
    model: DCEvo,
    ir_dir: str,
    vis_dir: str,
    output_dir: str,
    device: torch.device,
    img_size: tuple = (640, 640)
):
    """Fuse all image pairs in directories."""
    ir_dir = Path(ir_dir)
    vis_dir = Path(vis_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find matching pairs
    ir_images = {f.stem: f for f in ir_dir.glob('*') if f.suffix.lower() in ['.jpg', '.png', '.jpeg']}
    vis_images = {f.stem: f for f in vis_dir.glob('*') if f.suffix.lower() in ['.jpg', '.png', '.jpeg']}
    
    common = set(ir_images.keys()) & set(vis_images.keys())
    print(f"Found {len(common)} image pairs")
    
    all_metrics = []
    
    for name in sorted(common):
        ir_path = str(ir_images[name])
        vis_path = str(vis_images[name])
        output_path = str(output_dir / f"{name}_fused.png")
        
        _, metrics = fuse_single(model, ir_path, vis_path, output_path, device, img_size)
        all_metrics.append(metrics)
    
    # Average metrics
    if all_metrics:
        print("\nAverage Metrics:")
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
            print(f"  {key}: {avg_metrics[key]:.4f}")


def main():
    parser = argparse.ArgumentParser(description='DCEvo Inference')
    parser.add_argument('--ir', type=str, help='IR image path')
    parser.add_argument('--vis', type=str, help='Visible image path')
    parser.add_argument('--output', type=str, default='fused.png', help='Output path')
    parser.add_argument('--ir_dir', type=str, help='IR images directory (batch mode)')
    parser.add_argument('--vis_dir', type=str, help='Visible images directory (batch mode)')
    parser.add_argument('--output_dir', type=str, help='Output directory (batch mode)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best.pth', help='Model checkpoint')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Config file')
    parser.add_argument('--size', type=int, nargs=2, default=[640, 640], help='Image size H W')
    parser.add_argument('--comparison', action='store_true', help='Save comparison image')
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model, config = load_model(args.checkpoint, args.config, device)
    
    img_size = tuple(args.size)
    
    # Run inference
    if args.ir_dir and args.vis_dir:
        # Batch mode
        fuse_batch(model, args.ir_dir, args.vis_dir, args.output_dir or './fused', device, img_size)
    elif args.ir and args.vis:
        # Single image mode
        fuse_single(model, args.ir, args.vis, args.output, device, img_size, args.comparison)
    else:
        print("Error: Provide either --ir and --vis for single image, or --ir_dir and --vis_dir for batch")
        parser.print_help()


if __name__ == '__main__':
    main()
