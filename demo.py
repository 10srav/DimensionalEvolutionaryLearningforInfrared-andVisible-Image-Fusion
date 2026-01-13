"""
DCEvo Demo - Generate Sample Outputs for Client

Creates sample IR/visible images and runs fusion to produce demo outputs.
"""

import os
import sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import torch

sys.path.insert(0, str(Path(__file__).parent))

from models import DCEvo
from utils.visualization import visualize_fusion
from utils.metrics import compute_fusion_metrics


def create_sample_ir_image(size=(640, 640), save_path=None):
    """Create a synthetic infrared-like image with thermal objects."""
    np.random.seed(42)
    
    # Dark background
    img = np.zeros(size, dtype=np.float32) + 0.1
    
    # Add some noise
    img += np.random.normal(0, 0.02, size).astype(np.float32)
    
    # Add thermal hotspots (simulating people/vehicles)
    # Person 1
    y1, x1 = 200, 150
    for dy in range(-40, 40):
        for dx in range(-20, 20):
            dist = np.sqrt((dy/40)**2 + (dx/20)**2)
            if dist < 1:
                img[y1+dy, x1+dx] = max(img[y1+dy, x1+dx], 0.9 - 0.3 * dist)
    
    # Person 2
    y2, x2 = 350, 400
    for dy in range(-35, 35):
        for dx in range(-18, 18):
            dist = np.sqrt((dy/35)**2 + (dx/18)**2)
            if dist < 1:
                img[y2+dy, x2+dx] = max(img[y2+dy, x2+dx], 0.85 - 0.25 * dist)
    
    # Vehicle (larger, rectangular hotspot)
    y3, x3 = 450, 280
    for dy in range(-30, 30):
        for dx in range(-60, 60):
            dist = max(abs(dy)/30, abs(dx)/60)
            if dist < 1:
                img[y3+dy, x3+dx] = max(img[y3+dy, x3+dx], 0.7 - 0.2 * dist)
    
    # Add some warm spots in background
    for _ in range(5):
        cy, cx = np.random.randint(100, 540), np.random.randint(100, 540)
        radius = np.random.randint(20, 40)
        intensity = np.random.uniform(0.3, 0.5)
        for dy in range(-radius, radius):
            for dx in range(-radius, radius):
                if 0 <= cy+dy < size[0] and 0 <= cx+dx < size[1]:
                    dist = np.sqrt(dy**2 + dx**2) / radius
                    if dist < 1:
                        img[cy+dy, cx+dx] = max(img[cy+dy, cx+dx], intensity * (1 - dist))
    
    img = np.clip(img, 0, 1)
    
    if save_path:
        pil_img = Image.fromarray((img * 255).astype(np.uint8), mode='L')
        pil_img.save(save_path)
    
    return img


def create_sample_visible_image(size=(640, 640), save_path=None):
    """Create a synthetic visible image with urban scene."""
    np.random.seed(42)
    
    # Create RGB image
    img = np.zeros((*size, 3), dtype=np.float32)
    
    # Sky gradient (top)
    for y in range(size[0] // 3):
        ratio = y / (size[0] // 3)
        img[y, :, 0] = 0.2 + 0.3 * ratio  # R
        img[y, :, 1] = 0.3 + 0.3 * ratio  # G
        img[y, :, 2] = 0.5 + 0.2 * ratio  # B
    
    # Ground/road (darker)
    for y in range(size[0] // 3, size[0]):
        ratio = (y - size[0] // 3) / (2 * size[0] // 3)
        img[y, :, 0] = 0.3 - 0.15 * ratio
        img[y, :, 1] = 0.35 - 0.15 * ratio
        img[y, :, 2] = 0.3 - 0.1 * ratio
    
    # Add building silhouettes
    buildings = [(50, 150, 100, 250), (180, 120, 70, 280), (400, 180, 90, 200), (520, 100, 80, 300)]
    for x, y_top, width, height in buildings:
        for dy in range(height):
            for dx in range(width):
                if 0 <= y_top + dy < size[0] and 0 <= x + dx < size[1]:
                    # Building color (grayish)
                    img[y_top + dy, x + dx] = [0.25, 0.25, 0.28]
                    # Windows (lighter spots)
                    if dy % 30 < 15 and dx % 20 < 12 and dy > 10:
                        window_brightness = 0.5 + np.random.uniform(0, 0.2)
                        img[y_top + dy, x + dx] = [window_brightness, window_brightness * 0.95, window_brightness * 0.7]
    
    # Add road markings
    for x in range(0, size[1], 80):
        for dx in range(40):
            if x + dx < size[1]:
                img[size[0] - 50:size[0] - 45, x + dx] = [0.8, 0.8, 0.7]
    
    # Add some texture/noise
    noise = np.random.normal(0, 0.03, img.shape).astype(np.float32)
    img = img + noise
    
    img = np.clip(img, 0, 1)
    
    if save_path:
        pil_img = Image.fromarray((img * 255).astype(np.uint8), mode='RGB')
        pil_img.save(save_path)
    
    return img


def run_demo():
    """Run complete demo generating sample outputs."""
    print("=" * 60)
    print("DCEvo - Discriminative Cross-Dimensional Evolutionary Learning")
    print("Demo: Infrared and Visible Image Fusion")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path("demo_outputs")
    output_dir.mkdir(exist_ok=True)
    
    # Generate sample images
    print("\n[1/4] Generating sample images...")
    ir_path = output_dir / "sample_ir.png"
    vis_path = output_dir / "sample_visible.png"
    
    ir_img = create_sample_ir_image(save_path=str(ir_path))
    vis_img = create_sample_visible_image(save_path=str(vis_path))
    print(f"  ✓ Saved: {ir_path}")
    print(f"  ✓ Saved: {vis_path}")
    
    # Load model
    print("\n[2/4] Loading DCEvo model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    
    model = DCEvo(use_detection=False)
    model.to(device)
    model.eval()
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model loaded ({param_count:,} parameters)")
    
    # Prepare inputs
    print("\n[3/4] Running fusion...")
    ir_tensor = torch.from_numpy(ir_img).unsqueeze(0).unsqueeze(0).float().to(device)
    vis_tensor = torch.from_numpy(vis_img).permute(2, 0, 1).unsqueeze(0).float().to(device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(ir_tensor, vis_tensor)
        fused = outputs['fused']
    
    # Convert to numpy
    fused_np = fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
    fused_np = np.clip(fused_np, 0, 1)
    
    # Save fused image
    fused_path = output_dir / "fused_output.png"
    fused_pil = Image.fromarray((fused_np * 255).astype(np.uint8))
    fused_pil.save(fused_path)
    print(f"  ✓ Saved: {fused_path}")
    
    # Create comparison visualization
    print("\n[4/4] Creating comparison visualization...")
    comparison = visualize_fusion(ir_img, vis_img, fused_np, 
                                   save_path=str(output_dir / "comparison.png"))
    print(f"  ✓ Saved: {output_dir / 'comparison.png'}")
    
    # Compute metrics
    print("\n" + "=" * 60)
    print("FUSION QUALITY METRICS")
    print("=" * 60)
    metrics = compute_fusion_metrics(ir_img, vis_img, fused_np)
    for name, value in metrics.items():
        print(f"  {name:12s}: {value:.4f}")
    
    # Create summary image for client
    create_client_summary(output_dir, ir_img, vis_img, fused_np, metrics)
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)
    print(f"\nAll outputs saved to: {output_dir.absolute()}")
    print("\nFiles generated:")
    for f in output_dir.glob("*"):
        print(f"  - {f.name}")


def create_client_summary(output_dir, ir_img, vis_img, fused_img, metrics):
    """Create a professional summary image for client presentation."""
    
    # Image dimensions
    img_h, img_w = 300, 400
    padding = 20
    header_height = 80
    footer_height = 100
    
    total_w = img_w * 3 + padding * 4
    total_h = header_height + img_h + footer_height + padding * 3
    
    # Create canvas with gradient background
    canvas = Image.new('RGB', (total_w, total_h), (30, 30, 40))
    draw = ImageDraw.Draw(canvas)
    
    # Header
    try:
        font_large = ImageFont.truetype("arial.ttf", 28)
        font_small = ImageFont.truetype("arial.ttf", 16)
        font_metrics = ImageFont.truetype("arial.ttf", 14)
    except:
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()
        font_metrics = ImageFont.load_default()
    
    # Title
    draw.text((total_w // 2 - 200, 20), "DCEvo: IR-Visible Image Fusion", 
              fill=(255, 255, 255), font=font_large)
    draw.text((total_w // 2 - 180, 55), "Discriminative Cross-Dimensional Evolutionary Learning",
              fill=(150, 150, 150), font=font_small)
    
    # Prepare images
    def prepare_image(img, grayscale=False):
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        if grayscale and len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        return Image.fromarray(img).resize((img_w, img_h), Image.LANCZOS)
    
    ir_pil = prepare_image(ir_img, grayscale=True)
    vis_pil = prepare_image(vis_img)
    fused_pil = prepare_image(fused_img)
    
    # Paste images
    y_offset = header_height + padding
    canvas.paste(ir_pil, (padding, y_offset))
    canvas.paste(vis_pil, (padding * 2 + img_w, y_offset))
    canvas.paste(fused_pil, (padding * 3 + img_w * 2, y_offset))
    
    # Labels
    label_y = y_offset + img_h + 10
    labels = ["Infrared Input", "Visible Input", "Fused Output"]
    positions = [padding + img_w // 2 - 50, padding * 2 + img_w + img_w // 2 - 50, 
                 padding * 3 + img_w * 2 + img_w // 2 - 50]
    
    for label, x in zip(labels, positions):
        draw.text((x, label_y), label, fill=(200, 200, 200), font=font_small)
    
    # Metrics footer
    metrics_y = label_y + 35
    key_metrics = ['MI_ir', 'SSIM_ir', 'EN', 'SF', 'AG']
    metric_str = "  |  ".join([f"{k}: {metrics.get(k, 0):.3f}" for k in key_metrics])
    draw.text((padding, metrics_y), f"Quality Metrics:  {metric_str}",
              fill=(100, 200, 100), font=font_metrics)
    
    # Save
    canvas.save(output_dir / "client_presentation.png", quality=95)
    print(f"  ✓ Saved: {output_dir / 'client_presentation.png'}")


if __name__ == "__main__":
    run_demo()
