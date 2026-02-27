"""
DCEvo Training - 10 Epochs with Synthetic Data

Trains the DCEvo fusion model for 10 epochs using synthetically generated
IR/visible image pairs, then generates demo outputs for client presentation.

Usage:
    python train_10epochs.py
"""

import os
import sys
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

# Add project root
sys.path.insert(0, str(Path(__file__).parent))

from models import DCEvo
from losses import CombinedLoss
from data import SyntheticFusionDataset, create_dataloader, get_train_transforms, get_val_transforms
from utils.metrics import compute_fusion_metrics
from utils.visualization import visualize_fusion


def setup_logging():
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'train_10epochs.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('train')


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, epoch):
    """Train for one epoch with mixed precision."""
    model.train()
    total_loss = 0.0
    loss_components = {'ssim': 0.0, 'grad': 0.0, 'int': 0.0, 'deco': 0.0}
    num_batches = 0

    pbar = tqdm(loader, desc=f'Epoch {epoch+1}/10', ncols=100)
    for batch in pbar:
        ir = batch['ir'].to(device)
        vis = batch['vis'].to(device)

        optimizer.zero_grad()

        use_amp = (device.type == 'cuda')
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(ir, vis)
            fused = outputs['fused']
            losses = loss_fn(ir, vis, fused)
            loss = losses['total']

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        for k in loss_components:
            if k in losses:
                loss_components[k] += losses[k].item()
        num_batches += 1

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'ssim': f'{losses["ssim"].item():.4f}'
        })

    avg_loss = total_loss / max(num_batches, 1)
    avg_components = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
    return avg_loss, avg_components


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        ir = batch['ir'].to(device)
        vis = batch['vis'].to(device)
        outputs = model(ir, vis)
        losses = loss_fn(ir, vis, outputs['fused'])
        total_loss += losses['total'].item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def generate_client_outputs(model, device, output_dir):
    """Generate high-quality client presentation images."""
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Import demo image generators
    from demo import create_sample_ir_image, create_sample_visible_image, create_client_summary

    print("\n" + "=" * 60)
    print("GENERATING CLIENT OUTPUTS WITH TRAINED MODEL")
    print("=" * 60)

    # Generate multiple demo scenes
    scenes = [
        {'seed': 42, 'name': 'urban_night'},
        {'seed': 123, 'name': 'surveillance'},
        {'seed': 7, 'name': 'thermal_detection'},
    ]

    all_metrics = {}

    for scene in scenes:
        np.random.seed(scene['seed'])
        print(f"\n  Scene: {scene['name']}")

        # Generate images
        ir_img = create_sample_ir_image(save_path=str(output_dir / f"{scene['name']}_ir.png"))
        vis_img = create_sample_visible_image(save_path=str(output_dir / f"{scene['name']}_vis.png"))

        # Prepare tensors
        ir_tensor = torch.from_numpy(ir_img).unsqueeze(0).unsqueeze(0).float().to(device)
        vis_tensor = torch.from_numpy(vis_img).permute(2, 0, 1).unsqueeze(0).float().to(device)

        # Fuse
        with torch.no_grad():
            outputs = model(ir_tensor, vis_tensor)
            fused = outputs['fused']

        fused_np = fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
        fused_np = np.clip(fused_np, 0, 1)

        # Save fused
        fused_pil = Image.fromarray((fused_np * 255).astype(np.uint8))
        fused_pil.save(output_dir / f"{scene['name']}_fused.png")

        # Comparison
        visualize_fusion(
            ir_img, vis_img, fused_np,
            save_path=str(output_dir / f"{scene['name']}_comparison.png")
        )

        # Metrics
        metrics = compute_fusion_metrics(ir_img, vis_img, fused_np)
        all_metrics[scene['name']] = metrics

        print(f"    MI_ir={metrics['MI_ir']:.4f}  SSIM_ir={metrics['SSIM_ir']:.4f}  "
              f"EN={metrics['EN']:.4f}  SF={metrics['SF']:.4f}  AG={metrics['AG']:.4f}")

    # Create main presentation using first scene
    np.random.seed(42)
    ir_img = create_sample_ir_image()
    vis_img = create_sample_visible_image()
    ir_t = torch.from_numpy(ir_img).unsqueeze(0).unsqueeze(0).float().to(device)
    vis_t = torch.from_numpy(vis_img).permute(2, 0, 1).unsqueeze(0).float().to(device)
    with torch.no_grad():
        fused_np = model(ir_t, vis_t)['fused'].squeeze(0).permute(1, 2, 0).cpu().numpy()
    fused_np = np.clip(fused_np, 0, 1)
    create_client_summary(output_dir, ir_img, vis_img, fused_np, all_metrics['urban_night'])

    return all_metrics


def main():
    logger = setup_logging()

    # ============ Configuration ============
    NUM_EPOCHS = 10
    BATCH_SIZE = 2
    LR = 1e-4
    IMG_SIZE = (256, 256)  # Smaller for faster training
    NUM_TRAIN = 100
    NUM_VAL = 20

    print("=" * 60)
    print("DCEvo - Training for 10 Epochs")
    print("Discriminative Cross-Dimensional Evolutionary Learning")
    print("=" * 60)

    # ============ Device ============
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory
        print(f"VRAM: {gpu_mem / 1e9:.1f} GB")

    # ============ Datasets ============
    print(f"\nCreating synthetic datasets...")
    print(f"  Train: {NUM_TRAIN} pairs @ {IMG_SIZE}")
    print(f"  Val:   {NUM_VAL} pairs @ {IMG_SIZE}")

    train_dataset = SyntheticFusionDataset(
        num_samples=NUM_TRAIN,
        img_size=IMG_SIZE,
        transform=get_train_transforms(IMG_SIZE),
        seed=42
    )
    val_dataset = SyntheticFusionDataset(
        num_samples=NUM_VAL,
        img_size=IMG_SIZE,
        transform=get_val_transforms(IMG_SIZE),
        seed=999
    )

    train_loader = create_dataloader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ============ Model ============
    print(f"\nBuilding DCEvo model (no detection network for training speed)...")
    model = DCEvo(use_detection=False)
    model.to(device)

    param_count = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {param_count:,}")
    print(f"  Trainable params: {trainable:,}")

    # ============ Loss / Optimizer ============
    loss_fn = CombinedLoss(use_detection=False)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    # ============ Checkpointing ============
    ckpt_dir = Path('checkpoints')
    ckpt_dir.mkdir(exist_ok=True)
    best_val_loss = float('inf')

    # ============ Training Loop ============
    print(f"\n{'='*60}")
    print(f"Starting training: {NUM_EPOCHS} epochs")
    print(f"{'='*60}\n")

    for epoch in range(NUM_EPOCHS):
        # Train
        train_loss, components = train_one_epoch(
            model, train_loader, loss_fn, optimizer, scaler, device, epoch
        )

        # Validate
        val_loss = validate(model, val_loader, loss_fn, device)

        # Step scheduler
        scheduler.step()
        lr = scheduler.get_last_lr()[0]

        logger.info(
            f"Epoch {epoch+1}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"ssim={components['ssim']:.4f} | grad={components['grad']:.4f} | "
            f"lr={lr:.6f}"
        )

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
            }, ckpt_dir / 'best.pth')
            logger.info(f"  -> New best model saved (val_loss={val_loss:.4f})")

        # Save every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, ckpt_dir / f'epoch_{epoch+1}.pth')

    # Save final
    torch.save({
        'epoch': NUM_EPOCHS - 1,
        'model_state_dict': model.state_dict(),
        'val_loss': val_loss,
        'train_loss': train_loss,
    }, ckpt_dir / 'final_10epochs.pth')

    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {ckpt_dir.absolute()}")
    print(f"{'='*60}")

    # ============ Generate Client Outputs ============
    # Load best model for inference
    best_ckpt = torch.load(ckpt_dir / 'best.pth', map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt['model_state_dict'])
    print(f"\nLoaded best model from epoch {best_ckpt['epoch']+1}")

    output_dir = Path('trained_outputs')
    metrics = generate_client_outputs(model, device, output_dir)

    print(f"\n{'='*60}")
    print(f"ALL OUTPUTS SAVED TO: {output_dir.absolute()}")
    print(f"{'='*60}")
    print("\nFiles generated:")
    for f in sorted(output_dir.glob("*")):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:40s} ({size_kb:.0f} KB)")


if __name__ == '__main__':
    main()
