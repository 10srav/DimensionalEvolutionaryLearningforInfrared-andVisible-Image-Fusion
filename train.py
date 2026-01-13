"""
DCEvo Training Script

Joint training of fusion network with YOLOv8s detection model
using evolutionary algorithm for loss coefficient optimization.

Usage:
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --epochs 100 --batch_size 8
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional, Callable
import yaml
import logging

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models import DCEvo
from losses import CombinedLoss
from data import FusionDataset, create_dataloader, get_train_transforms, get_val_transforms
from evolutionary import LossCoeffGA, GAConfig


def setup_logging(log_dir: Path, name: str = 'train'):
    """Set up logging configuration."""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / f'{name}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def compute_fusion_losses(
    ir: torch.Tensor,
    vis: torch.Tensor,
    fused: torch.Tensor,
    loss_fn: CombinedLoss
) -> Dict[str, torch.Tensor]:
    """
    Compute fusion losses.
    
    Args:
        ir: Infrared image
        vis: Visible image
        fused: Fused output
        loss_fn: Combined loss function
        
    Returns:
        Dictionary of loss values
    """
    return loss_fn(ir, vis, fused)


class Trainer:
    """
    DCEvo Trainer.
    
    Manages training loop, validation, checkpointing, and
    evolutionary coefficient optimization.
    """
    
    def __init__(
        self,
        config: dict,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        logger: logging.Logger
    ):
        self.config = config
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.logger = logger
        
        train_cfg = config.get('training', {})
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=train_cfg.get('learning_rate', 1e-4),
            weight_decay=train_cfg.get('weight_decay', 1e-5)
        )
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=train_cfg.get('num_epochs', 100)
        )
        
        # Loss function
        self.loss_fn = CombinedLoss(
            coefficients=config.get('evolutionary', {}).get('initial_coefficients', {}),
            use_detection=config.get('model', {}).get('fusion', {}).get('use_cross_dim_embedding', True)
        )
        
        # Mixed precision
        self.scaler = GradScaler()
        self.use_amp = True
        
        # Checkpointing
        self.checkpoint_dir = Path(train_cfg.get('checkpoint_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Tracking
        self.best_loss = float('inf')
        self.current_epoch = 0
        
        # Evolutionary algorithm
        self.use_ea = True
        self.ea_interval = 5  # Run EA every N epochs
        self._setup_ea()
    
    def _setup_ea(self):
        """Set up evolutionary algorithm for coefficient optimization."""
        ea_config = self.config.get('evolutionary', {})
        
        self.ga = LossCoeffGA(
            config=GAConfig(
                population_size=ea_config.get('population_size', 5),
                num_generations=ea_config.get('num_generations', 5),
                mutation_probability=ea_config.get('mutation_probability', 0.1),
                mutation_sigma=ea_config.get('mutation_sigma', 0.1)
            ),
            evaluate_fn=self._evaluate_coefficients
        )
        self.ga.initialize(prior_coefficients=ea_config.get('initial_coefficients', {}))
    
    def _evaluate_coefficients(self, coefficients: Dict[str, float]) -> float:
        """
        Evaluate a set of loss coefficients.
        
        Runs validation and returns total loss.
        """
        self.loss_fn.set_coefficients(coefficients)
        val_loss = self.validate(log=False)
        return val_loss
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        for batch in pbar:
            ir = batch['ir'].to(self.device)
            vis = batch['vis'].to(self.device)
            
            self.optimizer.zero_grad()
            
            with autocast(enabled=self.use_amp):
                # Forward pass
                outputs = self.model(ir, vis, return_features=False)
                fused = outputs['fused']
                
                # Compute losses
                losses = self.loss_fn(ir, vis, fused)
                loss = losses['total']
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ssim': f'{losses["ssim"].item():.4f}'
            })
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def validate(self, log: bool = True) -> float:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                ir = batch['ir'].to(self.device)
                vis = batch['vis'].to(self.device)
                
                outputs = self.model(ir, vis)
                fused = outputs['fused']
                
                losses = self.loss_fn(ir, vis, fused)
                total_loss += losses['total'].item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        
        if log:
            self.logger.info(f'Validation loss: {avg_loss:.4f}')
        
        return avg_loss
    
    def run_evolution(self):
        """Run evolutionary algorithm to optimize coefficients."""
        self.logger.info("Running evolutionary coefficient optimization...")
        
        best_coeffs, history = self.ga.run(num_generations=3)
        
        # Update loss function with best coefficients
        self.loss_fn.set_coefficients(best_coeffs)
        
        self.logger.info(f"Best coefficients: {best_coeffs}")
        
        # Reinitialize GA for next round
        self.ga.initialize(prior_coefficients=best_coeffs)
    
    def save_checkpoint(self, filename: str = 'checkpoint.pth'):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss_coefficients': self.loss_fn.get_coefficients(),
            'best_loss': self.best_loss
        }
        torch.save(checkpoint, self.checkpoint_dir / filename)
    
    def load_checkpoint(self, filename: str = 'checkpoint.pth'):
        """Load training checkpoint."""
        path = self.checkpoint_dir / filename
        if path.exists():
            checkpoint = torch.load(path, map_location=self.device)
            self.current_epoch = checkpoint['epoch']
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.loss_fn.set_coefficients(checkpoint['loss_coefficients'])
            self.best_loss = checkpoint['best_loss']
            self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self, num_epochs: int = None):
        """Run full training loop."""
        if num_epochs is None:
            num_epochs = self.config.get('training', {}).get('num_epochs', 100)
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.logger.info(f'Epoch {epoch}: train_loss={train_loss:.4f}')
            
            # Validate
            val_loss = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            
            # Run EA periodically
            if self.use_ea and (epoch + 1) % self.ea_interval == 0:
                self.run_evolution()
            
            # Save checkpoint
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_checkpoint('best.pth')
                self.logger.info(f'New best model saved with loss {val_loss:.4f}')
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'epoch_{epoch+1}.pth')
        
        self.save_checkpoint('final.pth')
        self.logger.info("Training complete!")


def main():
    parser = argparse.ArgumentParser(description='DCEvo Training')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Config file')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--data_root', type=str, default=None, help='Dataset root')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line args
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logging(Path('logs'))
    
    logger.info(f"Using device: {device}")
    logger.info(f"Config: {config}")
    
    # Create model
    model = DCEvo(config=config)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create dataloaders
    data_root = args.data_root or config.get('data', {}).get('m3fd', {}).get('root', './data/M3FD')
    
    train_dataset = FusionDataset(
        root=data_root,
        split='train',
        transform=get_train_transforms(),
        img_size=tuple(config.get('data', {}).get('image_size', [640, 640]))
    )
    
    val_dataset = FusionDataset(
        root=data_root,
        split='val',
        transform=get_val_transforms(),
        img_size=tuple(config.get('data', {}).get('image_size', [640, 640]))
    )
    
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.get('training', {}).get('batch_size', 4),
        shuffle=True
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config.get('training', {}).get('batch_size', 4),
        shuffle=False
    )
    
    # Create trainer
    trainer = Trainer(config, model, train_loader, val_loader, device, logger)
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
