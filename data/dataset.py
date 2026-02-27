"""
Dataset classes for DCEvo training.

FusionDataset: Loads paired IR/visible images from disk.
SyntheticFusionDataset: Generates synthetic training pairs on-the-fly.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF


class FusionDataset(Dataset):
    """
    Dataset for loading paired IR and visible images.

    Expected directory structure:
        root/
        ├── train/
        │   ├── ir/     # Grayscale IR images
        │   └── vis/    # RGB visible images
        └── val/
            ├── ir/
            └── vis/

    Filenames must match between ir/ and vis/ directories.
    """

    def __init__(self, root, split='train', transform=None, img_size=(640, 640)):
        self.root = Path(root) / split
        self.transform = transform
        self.img_size = img_size

        ir_dir = self.root / 'ir'
        vis_dir = self.root / 'vis'

        if not ir_dir.exists() or not vis_dir.exists():
            raise FileNotFoundError(
                f"Expected directories {ir_dir} and {vis_dir}. "
                f"Use SyntheticFusionDataset for training without real data."
            )

        # Find matching pairs
        ir_files = {f.stem: f for f in sorted(ir_dir.glob('*.png'))}
        vis_files = {f.stem: f for f in sorted(vis_dir.glob('*.png'))}

        # Also check jpg
        ir_files.update({f.stem: f for f in sorted(ir_dir.glob('*.jpg'))})
        vis_files.update({f.stem: f for f in sorted(vis_dir.glob('*.jpg'))})

        common_keys = sorted(set(ir_files.keys()) & set(vis_files.keys()))
        self.pairs = [(ir_files[k], vis_files[k]) for k in common_keys]

        if len(self.pairs) == 0:
            raise ValueError(f"No matching image pairs found in {self.root}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ir_path, vis_path = self.pairs[idx]

        ir_img = Image.open(ir_path).convert('L')
        vis_img = Image.open(vis_path).convert('RGB')

        ir_tensor = TF.to_tensor(ir_img)   # (1, H, W)
        vis_tensor = TF.to_tensor(vis_img)  # (3, H, W)

        if self.transform is not None:
            ir_tensor, vis_tensor = self.transform(ir_tensor, vis_tensor)

        return {'ir': ir_tensor, 'vis': vis_tensor}


class SyntheticFusionDataset(Dataset):
    """
    Generates synthetic IR/visible training pairs on-the-fly.

    Creates diverse scenes with:
    - Thermal hotspots (people, vehicles) for IR
    - Urban/outdoor scenes with buildings, roads, sky for visible
    - Consistent object placement across both modalities

    This allows training without a real dataset, producing a model
    that learns the fusion architecture's feature extraction patterns.
    """

    def __init__(self, num_samples=200, img_size=(640, 640), transform=None, seed=42):
        self.num_samples = num_samples
        self.img_size = img_size
        self.transform = transform
        self.rng = np.random.RandomState(seed)

        # Pre-generate scene parameters for reproducibility
        self.scenes = []
        for i in range(num_samples):
            scene = self._generate_scene_params(i)
            self.scenes.append(scene)

    def _generate_scene_params(self, idx):
        """Generate random scene parameters."""
        rng = np.random.RandomState(idx + 1000)
        num_objects = rng.randint(2, 6)
        objects = []
        for _ in range(num_objects):
            obj = {
                'type': rng.choice(['person', 'vehicle', 'building']),
                'x': rng.randint(40, self.img_size[1] - 40),
                'y': rng.randint(40, self.img_size[0] - 40),
                'w': rng.randint(15, 60),
                'h': rng.randint(25, 80),
                'ir_intensity': rng.uniform(0.5, 0.95),
                'vis_color': rng.uniform(0.15, 0.7, size=3).astype(np.float32),
            }
            objects.append(obj)

        return {
            'objects': objects,
            'sky_ratio': rng.uniform(0.2, 0.45),
            'sky_color': rng.uniform(0.2, 0.7, size=3).astype(np.float32),
            'ground_color': rng.uniform(0.1, 0.4, size=3).astype(np.float32),
            'bg_ir': rng.uniform(0.05, 0.2),
            'noise_level': rng.uniform(0.01, 0.04),
            'num_warm_spots': rng.randint(2, 8),
        }

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        scene = self.scenes[idx]
        rng = np.random.RandomState(idx + 5000)
        H, W = self.img_size

        # ---- Generate IR image (grayscale) ----
        ir = np.full((H, W), scene['bg_ir'], dtype=np.float32)

        # Background warm spots
        for _ in range(scene['num_warm_spots']):
            cy, cx = rng.randint(20, H - 20), rng.randint(20, W - 20)
            radius = rng.randint(15, 50)
            intensity = rng.uniform(0.2, 0.45)
            yy, xx = np.ogrid[-cy:H - cy, -cx:W - cx]
            dist = np.sqrt(yy * yy + xx * xx) / radius
            mask = dist < 1.0
            ir[mask] = np.maximum(ir[mask], intensity * (1.0 - dist[mask]))

        # Objects as thermal hotspots
        for obj in scene['objects']:
            x, y, w, h = obj['x'], obj['y'], obj['w'], obj['h']
            y0, y1 = max(0, y - h), min(H, y + h)
            x0, x1 = max(0, x - w), min(W, x + w)
            yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
            if obj['type'] == 'vehicle':
                dist = np.maximum(np.abs(yy / max(h, 1)), np.abs(xx / max(w, 1)))
            else:
                dist = np.sqrt((yy / max(h, 1)) ** 2 + (xx / max(w, 1)) ** 2)
            mask = dist < 1.0
            region = ir[y0:y1, x0:x1]
            region[mask] = np.maximum(region[mask], obj['ir_intensity'] * (1.0 - 0.3 * dist[mask]))

        ir += rng.normal(0, scene['noise_level'], (H, W)).astype(np.float32)
        ir = np.clip(ir, 0, 1)

        # ---- Generate visible image (RGB) ----
        vis = np.zeros((H, W, 3), dtype=np.float32)

        # Sky
        sky_h = int(H * scene['sky_ratio'])
        for y in range(sky_h):
            ratio = y / max(sky_h, 1)
            vis[y, :] = scene['sky_color'] * (0.6 + 0.4 * ratio)

        # Ground
        for y in range(sky_h, H):
            ratio = (y - sky_h) / max(H - sky_h, 1)
            vis[y, :] = scene['ground_color'] * (1.0 - 0.3 * ratio)

        # Objects as colored regions
        for obj in scene['objects']:
            x, y, w, h = obj['x'], obj['y'], obj['w'], obj['h']
            y0, y1 = max(0, y - h), min(H, y + h)
            x0, x1 = max(0, x - w), min(W, x + w)
            if obj['type'] == 'building':
                vis[y0:y1, x0:x1] = obj['vis_color'] * 0.6
                # Windows
                for wy in range(y0 + 5, y1, 20):
                    for wx in range(x0 + 5, x1, 15):
                        wy1, wx1 = min(wy + 8, y1), min(wx + 6, x1)
                        brightness = rng.uniform(0.4, 0.8)
                        vis[wy:wy1, wx:wx1] = [brightness, brightness * 0.95, brightness * 0.7]
            else:
                vis[y0:y1, x0:x1] = obj['vis_color']

        vis += rng.normal(0, scene['noise_level'], (H, W, 3)).astype(np.float32)
        vis = np.clip(vis, 0, 1)

        # Convert to tensors
        ir_tensor = torch.from_numpy(ir).unsqueeze(0).float()    # (1, H, W)
        vis_tensor = torch.from_numpy(vis).permute(2, 0, 1).float()  # (3, H, W)

        if self.transform is not None:
            ir_tensor, vis_tensor = self.transform(ir_tensor, vis_tensor)

        return {'ir': ir_tensor, 'vis': vis_tensor}
