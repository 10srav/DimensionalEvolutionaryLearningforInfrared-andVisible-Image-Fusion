"""
Data transforms for DCEvo training and validation.

Provides paired transforms that apply the same geometric augmentation
to both IR and visible images (critical for fusion training).
"""

import torch
import torchvision.transforms.functional as TF
import random


class PairedTransform:
    """Apply the same random geometric transforms to IR and visible images."""

    def __init__(self, img_size=(640, 640), horizontal_flip=True, rotation=15):
        self.img_size = img_size
        self.horizontal_flip = horizontal_flip
        self.rotation = rotation

    def __call__(self, ir, vis):
        # Resize
        ir = TF.resize(ir, self.img_size)
        vis = TF.resize(vis, self.img_size)

        # Random horizontal flip (same for both)
        if self.horizontal_flip and random.random() > 0.5:
            ir = TF.hflip(ir)
            vis = TF.hflip(vis)

        # Random rotation (same angle for both)
        if self.rotation > 0:
            angle = random.uniform(-self.rotation, self.rotation)
            ir = TF.rotate(ir, angle)
            vis = TF.rotate(vis, angle)

        return ir, vis


class ValTransform:
    """Validation transform - only resize, no augmentation."""

    def __init__(self, img_size=(640, 640)):
        self.img_size = img_size

    def __call__(self, ir, vis):
        ir = TF.resize(ir, self.img_size)
        vis = TF.resize(vis, self.img_size)
        return ir, vis


def get_train_transforms(img_size=(640, 640)):
    return PairedTransform(img_size=img_size, horizontal_flip=True, rotation=15)


def get_val_transforms(img_size=(640, 640)):
    return ValTransform(img_size=img_size)
