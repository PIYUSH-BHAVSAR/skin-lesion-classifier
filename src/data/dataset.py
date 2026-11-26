"""
Phase 4 §4.2, §4.3 — Dataset class and augmentation pipeline.
Balanced batch sampler guarantees minimum minority class representation per batch.
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
from typing import Optional

from src.data.label_map import TARGET_CLASSES, CLASS_TO_IDX
from src.data.dataset_registry import get_isic_train_image_dir


# ---------------------------------------------------------------------------
# Image index builder
# ---------------------------------------------------------------------------
def build_image_index(image_dirs: list[str]) -> dict[str, str]:
    """Scan directories once, return stem -> full_path dict."""
    index = {}
    for d in image_dirs:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            stem, ext = os.path.splitext(fname)
            if ext.lower() in ('.jpg', '.jpeg', '.png'):
                # Strip extension from img_id if present (PAD-UFES stores full filename)
                index[fname]  = os.path.join(d, fname)   # full filename key
                index[stem]   = os.path.join(d, fname)   # stem key
    return index


# ---------------------------------------------------------------------------
# Augmentation pipelines §4.3
# ---------------------------------------------------------------------------
def get_train_transforms(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Rotate(limit=20, border_mode=cv2.BORDER_REFLECT, p=0.6),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=10, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.2),
        A.CoarseDropout(max_holes=6, max_height=16, max_width=16, p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_tta_transforms(image_size: int) -> list[A.Compose]:
    """
    Test-Time Augmentation transforms §4.5:
    Returns 6 transforms: original + 3 flips + 2 rotations.
    Final prediction = average of all 6 softmax outputs.
    """
    base = [
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        A.Compose([A.VerticalFlip(p=1.0)] + base),
        A.Compose([A.Rotate(limit=0, p=0.0)] + [A.Rotate(limit=90, p=1.0)] + base),
        A.Compose([A.Rotate(limit=0, p=0.0)] + [A.Rotate(limit=180, p=1.0)] + base),
        A.Compose([A.Transpose(p=1.0)] + base),
    ]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class SkinDataset(Dataset):
    """
    Loads images from split CSV.
    image_dirs: list of directories to scan for images.
    """

    def __init__(
        self,
        csv_path: str,
        image_dirs: list[str],
        transform: A.Compose,
        phase: str = "train",
    ):
        self.df        = pd.read_csv(csv_path).reset_index(drop=True)
        self.transform = transform
        self.phase     = phase
        self.index     = build_image_index(image_dirs)

        # Resolve paths for every row
        self.paths  = []
        self.labels = []
        self.ids    = []
        missing     = 0

        for _, row in self.df.iterrows():
            img_id = str(row['image_id']).strip()
            path   = self.index.get(img_id) or self.index.get(os.path.splitext(img_id)[0])
            if path is None:
                missing += 1
                continue
            self.paths.append(path)
            self.labels.append(int(row['label_idx']))
            self.ids.append(img_id)

        if missing > 0:
            print(f"[WARNING] {missing} images not resolved in {csv_path}")

        print(f"SkinDataset [{phase}] {csv_path}: {len(self.paths)} images loaded")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        label    = self.labels[idx]

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        augmented = self.transform(image=img)
        image_t   = augmented['image']

        return {
            'image':    image_t,
            'label':    torch.tensor(label, dtype=torch.long),
            'image_id': self.ids[idx],
        }


# ---------------------------------------------------------------------------
# Balanced sampler §4.2
# ---------------------------------------------------------------------------
def build_balanced_sampler(dataset: SkinDataset) -> WeightedRandomSampler:
    """
    Weighted sampler so every class is seen proportionally.
    Minority classes (DF, VASC, SCC) are upsampled automatically.
    """
    labels        = np.array(dataset.labels)
    class_counts  = np.bincount(labels, minlength=len(TARGET_CLASSES))
    class_weights = np.where(class_counts > 0, 1.0 / class_counts, 0.0)
    sample_weights = class_weights[labels]

    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(dataset),
        replacement=True,
    )


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------
def build_dataloader(
    csv_path: str,
    image_dirs: list[str],
    image_size: int,
    batch_size: int,
    phase: str,
    num_workers: int = 2,
) -> DataLoader:

    if phase == "train":
        transform = get_train_transforms(image_size)
    else:
        transform = get_val_transforms(image_size)

    dataset = SkinDataset(csv_path, image_dirs, transform, phase)

    if phase == "train":
        sampler = build_balanced_sampler(dataset)
        return DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True,
            drop_last=True, persistent_workers=(num_workers > 0),
        )
    else:
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=(num_workers > 0),
        )
