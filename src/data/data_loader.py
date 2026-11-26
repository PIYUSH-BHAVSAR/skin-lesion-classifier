"""
Data Loader with Augmentation Pipeline - Implementation Plan §2.4
Provides PyTorch DataLoader with albumentations-based augmentation.

Features:
- Augmentation: Geometric (rotation, flip, scale), Color (brightness, contrast), Advanced (blur, erasing)
- Normalization: ImageNet statistics
- Class balancing via weighted sampling
- Support for image-only (Phase 1) and multimodal (Phase 2) inputs
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import yaml


class SkinCancerDataset(Dataset):
    """PyTorch Dataset for skin cancer images with optional clinical features"""

    def __init__(self,
                 metadata_df: pd.DataFrame,
                 image_dirs: List[str],
                 transform=None,
                 include_clinical_features: bool = False,
                 phase: str = 'train'):
        """
        Args:
            metadata_df: DataFrame with image_id, label, and optionally clinical features
            image_dirs: List of directories to search for images
            transform: Albumentations transform pipeline
            include_clinical_features: Whether to include clinical metadata (Phase 2)
            phase: 'train', 'val', or 'test'
        """
        self.image_dirs = image_dirs
        self.transform = transform
        self.include_clinical_features = include_clinical_features
        self.phase = phase

        # Class name to index mapping
        self.class_names = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        # Build image index from all directories once
        image_index = self._build_image_index()

        # Match metadata rows to available image files
        raw_df = metadata_df.reset_index(drop=True)
        matched_indices = []
        matched_paths = []

        missing_count = 0
        for idx, row in raw_df.iterrows():
            image_id = row['image_id']
            # Strip extension if present (PAD-UFES stores image_id with .png)
            image_key = os.path.splitext(image_id)[0]
            if image_key in image_index:
                matched_indices.append(idx)
                matched_paths.append(image_index[image_key])
            else:
                missing_count += 1

        if missing_count > 0:
            print(f"[WARNING] {missing_count}/{len(raw_df)} images not found in directories")

        # Store only matched rows with clean sequential index
        self.metadata_df = raw_df.iloc[matched_indices].reset_index(drop=True)
        self.image_paths = {i: path for i, path in enumerate(matched_paths)}

        print(f"Dataset ready: {len(self.metadata_df)} images available")

        # Clinical feature columns (Phase 2)
        self.clinical_columns = [
            'age', 'sex', 'anatom_site', 'fitspatrick',
            'diameter_1', 'diameter_2', 'itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation'
        ]

    def _build_image_index(self) -> Dict[str, str]:
        """Scan all image directories and build a filename → full path index"""
        print("Building image index...")
        image_index = {}

        for img_dir in self.image_dirs:
            if not os.path.isdir(img_dir):
                continue
            try:
                for filename in os.listdir(img_dir):
                    stem, ext = os.path.splitext(filename)
                    if ext.lower() in ('.jpg', '.jpeg', '.png'):
                        image_index[stem] = os.path.join(img_dir, filename)
            except Exception as e:
                print(f"[WARNING] Could not list directory {img_dir}: {e}")

        print(f"Found {len(image_index)} images across {len(self.image_dirs)} directories")
        return image_index

    def __len__(self) -> int:
        return len(self.metadata_df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load image and optionally clinical features"""
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Get label
        label_name = self.metadata_df.iloc[idx]['label']
        label = self.class_to_idx[label_name]

        # Apply augmentation/normalization
        if self.transform is not None:
            image = self.transform(image=image)['image']
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        result = {
            'image': image,
            'label': torch.tensor(label, dtype=torch.long),
            'image_id': self.metadata_df.iloc[idx]['image_id'],
        }

        # Add clinical features if Phase 2
        if self.include_clinical_features:
            result['clinical_features'] = self._get_clinical_features(idx)

        return result

    def _get_clinical_features(self, idx: int) -> torch.Tensor:
        """Extract and encode clinical features for Phase 2"""
        row = self.metadata_df.iloc[idx]
        features = []

        # Age (normalized)
        age = row.get('age', 50)
        age = float(age) if pd.notna(age) else 50.0
        features.append((age - 30) / 40)

        # Sex
        sex_map = {'MALE': 0.0, 'FEMALE': 1.0}
        sex = str(row.get('sex', 'MALE')).upper()
        features.append(sex_map.get(sex, 0.0))

        # Anatomical site
        site_map = {
            'FACE': 0, 'FOREARM': 1, 'CHEST': 2, 'BACK': 3, 'ARM': 4,
            'NOSE': 5, 'HAND': 6, 'NECK': 7, 'THIGH': 8, 'EAR': 9,
            'HEAD/NECK': 10, 'UPPER EXTREMITY': 11, 'LOWER EXTREMITY': 12,
            'ANTERIOR TORSO': 13, 'POSTERIOR TORSO': 14
        }
        site = str(row.get('anatom_site', 'FACE')).upper()
        features.append(site_map.get(site, 0) / 15.0)

        # Fitzpatrick scale
        fitz = row.get('fitspatrick', 2)
        fitz = float(fitz) if pd.notna(fitz) else 2.0
        features.append((fitz - 2) / 4)

        # Lesion diameter (average, log scaled)
        d1 = row.get('diameter_1', 10)
        d2 = row.get('diameter_2', 10)
        d1 = float(d1) if pd.notna(d1) else 10.0
        d2 = float(d2) if pd.notna(d2) else 10.0
        features.append(np.log((d1 + d2) / 2 + 1) / 3)

        # Clinical symptoms — three-value encoding
        # PAD-UFES stores these as strings "True" / "False" / "UNK"
        # "UNK" means patient did not know — encode as 0.5 (meaningful middle state)
        for symptom in ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']:
            val = str(row.get(symptom, 'False'))
            if val == 'True':
                features.append(1.0)
            elif val == 'UNK':
                features.append(0.5)
            else:
                features.append(0.0)

        return torch.tensor(features, dtype=torch.float32)


class DataAugmentationPipeline:
    """Builds augmentation pipeline from config"""

    @staticmethod
    def get_train_transforms(image_size: int = 224, strength: str = 'medium') -> A.Compose:
        """Training augmentation pipeline"""
        augmentations = [
            A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
        ]

        if strength in ['medium', 'high']:
            augmentations.extend([
                A.Rotate(limit=20, p=0.5, border_mode=cv2.BORDER_REFLECT),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            ])

        if strength == 'high':
            augmentations.extend([
                A.OneOf([
                    A.GaussianBlur(p=1.0),
                    A.MedianBlur(p=1.0),
                ], p=0.3),
                A.OneOf([
                    A.MotionBlur(p=1.0),
                    A.GaussNoise(p=1.0),
                ], p=0.2),
                A.CoarseDropout(max_holes=8, max_height=20, max_width=20, p=0.3),
            ])

        augmentations.extend([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

        return A.Compose(augmentations)

    @staticmethod
    def get_val_transforms(image_size: int = 224) -> A.Compose:
        """Validation/test augmentation pipeline (no random augmentation)"""
        return A.Compose([
            A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


class DataLoaderFactory:
    """Factory for creating DataLoaders"""

    def __init__(self, config_path: str, project_dir: str):
        """
        Args:
            config_path: Path to data_config.yaml
            project_dir: Root project directory
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.project_dir = Path(project_dir)
        self.image_dirs = self._get_image_dirs()

    def _get_image_dirs(self) -> List[str]:
        """Get flat list of image directories"""
        image_dirs = []

        # ISIC 2019
        for key in ['training_images', 'test_images']:
            rel = self.config['data']['isic_2019'][key]
            d = self.project_dir / rel
            if d.is_dir():
                image_dirs.append(str(d))

        # PAD-UFES-20 (may have nested subdirectories)
        padufes_root = self.project_dir / self.config['data']['padufes_20']['images_dir']
        if padufes_root.is_dir():
            # Add root and any subdirectories that contain images
            for entry in padufes_root.rglob('*'):
                if entry.is_dir():
                    # Check if this directory directly contains image files
                    has_images = any(
                        f.suffix.lower() in ('.jpg', '.jpeg', '.png')
                        for f in entry.iterdir()
                        if f.is_file()
                    )
                    if has_images and str(entry) not in image_dirs:
                        image_dirs.append(str(entry))
            # Also add root itself
            if str(padufes_root) not in image_dirs:
                image_dirs.append(str(padufes_root))

        print(f"Image directories found: {len(image_dirs)}")
        for d in image_dirs:
            print(f"  - {d}")

        return image_dirs

    def create_dataloader(self,
                          split_csv: str,
                          batch_size: int = 32,
                          phase: str = 'train',
                          image_size: int = 224,
                          num_workers: int = 2,
                          include_clinical_features: bool = False,
                          augmentation_strength: str = 'medium') -> DataLoader:
        """Create DataLoader for specified split"""

        metadata_df = pd.read_csv(split_csv)

        # Augmentation pipeline
        if phase == 'train':
            transform = DataAugmentationPipeline.get_train_transforms(
                image_size=image_size, strength=augmentation_strength
            )
        else:
            transform = DataAugmentationPipeline.get_val_transforms(image_size=image_size)

        # Dataset
        dataset = SkinCancerDataset(
            metadata_df=metadata_df,
            image_dirs=self.image_dirs,
            transform=transform,
            include_clinical_features=include_clinical_features,
            phase=phase
        )

        # Weighted sampler for training
        sampler = None
        shuffle = False
        if phase == 'train':
            class_counts = dataset.metadata_df['label'].value_counts()
            class_weights = 1.0 / class_counts
            sample_weights = dataset.metadata_df['label'].map(class_weights).values
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(dataset),
                replacement=True
            )

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(phase == 'train'),
            prefetch_factor=2 if num_workers > 0 else None,
            persistent_workers=(num_workers > 0)
        )

        return dataloader


if __name__ == "__main__":
    config_path = "d:/projects/final_year_project/configs/data_config.yaml"
    project_dir = "d:/projects/final_year_project"
    split_csv = "d:/projects/final_year_project/data/processed/train_split.csv"

    print("Creating data loader factory...")
    factory = DataLoaderFactory(config_path, project_dir)

    print("\nCreating training DataLoader...")
    train_loader = factory.create_dataloader(
        split_csv=split_csv,
        batch_size=32,
        phase='train',
        image_size=224,
        num_workers=0,   # 0 for testing to avoid multiprocessing issues
        augmentation_strength='medium'
    )

    print(f"\nDataLoader: {len(train_loader)} batches")

    print("\nLoading one batch...")
    batch = next(iter(train_loader))
    print(f"Image batch shape: {batch['image'].shape}")
    print(f"Label batch shape: {batch['label'].shape}")
    print(f"Sample labels: {batch['label'][:5].tolist()}")
    print("\n✓ Data loader test successful!")
