"""
Phase 6 §6.3 — PAD-UFES-20 Dataset with clinical features.
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.data.dataset import get_train_transforms, get_val_transforms, build_image_index
from src.data.clinical_features import ClinicalFeatureExtractor
from src.data.label_map import PADUFES_CLASSES, PADUFES_CLASS_TO_IDX


class PADUFESDataset(Dataset):
    """PAD-UFES-20 dataset with image + clinical features."""

    def __init__(self, csv_path: str, image_dirs: list, transform,
                 clinical_extractor: ClinicalFeatureExtractor, phase: str = 'train'):
        self.df         = pd.read_csv(csv_path).reset_index(drop=True)
        self.transform  = transform
        self.extractor  = clinical_extractor
        self.phase      = phase
        self.index      = build_image_index(image_dirs)

        self.paths, self.labels, self.clinical, self.ids = [], [], [], []
        missing = 0
        for _, row in self.df.iterrows():
            img_id = str(row['image_id']).strip()
            path   = self.index.get(img_id) or self.index.get(os.path.splitext(img_id)[0])
            if path is None:
                missing += 1
                continue
            label = row['label']
            if label not in PADUFES_CLASS_TO_IDX:
                continue
            self.paths.append(path)
            self.labels.append(PADUFES_CLASS_TO_IDX[label])
            self.clinical.append(self.extractor.encode_row(row))
            self.ids.append(img_id)

        if missing > 0:
            print(f"[WARNING] {missing} PAD-UFES images not found")
        print(f"PADUFESDataset [{phase}] {len(self.paths)} images")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img  = cv2.cvtColor(cv2.imread(self.paths[idx]), cv2.COLOR_BGR2RGB)
        img  = self.transform(image=img)['image']
        clin = torch.from_numpy(self.clinical[idx])
        return {
            'image':             img,
            'label':             torch.tensor(self.labels[idx], dtype=torch.long),
            'clinical_features': clin,
            'image_id':          self.ids[idx],
        }


def build_padufes_dataloader(csv_path, image_dirs, image_size, batch_size, phase,
                              clinical_extractor, num_workers=2):
    transform = get_train_transforms(image_size) if phase == 'train' else get_val_transforms(image_size)
    dataset   = PADUFESDataset(csv_path, image_dirs, transform, clinical_extractor, phase)

    if phase == 'train':
        labels        = np.array(dataset.labels)
        counts        = np.bincount(labels, minlength=len(PADUFES_CLASSES))
        class_weights = np.where(counts > 0, 1.0 / counts, 0.0)
        sample_w      = class_weights[labels]
        sampler       = WeightedRandomSampler(torch.from_numpy(sample_w).float(), len(dataset), True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    else:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
