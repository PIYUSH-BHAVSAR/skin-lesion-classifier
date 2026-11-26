"""
Phase 4 §4.5 — Test-Time Augmentation (TTA) + Ensemble inference.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from src.data.dataset import get_tta_transforms


def predict_with_tta(model, image_path: str, image_size: int, device: torch.device) -> np.ndarray:
    """
    Run TTA on a single image.
    Returns averaged softmax probabilities of shape (num_classes,).
    """
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transforms = get_tta_transforms(image_size)
    all_probs  = []

    model.eval()
    with torch.no_grad():
        for tfm in transforms:
            augmented = tfm(image=img)['image']               # (C, H, W) tensor
            x         = augmented.unsqueeze(0).to(device)     # (1, C, H, W)
            logits    = model(x)
            probs     = F.softmax(logits, dim=1).cpu().numpy()[0]
            all_probs.append(probs)

    return np.mean(all_probs, axis=0)


def predict_batch_with_tta(model, dataloader, image_size: int, device: torch.device):
    """
    Run TTA over a full DataLoader.
    Returns (all_probs, all_labels, all_image_ids).
    Note: uses the raw image paths stored in dataset.paths.
    """
    dataset    = dataloader.dataset
    transforms = get_tta_transforms(image_size)
    all_probs  = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for idx in range(len(dataset)):
            img_path = dataset.paths[idx]
            label    = dataset.labels[idx]

            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            aug_probs = []
            for tfm in transforms:
                x      = tfm(image=img)['image'].unsqueeze(0).to(device)
                probs  = F.softmax(model(x), dim=1).cpu().numpy()[0]
                aug_probs.append(probs)

            all_probs.append(np.mean(aug_probs, axis=0))
            all_labels.append(label)

    return np.array(all_probs), np.array(all_labels)


def ensemble_predict(models: list, probs_list: list) -> np.ndarray:
    """
    Average softmax outputs from multiple models.
    models: list of (model, weight) — weight defaults to 1/N if uniform.
    probs_list: list of (N, C) arrays, one per model.
    Returns averaged (N, C) array.
    """
    weights = np.array([1.0 / len(probs_list)] * len(probs_list))
    ensemble = np.zeros_like(probs_list[0])
    for w, probs in zip(weights, probs_list):
        ensemble += w * probs
    return ensemble
