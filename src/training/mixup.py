"""
Phase 4 §4.3 — Balanced MixUp augmentation.
Mixes minority-class samples at a higher rate than standard MixUp.
Minority classes (DF, VASC, SCC) get 2x mixing weight vs majority.
"""

import numpy as np
import torch
from src.data.label_map import TARGET_CLASSES

# Classes to upweight in MixUp (minority classes per §4.2)
MINORITY_CLASSES = {'DF', 'VASC', 'SCC'}
MINORITY_INDICES = {TARGET_CLASSES.index(c) for c in MINORITY_CLASSES if c in TARGET_CLASSES}


def balanced_mixup_batch(images: torch.Tensor, labels: torch.Tensor,
                         alpha: float = 0.4) -> tuple:
    """
    Balanced MixUp: minority-class samples are paired as 'b' sample at 2x rate.
    
    Standard MixUp: x_mixed = lambda*x_a + (1-lambda)*x_b
    Balanced MixUp: 'b' samples are drawn preferentially from minority classes.

    Args:
        images:  (B, C, H, W) batch
        labels:  (B,) integer labels
        alpha:   Beta distribution parameter

    Returns:
        (mixed_images, labels_a, labels_b, lam)
    """
    batch_size = images.size(0)
    lam        = np.random.beta(alpha, alpha)

    # Build sampling weights for 'b' indices — minority classes get 2x weight
    weights = np.ones(batch_size)
    for i, lbl in enumerate(labels.cpu().numpy()):
        if int(lbl) in MINORITY_INDICES:
            weights[i] = 2.0
    weights /= weights.sum()

    # Sample 'b' indices with minority upweighting
    b_indices = np.random.choice(batch_size, size=batch_size, replace=True, p=weights)
    b_indices = torch.from_numpy(b_indices).long()

    mixed_images = lam * images + (1 - lam) * images[b_indices]
    labels_b     = labels[b_indices]

    return mixed_images, labels, labels_b, lam


def mixup_criterion(criterion, logits: torch.Tensor,
                    labels_a: torch.Tensor, labels_b: torch.Tensor,
                    lam: float) -> torch.Tensor:
    """MixUp loss: lambda * loss(a) + (1-lambda) * loss(b)."""
    return lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)
