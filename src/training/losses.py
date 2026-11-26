"""
Phase 4 §4.2 — Loss functions.
Focal Loss with gamma=2, label smoothing 0.1, class weights computed from training set.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from pathlib import Path

from src.data.label_map import TARGET_CLASSES


def compute_class_weights(train_csv: str, device: torch.device) -> torch.Tensor:
    """
    Inverse-frequency class weights, square-root scaled to avoid over-correction.
    weight_c = sqrt(N_total / N_c)
    Capped at max_weight to prevent extreme minority overweighting.
    """
    df      = pd.read_csv(train_csv)
    n_total = len(df)
    weights = []
    max_weight = 15.0

    for cls in TARGET_CLASSES:
        n_c = (df['label'] == cls).sum()
        if n_c == 0:
            weights.append(0.0)
        else:
            w = np.sqrt(n_total / n_c)
            weights.append(min(w, max_weight))

    tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    print("Class weights (sqrt inverse freq, capped at 15):")
    for cls, w in zip(TARGET_CLASSES, weights):
        print(f"  {cls:6s}: {w:.3f}")
    return tensor


class FocalLoss(nn.Module):
    """
    Focal Loss with class weights and label smoothing.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma:          focusing parameter (2 per §4.2)
        weight:         per-class weights tensor (same as CrossEntropyLoss weight)
        label_smoothing: smoothing factor (0.1 per §4.2)
        reduction:      'mean' or 'sum'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor = None,
        label_smoothing: float = 0.1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma           = gamma
        self.weight          = weight
        self.label_smoothing = label_smoothing
        self.reduction       = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)

        # Compute log-softmax
        log_probs = F.log_softmax(logits, dim=1)            # (B, C)
        probs     = log_probs.exp()                          # (B, C)

        # Label smoothing: soft targets
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        # Focal weight: (1 - p_t)^gamma where p_t is prob of true class
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)   # (B,)
        focal_weight = (1.0 - p_t) ** self.gamma                  # (B,)

        # Cross-entropy with smooth targets
        ce_loss = -(smooth_targets * log_probs).sum(dim=1)         # (B,)

        # Apply class weights
        if self.weight is not None:
            alpha_t = self.weight[targets]                         # (B,)
            loss    = alpha_t * focal_weight * ce_loss
        else:
            loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(train_csv: str, device: torch.device) -> FocalLoss:
    """Builds the focal loss with computed class weights."""
    weights = compute_class_weights(train_csv, device)
    return FocalLoss(gamma=2.0, weight=weights, label_smoothing=0.1)
