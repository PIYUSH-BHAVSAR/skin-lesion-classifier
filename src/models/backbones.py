"""
Phase 4 §4.1 — Both backbone architectures selectable via config.
ResNet-50 and EfficientNet-B3, identical head, identical interface.
"""

import torch
import torch.nn as nn
import timm
from typing import Literal


class SkinClassifier(nn.Module):
    """
    Unified classifier supporting ResNet-50 and EfficientNet-B3 backbones.
    Architecture per §4.1:
        Input (224x224x3 or 300x300x3)
        -> backbone (ImageNet-pretrained)
        -> Global Average Pooling  (handled internally by timm)
        -> Dense(256) + ReLU + Dropout(0.3)
        -> Dense(num_classes)
    """

    BACKBONE_CONFIGS = {
        "resnet50": {
            "timm_name":  "resnet50",
            "input_size": 224,
            "feature_dim": 2048,
        },
        "efficientnet_b3": {
            "timm_name":  "efficientnet_b3",
            "input_size": 300,
            "feature_dim": 1536,
        },
    }

    def __init__(
        self,
        backbone: Literal["resnet50", "efficientnet_b3"] = "resnet50",
        num_classes: int = 8,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        if backbone not in self.BACKBONE_CONFIGS:
            raise ValueError(f"backbone must be one of {list(self.BACKBONE_CONFIGS.keys())}")

        cfg = self.BACKBONE_CONFIGS[backbone]
        self.backbone_name = backbone
        self.input_size    = cfg["input_size"]
        feature_dim        = cfg["feature_dim"]

        # Load pretrained backbone via timm, remove its classifier head
        self.backbone = timm.create_model(
            cfg["timm_name"],
            pretrained=pretrained,
            num_classes=0,          # removes the final FC layer
            global_pool="avg",      # GAP included
        )

        # Classification head §4.1
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)   # (B, feature_dim)
        logits   = self.head(features) # (B, num_classes)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns backbone features before the head (for Phase 2 transfer)."""
        return self.backbone(x)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def info(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "backbone":    self.backbone_name,
            "input_size":  self.input_size,
            "total_params":     total,
            "trainable_params": trainable,
        }


def build_model(backbone: str, num_classes: int = 8, pretrained: bool = True) -> SkinClassifier:
    """Factory used by training scripts and configs."""
    return SkinClassifier(
        backbone=backbone,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=0.3,
    )
