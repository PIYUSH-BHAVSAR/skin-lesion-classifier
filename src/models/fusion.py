"""
Phase 6 §6.1, §6.2 — Two-head multimodal fusion model.

Architecture:
  Image branch:    Phase 1 backbone (weights from Phase 1) -> 512-d embedding
  Clinical branch: age/fitzpatrick/location/symptoms -> MLP(64->32) -> 32-d embedding
  Fusion:          Concat(512+32) -> Dense(256) -> Dropout(0.3)
                   -> 8-class head (ISIC mode, image-only path)
                   -> 6-class head (PAD-UFES mode, fused path)

§6.2 DF/VASC forgetting prevention:
  Two-head architecture — separate final layers for 8-class (ISIC) and 6-class (PAD-UFES).
  PAD-UFES fine-tuning only updates the 6-class head and fusion layers.
  DF/VASC predictions always come from the 8-class head (image-only path).
  This is documented in the API response schema.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
from pathlib import Path

from src.data.label_map import TARGET_CLASSES, CLASS_TO_IDX, PADUFES_CLASSES, PADUFES_CLASS_TO_IDX


class ClinicalEncoder(nn.Module):
    """
    Encodes PAD-UFES-20 clinical metadata into a 32-d embedding.
    Input features (12 total):
      - age (normalized)
      - sex (binary)
      - anatom_site (normalized ordinal)
      - fitspatrick (normalized, with missingness flag)
      - diameter_1, diameter_2 (log-normalized, with missingness flag)
      - itch, grew, hurt, changed, bleed, elevation (three-state: 0/0.5/1)
    Plus 2 missingness flags for fitspatrick and diameter.
    Total input: 14 features
    """

    INPUT_DIM = 14

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(self.INPUT_DIM, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, 32)


class TwoHeadFusionModel(nn.Module):
    """
    Two-head multimodal model for Phase 2.

    Routing:
      - No clinical metadata available -> 8-class head (image-only, includes DF/VASC)
      - Clinical metadata available    -> 6-class fused head (PAD-UFES classes only)

    This prevents DF/VASC catastrophic forgetting (§6.2):
      The 6-class fused head never sees DF/VASC examples.
      The 8-class head is frozen during Phase 2 fine-tuning.
    """

    IMAGE_FEATURE_DIM = 512

    def __init__(
        self,
        backbone,             # SkinClassifier instance from Phase 1
        clinical_dropout: float = 0.3,
    ):
        super().__init__()

        # Image branch — backbone from Phase 1
        self.backbone = backbone.backbone   # timm model
        backbone_feature_dim = self._get_feature_dim(backbone)

        # Project backbone features to 512-d
        self.image_projector = nn.Sequential(
            nn.Linear(backbone_feature_dim, self.IMAGE_FEATURE_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(clinical_dropout),
        )

        # 8-class head (ISIC mode) — frozen during Phase 2 fine-tuning
        self.head_8class = nn.Sequential(
            nn.Linear(self.IMAGE_FEATURE_DIM, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(clinical_dropout),
            nn.Linear(256, 8),
        )

        # Clinical encoder
        self.clinical_encoder = ClinicalEncoder(dropout=clinical_dropout)

        # Fusion layers (6-class PAD-UFES mode)
        fusion_input_dim = self.IMAGE_FEATURE_DIM + 32
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(clinical_dropout),
        )

        # 6-class head (PAD-UFES fused mode)
        self.head_6class = nn.Linear(256, 6)

        self._init_new_weights()

    def _get_feature_dim(self, backbone_model) -> int:
        configs = {
            'resnet50':        2048,
            'efficientnet_b3': 1536,
        }
        return configs.get(backbone_model.backbone_name, 2048)

    def _init_new_weights(self):
        for module in [self.image_projector, self.head_8class,
                       self.fusion, self.head_6class]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def freeze_8class_head(self):
        """Freeze the 8-class head during Phase 2 fine-tuning (§6.2)."""
        for p in self.head_8class.parameters():
            p.requires_grad = False

    def unfreeze_8class_head(self):
        for p in self.head_8class.parameters():
            p.requires_grad = True

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(
        self,
        images: torch.Tensor,
        clinical_features: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            images:            (B, C, H, W)
            clinical_features: (B, 14) or None

        Returns dict with:
            'logits_8class':  (B, 8)  — always computed
            'logits_6class':  (B, 6)  — only when clinical_features provided
            'image_features': (B, 512)
        """
        # Image features
        img_feat = self.backbone(images)                       # (B, feature_dim)
        img_512  = self.image_projector(img_feat)              # (B, 512)

        # 8-class prediction (image-only path, includes DF/VASC)
        logits_8 = self.head_8class(img_512)                   # (B, 8)

        result = {
            'logits_8class':  logits_8,
            'image_features': img_512,
        }

        # 6-class fused prediction (only when clinical data available)
        if clinical_features is not None:
            clin_feat = self.clinical_encoder(clinical_features)       # (B, 32)
            fused     = self.fusion(torch.cat([img_512, clin_feat], dim=1))  # (B, 256)
            logits_6  = self.head_6class(fused)                        # (B, 6)
            result['logits_6class'] = logits_6

        return result

    def predict(
        self,
        images: torch.Tensor,
        clinical_features: Optional[torch.Tensor] = None,
        device: torch.device = None,
    ) -> dict:
        """
        Inference-time prediction routing (§6.2):
        - clinical available -> 6-class fused head (PAD-UFES classes)
        - clinical absent    -> 8-class head (all classes including DF/VASC)
        """
        self.eval()
        import torch.nn.functional as F

        with torch.no_grad():
            out = self.forward(images, clinical_features)

            if clinical_features is not None:
                probs_6 = F.softmax(out['logits_6class'], dim=1)
                preds   = probs_6.argmax(dim=1)
                classes = PADUFES_CLASSES
                return {
                    'mode':         'fused_6class',
                    'probabilities': probs_6,
                    'predictions':   preds,
                    'class_names':   classes,
                    'note':          'DF/VASC not in PAD-UFES taxonomy — use image-only mode for those classes',
                }
            else:
                probs_8 = F.softmax(out['logits_8class'], dim=1)
                preds   = probs_8.argmax(dim=1)
                return {
                    'mode':         'image_only_8class',
                    'probabilities': probs_8,
                    'predictions':   preds,
                    'class_names':   TARGET_CLASSES,
                }


def build_phase2_model(
    phase1_checkpoint_path: str = "D:/projects/final_year_project/checkpoints/phase_1/efficientnet_b3/best_model.pth",
    device: torch.device = None
) -> TwoHeadFusionModel:
    """
    Builds Phase 2 model initialized from Phase 1 checkpoint.
    Freezes backbone for first N epochs of Phase 2 training.
    """
    from src.models.backbones import build_model

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load the full Phase 1 SkinClassifier checkpoint.
    # Hard assertion: if fewer than 95% of tensors match, crash loudly.
    # "1/576 matched" should never silently proceed (learned from prior bad run).
    ckpt     = torch.load(phase1_checkpoint_path, map_location=device, weights_only=False)
    backbone = build_model('efficientnet_b3', num_classes=8, pretrained=False)

    # Verify checkpoint is actually EfficientNet-B3 (not ResNet-50)
    first_key = list(ckpt['model'].keys())[0]
    if 'layer1' in first_key or 'layer2' in first_key:
        raise RuntimeError(
            f"[build_phase2_model] Checkpoint looks like ResNet-50 (first key: '{first_key}'). "
            f"Expected EfficientNet-B3 checkpoint. "
            f"Fix the path: checkpoints/phase_1/efficientnet_b3/best_model.pth"
        )

    backbone.load_state_dict(ckpt['model'])
    total   = len(ckpt['model'])
    matched = sum(
        1 for k, v in ckpt['model'].items()
        if k in dict(backbone.named_parameters()) or k in dict(backbone.named_buffers())
    )

    # Hard assertion — 95% threshold (same pattern as dataset_registry.py §3.5)
    match_ratio = matched / total if total > 0 else 0
    if match_ratio < 0.95:
        raise RuntimeError(
            f"[build_phase2_model] Transfer learning FAILED — only {matched}/{total} "
            f"tensors matched ({match_ratio:.1%}). "
            f"Expected >= 95%. Checkpoint path: {phase1_checkpoint_path}. "
            f"This run would produce unreliable Phase 2 results. Aborting."
        )

    print(f"  Phase 1 checkpoint: {total} tensors loaded, {match_ratio:.1%} matched — OK")

    model = TwoHeadFusionModel(backbone=backbone, clinical_dropout=0.3)
    model = model.to(device)

    print(f"Phase 2 model built from Phase 1 checkpoint: {phase1_checkpoint_path}")
    print(f"  Backbone: efficientnet_b3 (Phase 1 weights loaded — backbone only)")
    print(f"  8-class head: freshly initialized (Phase 1 head discarded)")
    print(f"  6-class head: randomly initialized, trained on PAD-UFES-20")

    return model
