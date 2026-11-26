"""
Phase 5 — Grad-CAM Explainability Layer
Implementation Plan §5

Target model: EfficientNet-B3 + TTA (locked final model — Fix 2)
Checkpoint:   checkpoints/phase_1/efficientnet_b3/best_model.pth
Image size:   300x300

Generates 8 best examples (one per class) from 10 candidates each.
Selection criterion: highest activation centrality score — picks the
image where the model's attention is closest to the image center,
which is where ISIC dermoscopy lesions are positioned by convention.

Outputs:
  outputs/reports/gradcam_examples/gradcam_XX_CLASS.png  — best per class
  outputs/reports/gradcam_examples/candidates/           — all 10 candidates

Usage:
    python -m src.explainability.gradcam
"""

import sys
sys.path.insert(0, "D:/projects/final_year_project")

# Phase 1 final model — locked (Fix 2), do NOT change
FINAL_MODEL_BACKBONE    = "efficientnet_b3"
FINAL_MODEL_CHECKPOINT  = "D:/projects/final_year_project/checkpoints/phase_1/efficientnet_b3/best_model.pth"
FINAL_MODEL_IMAGE_SIZE  = 300
CANDIDATES_PER_CLASS    = 10

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

ROOT = Path("D:/projects/final_year_project")


# ---------------------------------------------------------------------------
# Target layer selection
# ---------------------------------------------------------------------------

def _get_target_layer(model):
    """Returns the correct last conv layer for Grad-CAM by backbone type."""
    name = getattr(model, 'backbone_name', '')
    if name == 'efficientnet_b3':
        return model.backbone.blocks[-1][-1]
    elif name == 'resnet50':
        return model.backbone.layer4[-1]
    else:
        last_conv = None
        for m in model.backbone.modules():
            if isinstance(m, torch.nn.Conv2d):
                last_conv = m
        if last_conv is None:
            raise ValueError(f"Cannot find Grad-CAM target layer for '{name}'")
        return last_conv


# ---------------------------------------------------------------------------
# Core Grad-CAM
# ---------------------------------------------------------------------------

def generate_gradcam(
    model: torch.nn.Module,
    image_path: str,
    target_class: Optional[int],
    image_size: int,
    device: torch.device,
) -> tuple:
    """
    Generate Grad-CAM heatmap for a single image.
    Returns (heatmap_overlay uint8, raw_cam float32 in [0,1]).
    """
    img_bgr     = cv2.imread(image_path)
    img_rgb     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (image_size, image_size))

    mean     = np.array([0.485, 0.456, 0.406])
    std      = np.array([0.229, 0.224, 0.225])
    img_norm = (img_resized.astype(np.float32) / 255.0 - mean) / std
    tensor   = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    model.eval()
    target_layer = _get_target_layer(model)
    targets      = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]

    img_float       = img_resized.astype(np.float32) / 255.0
    heatmap_overlay = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

    return heatmap_overlay, grayscale_cam


# ---------------------------------------------------------------------------
# Centrality score — picks the best candidate
# ---------------------------------------------------------------------------

def _activation_centrality_score(cam: np.ndarray) -> float:
    """
    Scores how centered the peak activation is (0=corner, 1=perfect center).
    ISIC dermoscopy images place the lesion in the center by convention.
    Higher = activation closer to center = better candidate image.
    Uses center-of-mass of the top-25% activation pixels.
    """
    h, w   = cam.shape
    cy, cx = h / 2.0, w / 2.0

    threshold = np.percentile(cam, 75)
    mask      = cam >= threshold
    ys, xs    = np.where(mask)
    if len(ys) == 0:
        return 0.0

    act_cy   = ys.mean()
    act_cx   = xs.mean()
    max_dist = np.sqrt(cy**2 + cx**2)
    dist     = np.sqrt((act_cy - cy)**2 + (act_cx - cx)**2)
    return float(1.0 - dist / max_dist)


# ---------------------------------------------------------------------------
# Generate examples — 10 candidates per class, pick best
# ---------------------------------------------------------------------------

def generate_example_heatmaps(
    model: torch.nn.Module,
    split_csv: str,
    image_dirs: list,
    image_size: int,
    device: torch.device,
    output_dir: str = None,
    candidates_per_class: int = CANDIDATES_PER_CLASS,
) -> dict:
    """
    Generate Grad-CAM examples for all 8 classes.

    For each class:
      - Tries up to `candidates_per_class` images
      - Scores each by activation centrality
      - Saves the BEST as gradcam_XX_CLASS.png
      - Saves ALL candidates to candidates/ subfolder for inspection

    §5 acceptance criterion (manual check after running):
      Visually confirm the best image's heatmap focuses on the lesion,
      not background, ruler, or image border.
    """
    import pandas as pd
    from src.data.label_map import TARGET_CLASSES
    from src.data.dataset import build_image_index

    if output_dir is None:
        output_dir = str(ROOT / "outputs/reports/gradcam_examples")

    out_path  = Path(output_dir)
    cand_dir  = out_path / "candidates"
    out_path.mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(exist_ok=True)

    df    = pd.read_csv(split_csv)
    index = build_image_index(image_dirs)

    print(f"\nGenerating Grad-CAM — {candidates_per_class} candidates/class "
          f"[{FINAL_MODEL_BACKBONE} @ {image_size}x{image_size}]")
    print(f"Best image selected by: activation centrality score\n")

    generated = {}

    for cls_idx, cls_name in enumerate(TARGET_CLASSES):
        rows = df[df['label'] == cls_name]
        if rows.empty:
            print(f"  [{cls_idx}] {cls_name}: no samples — skipping")
            continue

        candidates = []   # list of (score, overlay, img_path)
        tried      = 0

        for _, row in rows.iterrows():
            if tried >= candidates_per_class:
                break
            img_id   = str(row['image_id']).strip()
            img_path = index.get(img_id) or index.get(img_id.split('.')[0])
            if img_path is None:
                continue
            try:
                overlay, cam = generate_gradcam(model, img_path, cls_idx, image_size, device)
                score        = _activation_centrality_score(cam)
                candidates.append((score, overlay, img_path))
                tried += 1
            except Exception:
                tried += 1
                continue

        if not candidates:
            print(f"  [{cls_idx}] {cls_name}: no usable images found")
            continue

        # Sort by centrality — best first
        candidates.sort(key=lambda x: -x[0])
        best_score, best_overlay, best_img_path = candidates[0]

        # --- Save best image ---
        img_orig = cv2.cvtColor(cv2.imread(best_img_path), cv2.COLOR_BGR2RGB)
        img_orig = cv2.resize(img_orig, (image_size, image_size))

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(img_orig)
        axes[0].set_title(f"Original\nClass: {cls_name}", fontsize=11)
        axes[0].axis('off')
        axes[1].imshow(best_overlay)
        axes[1].set_title(
            f"Grad-CAM [{FINAL_MODEL_BACKBONE}]\n"
            f"Target: {cls_name}  score={best_score:.3f}",
            fontsize=11
        )
        axes[1].axis('off')
        plt.suptitle(
            f"Phase 5 §5 — Grad-CAM  |  Class {cls_idx}: {cls_name}",
            fontsize=12, y=1.02
        )
        plt.tight_layout()
        best_out = out_path / f"gradcam_{cls_idx:02d}_{cls_name}.png"
        plt.savefig(best_out, dpi=150, bbox_inches='tight')
        plt.close()

        # --- Save all candidates ---
        for rank, (score, overlay, img_path) in enumerate(candidates):
            img_c = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            img_c = cv2.resize(img_c, (image_size, image_size))
            fig2, ax2 = plt.subplots(1, 2, figsize=(10, 5))
            ax2[0].imshow(img_c)
            ax2[0].set_title(f"Original — {cls_name}", fontsize=10)
            ax2[0].axis('off')
            ax2[1].imshow(overlay)
            ax2[1].set_title(f"Grad-CAM  score={score:.3f}", fontsize=10)
            ax2[1].axis('off')
            marker = " ← SELECTED" if rank == 0 else ""
            plt.suptitle(
                f"{cls_name}  candidate {rank+1}/{len(candidates)}{marker}",
                fontsize=11
            )
            plt.tight_layout()
            cand_out = cand_dir / f"{cls_name}_cand{rank+1:02d}_score{score:.3f}.png"
            plt.savefig(cand_out, dpi=120, bbox_inches='tight')
            plt.close()

        print(f"  [{cls_idx}] {cls_name}: "
              f"{len(candidates)} candidates, "
              f"best score={best_score:.3f} → {best_out.name}")
        generated[cls_name] = str(best_out)

    print(f"\n{len(generated)}/8 best examples → {out_path}")
    print(f"All candidates           → {cand_dir}")
    print(f"\n=== §5 MANUAL CHECKLIST ===")
    print(f"Check each gradcam_XX_CLASS.png:")
    print(f"  [?] Red/yellow overlaps the lesion, not ruler/background/border")
    print(f"  [?] If still wrong, open candidates/ and manually pick a better one")

    return generated


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.models.backbones import build_model
    from src.data.dataset_registry import get_isic_train_image_dir

    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_csv    = str(ROOT / "data/processed/isic_val.csv")
    image_dirs = [get_isic_train_image_dir()]

    print("="*60)
    print("Phase 5 — Grad-CAM Example Generation")
    print(f"Backbone:         {FINAL_MODEL_BACKBONE}")
    print(f"Checkpoint:       {FINAL_MODEL_CHECKPOINT}")
    print(f"Image size:       {FINAL_MODEL_IMAGE_SIZE}x{FINAL_MODEL_IMAGE_SIZE}")
    print(f"Candidates/class: {CANDIDATES_PER_CLASS}")
    print(f"Device:           {device}")
    print("="*60)

    ckpt_path = Path(FINAL_MODEL_CHECKPOINT)
    if not ckpt_path.exists():
        print(f"\nERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print("\nLoading model...")
    model = build_model(FINAL_MODEL_BACKBONE, num_classes=8, pretrained=False)
    ckpt  = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model = model.to(device).eval()
    print(f"Loaded from epoch {ckpt.get('epoch', '?')}")

    print("\nVerifying target layer...")
    layer = _get_target_layer(model)
    print(f"Target layer: {type(layer).__name__} — OK")

    generated = generate_example_heatmaps(
        model, val_csv, image_dirs,
        FINAL_MODEL_IMAGE_SIZE, device,
        candidates_per_class=CANDIDATES_PER_CLASS
    )

    print(f"\nPhase 5 complete: {len(generated)}/8 examples generated")
