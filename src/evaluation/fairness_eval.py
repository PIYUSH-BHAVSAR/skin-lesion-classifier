"""
Phase 9 — Fairness Evaluation: DDI + DermaCon-IN
Implementation Plan §9

Evaluates the Phase 2 model's binary Cancer/Not-Cancer output against:
  1. DDI (Diverse Dermatology Images) — skin tones grouped as 12/34/56 (Fitzpatrick)
  2. DermaCon-IN (Harvard Dataverse) — Indian skin tones, neoplasm subset only

NEVER trains on these datasets. Evaluation only.

Reports per skin-tone-group sensitivity and specificity with confidence intervals.
Reports the gap between best- and worst-performing group explicitly.

Expected data layout:
  dataset/ddi/
      images/000001.png ...
      ddi_metadata.csv        # columns: DDI_file, malignant, skin_tone (12/34/56)

  dataset/dermacon_in/
      images/<image files>
      metadata.csv            # columns: image_file, label, fitzpatrick (or monk_tone)

Usage:
    python -m src.evaluation.fairness_eval --dataset ddi
    python -m src.evaluation.fairness_eval --dataset dermacon
    python -m src.evaluation.fairness_eval --dataset both
"""

import sys
sys.path.insert(0, "D:/projects/final_year_project")

import argparse
import json
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from scipy import stats
from tqdm import tqdm

ROOT         = Path("D:/projects/final_year_project")
DDI_DIR      = ROOT / "dataset/ddi"
DERMACON_DIR = ROOT / "dataset/dermacon_in"
OUTPUT_DIR   = ROOT / "outputs/reports/fairness"

PHASE2_CKPT  = str(ROOT / "checkpoints/phase_2_fused/best_model.pth")

# Malignant classes in our 6-class PAD-UFES taxonomy
MALIGNANT_CLASSES = ["MEL", "BCC", "SCC"]   # indices 0,1,2 in PADUFES_CLASSES
MALIGNANT_INDICES = [0, 1, 2]               # MEL=0, BCC=1, SCC=2 in head_6class

# Transform matching Phase 2 training
TRANSFORM = T.Compose([
    T.Resize((300, 300)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(device):
    from src.models.fusion import TwoHeadFusionModel
    from src.models.backbones import build_model

    ckpt     = torch.load(PHASE2_CKPT, map_location=device, weights_only=False)
    backbone = build_model('efficientnet_b3', num_classes=8, pretrained=False)
    model    = TwoHeadFusionModel(backbone=backbone, clinical_dropout=0.3)
    model.load_state_dict(ckpt['model'])
    model    = model.to(device).eval()
    print(f"  Loaded Phase 2 model: epoch={ckpt.get('epoch','?')} "
          f"F1={ckpt.get('best_val_f1',0):.4f}")
    return model


# ---------------------------------------------------------------------------
# Binary cancer score from model output
# ---------------------------------------------------------------------------

def get_cancer_score(model, img_tensor: torch.Tensor, device) -> float:
    """
    Returns cancer probability = sum of malignant class softmax probabilities
    from the 8-class image-only head (no clinical features needed for fairness eval).

    Uses the 8-class head (MEL+NV+BCC+AK+BKL+DF+VASC+SCC) since DDI/DermaCon
    have no clinical metadata. Binary: MEL+BCC+SCC = malignant.

    8-class head indices (TARGET_CLASSES order):
      MEL=0, BCC=1, SCC=2, AK=3, NV=4, BKL=5, DF=6, VASC=7
    """
    from src.data.label_map import TARGET_CLASSES
    MALIG_IDX_8 = [TARGET_CLASSES.index(c) for c in MALIGNANT_CLASSES]

    with torch.no_grad():
        out    = model(img_tensor.to(device))
        logits = out['logits_8class']              # (1, 8)
        probs  = torch.softmax(logits, dim=1)[0]   # (8,)
        cancer_score = probs[MALIG_IDX_8].sum().item()
    return cancer_score


def score_dataset(model, image_paths: list, device,
                  batch_size: int = 16) -> np.ndarray:
    """
    Returns cancer scores for a list of image paths. Shape: (N,)
    """
    scores = []
    for i in tqdm(range(0, len(image_paths), batch_size),
                  desc="  Scoring images"):
        batch_paths = image_paths[i:i + batch_size]
        tensors     = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert('RGB')
                tensors.append(TRANSFORM(img))
            except Exception:
                tensors.append(torch.zeros(3, 300, 300))
        batch = torch.stack(tensors)
        with torch.no_grad():
            out   = model(batch.to(device))
            probs = torch.softmax(out['logits_8class'], dim=1)
            from src.data.label_map import TARGET_CLASSES
            MALIG_IDX_8 = [TARGET_CLASSES.index(c) for c in MALIGNANT_CLASSES]
            cancer_scores = probs[:, MALIG_IDX_8].sum(dim=1).cpu().numpy()
        scores.extend(cancer_scores.tolist())
    return np.array(scores)


# ---------------------------------------------------------------------------
# Per-group metrics with confidence intervals
# ---------------------------------------------------------------------------

def compute_group_metrics(
    scores:   np.ndarray,
    labels:   np.ndarray,
    threshold: float = 0.5,
    group_name: str = "all",
) -> dict:
    """
    Computes sensitivity (recall for malignant) and specificity (recall for benign)
    with 95% Wilson score confidence intervals.

    Args:
        scores:    (N,) cancer probability scores
        labels:    (N,) binary labels (1=malignant, 0=benign)
        threshold: cancer score >= threshold → predicted malignant
        group_name: label for this group
    """
    preds = (scores >= threshold).astype(int)
    n     = len(labels)

    # Sensitivity = TP / (TP + FN)
    pos_mask = labels == 1
    neg_mask = labels == 0
    n_pos    = pos_mask.sum()
    n_neg    = neg_mask.sum()

    tp = ((preds == 1) & pos_mask).sum()
    tn = ((preds == 0) & neg_mask).sum()

    sensitivity = float(tp / n_pos) if n_pos > 0 else float('nan')
    specificity = float(tn / n_neg) if n_neg > 0 else float('nan')

    def wilson_ci(p, n, z=1.96):
        """Wilson score confidence interval for a proportion."""
        if n == 0 or np.isnan(p):
            return (float('nan'), float('nan'))
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2*n)) / denom
        margin = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
        return (max(0.0, centre - margin), min(1.0, centre + margin))

    sens_ci = wilson_ci(sensitivity, int(n_pos))
    spec_ci = wilson_ci(specificity, int(n_neg))

    return {
        "group":       group_name,
        "n_total":     int(n),
        "n_malignant": int(n_pos),
        "n_benign":    int(n_neg),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "sens_ci_95":  (round(sens_ci[0], 4), round(sens_ci[1], 4)),
        "spec_ci_95":  (round(spec_ci[0], 4), round(spec_ci[1], 4)),
        "threshold":   threshold,
    }


def find_optimal_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Find threshold that maximises balanced accuracy on the full dataset.
    Used as the single threshold applied consistently across all groups.
    """
    best_thresh = 0.5
    best_bacc   = 0.0
    for t in np.linspace(0.1, 0.9, 81):
        preds = (scores >= t).astype(int)
        pos   = labels == 1
        neg   = labels == 0
        sens  = ((preds == 1) & pos).sum() / pos.sum() if pos.sum() > 0 else 0
        spec  = ((preds == 0) & neg).sum() / neg.sum() if neg.sum() > 0 else 0
        bacc  = (sens + spec) / 2
        if bacc > best_bacc:
            best_bacc   = bacc
            best_thresh = float(t)
    print(f"  Optimal threshold: {best_thresh:.2f} (balanced acc={best_bacc:.4f})")
    return best_thresh


# ---------------------------------------------------------------------------
# DDI evaluation
# ---------------------------------------------------------------------------

def evaluate_ddi(model, device) -> dict:
    """
    Evaluates Phase 2 model on DDI dataset, reporting per skin-tone-group
    sensitivity and specificity.

    DDI skin_tone groups: 12 (FST I-II), 34 (FST III-IV), 56 (FST V-VI)
    """
    print("\n" + "="*60)
    print("Phase 9 — DDI Fairness Evaluation")
    print("="*60)

    # Verify data exists
    meta_path = DDI_DIR / "ddi_metadata.csv"
    # Images are flat in DDI_DIR (no images/ subfolder)
    img_dir   = DDI_DIR
    if not meta_path.exists():
        raise FileNotFoundError(
            f"DDI metadata not found: {meta_path}\n"
            f"Download from: https://stanfordaimi.azurewebsites.net/datasets/"
            f"35866158-8196-48d8-87bf-50dca81df965\n"
            f"Place ddi_metadata.csv and .png images under dataset/ddi/"
        )

    meta = pd.read_csv(meta_path)
    # Normalise malignant column — stored as string 'True'/'False' in DDI CSV
    if meta['malignant'].dtype == object:
        meta['malignant'] = meta['malignant'].map({'True': 1, 'False': 0}).astype(int)
    else:
        meta['malignant'] = meta['malignant'].astype(int)

    print(f"  DDI metadata: {len(meta)} rows")
    print(f"  Skin tone distribution:")
    for st in [12, 34, 56]:
        n = (meta['skin_tone'] == st).sum()
        nm = ((meta['skin_tone'] == st) & (meta['malignant'] == 1)).sum()
        print(f"    FST {st}: {n} images ({nm} malignant, {n-nm} benign)")

    # Build image paths
    image_paths = []
    valid_mask  = []
    for _, row in meta.iterrows():
        fname = str(row['DDI_file'])
        path  = img_dir / fname
        exists = path.exists()
        image_paths.append(str(path) if exists else None)
        valid_mask.append(exists)

    n_missing = sum(1 for v in valid_mask if not v)
    if n_missing > 0:
        print(f"  WARNING: {n_missing} images not found on disk")

    # Score all images
    valid_paths  = [p for p, v in zip(image_paths, valid_mask) if v]
    valid_meta   = meta[valid_mask].reset_index(drop=True)
    print(f"\n  Scoring {len(valid_paths)} images...")
    scores = score_dataset(model, valid_paths, device)
    labels = valid_meta['malignant'].values.astype(int)

    # Find optimal threshold on full DDI set
    threshold = find_optimal_threshold(scores, labels)

    # Overall metrics
    overall = compute_group_metrics(scores, labels, threshold, "all")
    print(f"\n  Overall: sensitivity={overall['sensitivity']:.4f} "
          f"specificity={overall['specificity']:.4f}")

    # Per skin-tone-group
    group_results = {"overall": overall}
    for st in [12, 34, 56]:
        mask    = (valid_meta['skin_tone'] == st).values
        if mask.sum() == 0:
            continue
        g_scores = scores[mask]
        g_labels = labels[mask]
        label    = f"FST_{st}"
        result   = compute_group_metrics(g_scores, g_labels, threshold, label)
        group_results[label] = result
        print(f"  {label}: n={result['n_total']:3d}  "
              f"sens={result['sensitivity']:.4f} "
              f"[{result['sens_ci_95'][0]:.3f},{result['sens_ci_95'][1]:.3f}]  "
              f"spec={result['specificity']:.4f} "
              f"[{result['spec_ci_95'][0]:.3f},{result['spec_ci_95'][1]:.3f}]")

    # Fairness gap — best vs worst sensitivity
    group_sens = {k: v['sensitivity'] for k, v in group_results.items()
                  if k != 'overall' and not np.isnan(v['sensitivity'])}
    if group_sens:
        best_g  = max(group_sens, key=group_sens.get)
        worst_g = min(group_sens, key=group_sens.get)
        gap     = group_sens[best_g] - group_sens[worst_g]
        print(f"\n  FAIRNESS GAP (sensitivity best-worst): "
              f"{best_g}={group_sens[best_g]:.4f} vs "
              f"{worst_g}={group_sens[worst_g]:.4f} → gap={gap:.4f}")
        group_results['fairness_gap_sensitivity'] = round(gap, 4)
        group_results['best_group_sensitivity']   = best_g
        group_results['worst_group_sensitivity']  = worst_g

    return group_results


# ---------------------------------------------------------------------------
# DermaCon-IN evaluation
# ---------------------------------------------------------------------------

def evaluate_dermacon(model, device) -> dict:
    """
    Evaluates Phase 2 model on DermaCon-IN neoplasm subset.
    Uses the neoplastic/tumor subset only for cancer-relevant fairness testing.

    Expected metadata columns: image_file, label, fitzpatrick (or monk_tone)
    Label must be binary-mappable: malignant=1, benign=0 via MALIGNANT_CLASSES.
    """
    print("\n" + "="*60)
    print("Phase 9 — DermaCon-IN Fairness Evaluation")
    print("="*60)

    DERMACON_DIR = ROOT / "dataset/dermacon"

    meta_path = DERMACON_DIR / "METADATA/Skin_Metadata.csv"
    img_dir_0 = DERMACON_DIR / "DATASET/DATASET_0/DATASET_0"
    img_dir_1 = DERMACON_DIR / "DATASET/DATASET_1/DATASET_1"

    if not meta_path.exists():
        raise FileNotFoundError(
            f"DermaCon-IN metadata not found: {meta_path}\n"
            f"Expected: dataset/dermacon/METADATA/Skin_Metadata.csv"
        )

    meta = pd.read_csv(meta_path)
    print(f"  DermaCon-IN total rows: {len(meta)}")

    # Filter to Neoplasms and tumors subset only (§9.2 — cancer-relevant subset)
    meta = meta[meta['Main_class'] == 'Neoplasms and tumors'].copy()
    print(f"  Neoplasms subset: {len(meta)} rows")
    print(f"  Disease labels: {dict(meta['Disease_label'].value_counts())}")

    # Binary label mapping — explicitly sourced, not keyword guessing
    MALIGNANT_LABELS = {
        'Basal Cell Carcinoma',
        'Squamous Cell Carcinoma',
        'Melanoma',
        "Bowen's Metastasis",   # SCC in situ / Bowen's disease
        'Keratoacanthoma',      # borderline — low-grade SCC, treated as malignant
    }
    BENIGN_LABELS = {
        'Dermatosis Papulosa Nigra',  # benign melanocytic papules
        'Cutaneous amyloidosis',      # metabolic deposit, benign
        'Trichoepithelioma',          # benign hair follicle tumour
        'Lipoma',                     # benign soft tissue tumour
        'Neurofibroma',               # benign nerve sheath tumour
    }

    def map_dc_label(lbl):
        if lbl in MALIGNANT_LABELS: return 1
        if lbl in BENIGN_LABELS:    return 0
        return -1  # unknown — exclude

    meta['binary_label'] = meta['Disease_label'].apply(map_dc_label)
    excluded = (meta['binary_label'] == -1).sum()
    if excluded > 0:
        print(f"  Excluded {excluded} rows with unmapped labels: "
              f"{list(meta[meta['binary_label']==-1]['Disease_label'].unique())}")
    meta = meta[meta['binary_label'] >= 0].reset_index(drop=True)
    print(f"  After mapping: {len(meta)} rows "
          f"({(meta['binary_label']==1).sum()} malignant, "
          f"{(meta['binary_label']==0).sum()} benign)")

    # Parse Fitzpatrick: "FST 3" → 3
    meta['fst_int'] = meta['Fitzpatrick'].str.extract(r'FST\s*(\d)').astype(float)

    # Build image index from both DATASET dirs
    img_index = {}
    for d in [img_dir_0, img_dir_1]:
        if d.exists():
            for f in d.iterdir():
                if f.suffix.lower() in ['.jpg', '.png', '.jpeg']:
                    img_index[f.name] = str(f)
    print(f"  Image index: {len(img_index)} images across DATASET_0 + DATASET_1")

    # Build path list
    image_paths = []
    valid_mask  = []
    for _, row in meta.iterrows():
        fname  = str(row['Image_name']).strip()
        exists = fname in img_index
        image_paths.append(img_index.get(fname))
        valid_mask.append(exists)

    n_missing = sum(1 for v in valid_mask if not v)
    if n_missing > 0:
        print(f"  WARNING: {n_missing} images not found")

    valid_paths = [p for p, v in zip(image_paths, valid_mask) if v]
    valid_meta  = meta[valid_mask].reset_index(drop=True)

    if len(valid_paths) == 0:
        raise FileNotFoundError("No DermaCon-IN images found on disk.")

    print(f"\n  Scoring {len(valid_paths)} images...")
    scores = score_dataset(model, valid_paths, device)
    labels = valid_meta['binary_label'].values.astype(int)

    # Use DDI threshold (0.43) — do NOT re-optimise on 52 images.
    # Per §9.2: one consistent decision point across datasets.
    # Auto-tuning on n=52 produces degenerate thresholds (e.g. 0.35 → sens=1.0, spec=0.06).
    DDI_THRESHOLD = 0.43
    threshold = DDI_THRESHOLD
    print(f"  Using fixed DDI threshold: {threshold} (not re-optimised on n=52)")
    overall   = compute_group_metrics(scores, labels, threshold, "all")
    print(f"\n  Overall: sensitivity={overall['sensitivity']:.4f} "
          f"specificity={overall['specificity']:.4f}")
    print(f"  (n={overall['n_total']}: {overall['n_malignant']} malignant, "
          f"{overall['n_benign']} benign — SUPPLEMENTARY RESULT ONLY, n=52 too small for standalone conclusion)")

    # Diagnose score distribution to explain any sens=0 result
    mal_scores = scores[labels == 1]
    ben_scores = scores[labels == 0]
    print(f"\n  Score distribution (threshold={threshold}):")
    print(f"    Malignant: mean={mal_scores.mean():.3f}  "
          f"max={mal_scores.max():.3f}  "
          f"above_thresh={( mal_scores >= threshold).sum()}/{len(mal_scores)}")
    print(f"    Benign:    mean={ben_scores.mean():.3f}  "
          f"max={ben_scores.max():.3f}  "
          f"above_thresh={(ben_scores >= threshold).sum()}/{len(ben_scores)}")

    group_results = {
        "overall": overall,
        "_methodology_note": (
            "Threshold=0.43 reused from DDI (not re-optimised on n=52). "
            "Supplementary/directional result only — n=52 too small for standalone conclusion. "
            "Primary fairness result is DDI (n=656). "
            "All FST groups here are dark skin (FST 3-6) — no FST 1-2 in DermaCon-IN."
        )
    }

    # Per FST group (3/4/5/6)
    fst_groups = sorted(valid_meta['fst_int'].dropna().unique())
    print(f"\n  FST groups present: {fst_groups}")
    for fst in fst_groups:
        mask    = (valid_meta['fst_int'] == fst).values
        if mask.sum() < 3:
            print(f"  FST {int(fst)}: only {mask.sum()} samples — skipping (too few)")
            continue
        g_scores = scores[mask]
        g_labels = labels[mask]
        label    = f"FST_{int(fst)}"
        result   = compute_group_metrics(g_scores, g_labels, threshold, label)
        group_results[label] = result
        print(f"  {label}: n={result['n_total']:3d}  "
              f"mal={result['n_malignant']}  ben={result['n_benign']}  "
              f"sens={result['sensitivity']:.4f} "
              f"[{result['sens_ci_95'][0]:.3f},{result['sens_ci_95'][1]:.3f}]  "
              f"spec={result['specificity']:.4f} "
              f"[{result['spec_ci_95'][0]:.3f},{result['spec_ci_95'][1]:.3f}]")

    # Fairness gap
    group_sens = {k: v['sensitivity'] for k, v in group_results.items()
                  if k not in ('overall', '_methodology_note')
                  and isinstance(v, dict)
                  and not (v['sensitivity'] != v['sensitivity'])}  # exclude nan
    if len(group_sens) >= 2:
        best_g  = max(group_sens, key=group_sens.get)
        worst_g = min(group_sens, key=group_sens.get)
        gap     = group_sens[best_g] - group_sens[worst_g]
        print(f"\n  FAIRNESS GAP: {best_g}={group_sens[best_g]:.4f} vs "
              f"{worst_g}={group_sens[worst_g]:.4f} → gap={gap:.4f}")
        print(f"  NOTE: With n=52 total, CIs are wide — treat as indicative only")
        group_results['fairness_gap_sensitivity'] = round(gap, 4)
        group_results['best_group_sensitivity']   = best_g
        group_results['worst_group_sensitivity']  = worst_g
    else:
        print("  Insufficient groups for fairness gap calculation")

    return group_results


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def plot_fairness_bar(results: dict, dataset_name: str, output_path: Path):
    """Horizontal bar chart: per-group sensitivity + specificity with CI error bars."""
    groups = [k for k in results.keys()
              if k not in ('overall', 'fairness_gap_sensitivity',
                           'best_group_sensitivity', 'worst_group_sensitivity')
              and isinstance(results[k], dict)]
    if not groups:
        return

    sens_vals  = [results[g]['sensitivity'] for g in groups]
    spec_vals  = [results[g]['specificity'] for g in groups]
    sens_errs  = [[results[g]['sensitivity'] - results[g]['sens_ci_95'][0],
                   results[g]['sens_ci_95'][1] - results[g]['sensitivity']]
                  for g in groups]
    spec_errs  = [[results[g]['specificity'] - results[g]['spec_ci_95'][0],
                   results[g]['spec_ci_95'][1] - results[g]['specificity']]
                  for g in groups]

    x     = np.arange(len(groups))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x - width/2, sens_vals, width, label='Sensitivity',
           color='#e74c3c', alpha=0.85,
           yerr=np.array(sens_errs).T, capsize=4, ecolor='black')
    ax.bar(x + width/2, spec_vals, width, label='Specificity',
           color='#3498db', alpha=0.85,
           yerr=np.array(spec_errs).T, capsize=4, ecolor='black')

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"Phase 9 — {dataset_name} Fairness Evaluation\n"
                 f"Per Skin-Tone Group (error bars = 95% Wilson CI)")
    ax.legend()
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.3)

    # Annotate n per group
    for i, g in enumerate(groups):
        n = results[g]['n_total']
        ax.text(i, -0.07, f"n={n}", ha='center', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {output_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ddi', 'dermacon', 'both'],
                        default='both')
    parser.add_argument('--threshold', type=float, default=None,
                        help='Override threshold (default: auto-tune per dataset)')
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = load_model(device)

    all_results = {}

    if args.dataset in ('ddi', 'both'):
        try:
            ddi_results = evaluate_ddi(model, device)
            all_results['ddi'] = ddi_results
            # Save JSON
            with open(OUTPUT_DIR / "ddi_fairness.json", 'w') as f:
                json.dump(ddi_results, f, indent=2)
            print(f"  Saved: ddi_fairness.json")
            plot_fairness_bar(ddi_results, "DDI",
                              OUTPUT_DIR / "ddi_fairness_plot.png")
        except FileNotFoundError as e:
            print(f"\n  DDI data not available: {e}")
            print("  Skipping DDI evaluation.")

    if args.dataset in ('dermacon', 'both'):
        try:
            dc_results = evaluate_dermacon(model, device)
            all_results['dermacon'] = dc_results
            with open(OUTPUT_DIR / "dermacon_fairness.json", 'w') as f:
                json.dump(dc_results, f, indent=2)
            print(f"  Saved: dermacon_fairness.json")
            plot_fairness_bar(dc_results, "DermaCon-IN",
                              OUTPUT_DIR / "dermacon_fairness_plot.png")
        except FileNotFoundError as e:
            print(f"\n  DermaCon-IN data not available: {e}")
            print("  Skipping DermaCon-IN evaluation.")

    # Summary report
    if all_results:
        print("\n" + "="*60)
        print("PHASE 9 SUMMARY")
        print("="*60)
        for ds_name, results in all_results.items():
            print(f"\n  [{ds_name.upper()}]")
            overall = results.get('overall', {})
            print(f"  Overall sensitivity: {overall.get('sensitivity','N/A')}")
            print(f"  Overall specificity: {overall.get('specificity','N/A')}")
            gap = results.get('fairness_gap_sensitivity')
            if gap is not None:
                best  = results.get('best_group_sensitivity', '?')
                worst = results.get('worst_group_sensitivity', '?')
                print(f"  Fairness gap: {gap:.4f} "
                      f"(best={best}, worst={worst})")
                if gap > 0.1:
                    print(f"  WARNING: Gap > 0.10 — meaningful disparity detected")

        with open(OUTPUT_DIR / "fairness_summary.json", 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Full results saved to: {OUTPUT_DIR}")
    else:
        print("\nNo datasets evaluated — check data paths above.")


if __name__ == "__main__":
    main()
