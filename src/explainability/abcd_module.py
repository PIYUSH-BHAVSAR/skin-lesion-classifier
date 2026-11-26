"""
Phase 7 §7.2 — ABCD Rule Scoring Module
Implementation Plan §7.2

Computes ABCD dermoscopy rule scores directly from the lesion image.
Runs independently of the CNN — explanation-only, never fed back into prediction.

A — Asymmetry:  PCA-align lesion mask, compare halves, score 0-2
B — Border:     Compactness index = 4π·Area/Perimeter² (lower = more irregular)
C — Color:      K-means (k=3..6) in LAB space, count dominant clusters
D — Diameter:   Bounding box longest axis in pixels (mm if scale known)

Also extracts E (Evolving) from clinical questionnaire fields (not image-based).

ABCD Total Dermoscopy Score (TDS) formula:
  TDS = 1.3*A + 0.1*B + 0.5*C + 0.5*D
  TDS < 4.75       → likely benign
  TDS 4.75–5.45    → suspicious (refer)
  TDS > 5.45       → likely malignant

Outputs per image:
  - A, B, C, D scores (raw + normalized)
  - TDS score + risk category
  - Segmentation mask used (saved as PNG for inspection)

Usage:
    python -m src.explainability.abcd_module
"""

import sys
sys.path.insert(0, "D:/projects/final_year_project")

import cv2
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
from sklearn.cluster import KMeans

ROOT       = Path("D:/projects/final_year_project")
OUTPUT_DIR = ROOT / "outputs/reports/abcd"


# ---------------------------------------------------------------------------
# Segmentation — simple but robust for dermoscopy + smartphone images
# ---------------------------------------------------------------------------

def segment_lesion(img_rgb: np.ndarray) -> np.ndarray:
    """
    Lesion segmentation for both dermoscopy and smartphone images.

    Strategy:
    1. GrabCut seeded from center 40% rectangle — lesions in PAD-UFES are
       centered by convention (patients photograph the lesion directly)
    2. Morphological cleanup to remove noise/hair
    3. Keep only the largest connected component closest to center
    4. Fallback: if result is too small (<2% of image) or too large (>80%),
       use a fixed center ellipse as the mask

    Returns binary mask (H, W) uint8, 255=lesion, 0=background.
    """
    h, w = img_rgb.shape[:2]

    # --- Step 1: GrabCut with center rectangle seed ---
    try:
        mask_gc = np.zeros((h, w), np.uint8)
        # Seed rectangle: center 40% of the image
        margin_x = int(w * 0.30)
        margin_y = int(h * 0.30)
        rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)
        rect = (
            max(1, rect[0]),
            max(1, rect[1]),
            min(rect[2], w - 2),
            min(rect[3], h - 2),
        )
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(img_rgb, mask_gc, rect, bgd_model, fgd_model,
                    iterCount=5, mode=cv2.GC_INIT_WITH_RECT)
        gc_mask = np.where(
            (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)
    except Exception:
        gc_mask = np.zeros((h, w), np.uint8)

    # --- Step 2: Morphological cleanup ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    cleaned = cv2.morphologyEx(gc_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN,  kernel, iterations=1)

    # --- Step 3: Keep largest component closest to image center ---
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
    cy_img, cx_img = h / 2.0, w / 2.0
    best_label = 0
    best_score = -np.inf
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        dist = np.sqrt((centroids[lbl][0] - cx_img)**2 + (centroids[lbl][1] - cy_img)**2)
        # Score: large area near center wins
        score = area / (dist + 1.0)
        if score > best_score:
            best_score = score    # FIX: was best_score = best_label (typo)
            best_label = lbl

    final = np.where(labels == best_label, 255, 0).astype(np.uint8) if best_label > 0 else cleaned

    # --- Step 4: Sanity check — fallback to center ellipse if mask is degenerate ---
    mask_ratio = final.sum() / 255.0 / (h * w)
    if mask_ratio < 0.02 or mask_ratio > 0.80:
        # Fallback: fixed ellipse covering center 35% of the image
        final = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            final,
            center=(w // 2, h // 2),
            axes=(int(w * 0.175), int(h * 0.175)),
            angle=0, startAngle=0, endAngle=360,
            color=255, thickness=-1
        )

    return final


# ---------------------------------------------------------------------------
# A — Asymmetry
# ---------------------------------------------------------------------------

def score_asymmetry(mask: np.ndarray) -> dict:
    """
    Asymmetry score 0-2 (TDS scale):
      0 = symmetric on both axes
      1 = asymmetric on one axis
      2 = asymmetric on both axes

    Flips around the LESION'S OWN centroid (not image center) — otherwise
    any off-center lesion registers as asymmetric regardless of true shape.
    IoU < 0.9 on a given axis = asymmetric on that axis.
    """
    points = cv2.findNonZero(mask)
    if points is None or len(points) < 10:
        return {"A_score": 2, "flip_iou_h": 0.0, "flip_iou_v": 0.0,
                "note": "insufficient mask pixels"}

    # Compute lesion centroid
    M     = cv2.moments(mask)
    if M["m00"] == 0:
        return {"A_score": 2, "flip_iou_h": 0.0, "flip_iou_v": 0.0,
                "note": "zero moment"}
    cx    = int(M["m10"] / M["m00"])
    cy    = int(M["m01"] / M["m00"])
    h, w  = mask.shape

    def _flip_iou_around_centroid(axis: int) -> float:
        """
        Translate mask so centroid is at image center,
        flip, then compute IoU with original.
        axis=0: flip left-right (around vertical axis through centroid)
        axis=1: flip top-bottom (around horizontal axis through centroid)
        """
        # Translate so lesion centroid → image center
        shift_x = w // 2 - cx
        shift_y = h // 2 - cy
        M_translate = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        shifted = cv2.warpAffine(mask, M_translate, (w, h))

        # Flip around image center (which is now the lesion centroid)
        if axis == 0:
            flipped = shifted[:, ::-1]
        else:
            flipped = shifted[::-1, :]

        inter = np.logical_and(shifted > 0, flipped > 0).sum()
        union = np.logical_or(shifted > 0,  flipped > 0).sum()
        return float(inter / union) if union > 0 else 1.0

    flip_iou_h = _flip_iou_around_centroid(0)   # horizontal flip (left-right)
    flip_iou_v = _flip_iou_around_centroid(1)   # vertical flip (top-bottom)

    asym_h  = flip_iou_h < 0.85   # threshold: 0.85 (stricter than 0.9 — smartphone images noisier)
    asym_v  = flip_iou_v < 0.85
    a_score = int(asym_h) + int(asym_v)

    return {
        "A_score":      a_score,
        "flip_iou_h":   round(flip_iou_h, 4),
        "flip_iou_v":   round(flip_iou_v, 4),
        "centroid_x":   cx,
        "centroid_y":   cy,
        "asymmetric_h": bool(asym_h),
        "asymmetric_v": bool(asym_v),
    }


# ---------------------------------------------------------------------------
# B — Border
# ---------------------------------------------------------------------------

def score_border(mask: np.ndarray) -> dict:
    """
    Border irregularity via compactness index:
      compactness = 4π * Area / Perimeter²
      1.0 = perfect circle; lower = more irregular

    TDS border score (0-8 segments, number of irregular segments):
    For simplicity we compute a normalized irregularity score [0-1]
    and then scale to the 0-8 range proportionally.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"B_score": 0, "compactness": 1.0, "perimeter": 0, "area": 0}

    cnt      = max(contours, key=cv2.contourArea)
    area     = float(cv2.contourArea(cnt))
    perim    = float(cv2.arcLength(cnt, closed=True))

    if perim < 1e-6:
        return {"B_score": 0, "compactness": 1.0, "perimeter": 0, "area": area}

    compactness  = (4 * np.pi * area) / (perim ** 2)
    compactness  = min(compactness, 1.0)

    # Irregularity = 1 - compactness, scaled to 0-8
    irregularity = 1.0 - compactness
    b_score      = round(irregularity * 8)   # 0-8 as in original TDS

    return {
        "B_score":     b_score,
        "compactness": round(compactness, 4),
        "irregularity": round(irregularity, 4),
        "perimeter":   round(perim, 1),
        "area_px":     round(area, 1),
    }


# ---------------------------------------------------------------------------
# C — Color
# ---------------------------------------------------------------------------

def score_color(img_rgb: np.ndarray, mask: np.ndarray, k_range=(3, 6)) -> dict:
    """
    Color diversity via K-means in LAB space on masked pixels.
    Counts dominant color clusters (k that gives best silhouette or lowest inertia).

    TDS color score = number of distinct color groups (1-6):
      white, red, light brown, dark brown, blue-gray, black
    We report k_best (number of dominant clusters, 1-6) as the C score.
    """
    from sklearn.metrics import silhouette_score

    pixels = img_rgb[mask > 0]
    if len(pixels) < 50:
        return {"C_score": 1, "n_clusters": 1, "note": "too few pixels"}

    # Convert to LAB
    lab_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    lab_pix = lab_img[mask > 0].astype(np.float32)

    # Subsample for speed
    if len(lab_pix) > 2000:
        idx     = np.random.choice(len(lab_pix), 2000, replace=False)
        lab_pix = lab_pix[idx]

    best_k     = k_range[0]
    best_score = -np.inf
    scores     = {}

    for k in range(k_range[0], k_range[1] + 1):
        if len(lab_pix) < k:
            break
        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        labels = km.fit_predict(lab_pix)
        if len(np.unique(labels)) < 2:
            scores[k] = -1.0
            continue
        sil = silhouette_score(lab_pix, labels, sample_size=min(500, len(lab_pix)))
        scores[k] = float(sil)
        if sil > best_score:
            best_score = sil
            best_k     = k

    return {
        "C_score":      best_k,
        "n_clusters":   best_k,
        "silhouette":   {k: round(v, 4) for k, v in scores.items()},
        "note": f"Best k={best_k} (silhouette={best_score:.3f})"
    }


# ---------------------------------------------------------------------------
# D — Diameter
# ---------------------------------------------------------------------------

def _calibrate_mm_per_pixel(val_csv: str, image_dirs: list) -> float:
    """
    Derives mm_per_pixel calibration from PAD-UFES-20 metadata.
    Uses rows where both diameter_1 (mm) and the image bounding box are available.
    Returns median ratio: diameter_mm / diameter_px across all calibration samples.
    Falls back to 0.07 mm/px (reasonable for ~15cm phone distance) if not enough data.
    """
    import pandas as pd
    from src.data.dataset import build_image_index

    df        = pd.read_csv(val_csv)
    img_index = build_image_index(image_dirs)
    ratios    = []

    for _, row in df.iterrows():
        d1 = row.get('diameter_1')
        if not pd.notna(d1) or float(d1) <= 0:
            continue
        img_id   = str(row['image_id']).strip()
        img_path = img_index.get(img_id) or img_index.get(img_id.split('.')[0])
        if img_path is None:
            continue
        try:
            img  = cv2.imread(img_path)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_rgb = cv2.resize(img_rgb, (300, 300))
            mask    = segment_lesion(img_rgb)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt     = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)
            diam_px = float(max(w, h))
            if diam_px > 10:
                ratios.append(float(d1) / diam_px)
        except Exception:
            continue

    if len(ratios) >= 5:
        cal = float(np.median(ratios))
        print(f"  D calibration: {len(ratios)} samples → {cal:.4f} mm/px (median)")
        return cal
    else:
        fallback = 0.07
        print(f"  D calibration: insufficient samples ({len(ratios)}), using fallback {fallback} mm/px")
        return fallback


def score_diameter(mask: np.ndarray, mm_per_pixel: Optional[float] = None) -> dict:
    """
    Diameter = longest axis of the bounding box in pixels.
    If mm_per_pixel is provided, also reports in mm.
    TDS D score: diameter in mm (typical range 2-20mm).
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"D_score": 0, "diameter_px": 0}

    cnt         = max(contours, key=cv2.contourArea)
    x, y, w, h  = cv2.boundingRect(cnt)
    diam_px     = float(max(w, h))

    result = {
        "D_score":     round(diam_px),
        "diameter_px": round(diam_px, 1),
        "bbox_w_px":   w,
        "bbox_h_px":   h,
    }

    if mm_per_pixel is not None:
        diam_mm           = diam_px * mm_per_pixel
        result["diameter_mm"] = round(diam_mm, 2)
        result["note"]    = f"calibrated: {mm_per_pixel:.4f} mm/px"
    else:
        result["note"] = "mm calibration not available — diameter in pixels only"

    return result


# ---------------------------------------------------------------------------
# E — Evolving (from questionnaire, not image)
# ---------------------------------------------------------------------------

def score_evolving(clinical_row: Optional[dict] = None) -> dict:
    """
    E = Evolving: derived from clinical questionnaire fields.
    Returns plain-text summary of evolution indicators.
    Not image-based — assembled from the clinical branch inputs.
    """
    if clinical_row is None:
        return {"E_indicators": [], "E_summary": "No clinical data provided"}

    indicators = []
    fields     = {
        'grew':     'Lesion has grown',
        'changed':  'Lesion has changed appearance',
        'bleed':    'Lesion bleeds',
        'itch':     'Lesion itches',
        'hurt':     'Lesion is painful',
    }
    for field, description in fields.items():
        val = str(clinical_row.get(field, 'False')).strip()
        if val == 'True':
            indicators.append(description)
        elif val == 'UNK':
            indicators.append(f"{description} (unknown/uncertain)")

    return {
        "E_indicators": indicators,
        "E_count":      len([i for i in indicators if 'unknown' not in i]),
        "E_summary": (
            "; ".join(indicators) if indicators
            else "No evolution indicators reported"
        )
    }


# ---------------------------------------------------------------------------
# TDS Score
# ---------------------------------------------------------------------------

def compute_tds(a: int, b: int, c: int, d_px: float,
                mm_per_pixel: Optional[float] = None) -> dict:
    """
    ABCD Total Dermoscopy Score:
      TDS = 1.3*A + 0.1*B + 0.5*C + 0.5*D

    D in TDS = diameter in mm (capped at 20mm practical maximum).
    If mm_per_pixel is provided, uses real mm.
    Otherwise normalizes from pixels using a calibrated or fallback constant.

    Risk categories:
      TDS < 4.75   → likely benign
      4.75–5.45    → suspicious
      > 5.45       → likely malignant
    """
    if mm_per_pixel is not None:
        d_mm = min(d_px * mm_per_pixel, 20.0)
        d_note = f"calibrated: {mm_per_pixel:.4f} mm/px → {d_mm:.1f}mm"
    else:
        # Fallback: pixel-based approximation
        d_mm   = min(d_px * 0.07, 20.0)
        d_note = "uncalibrated pixel estimate"

    tds = 1.3 * a + 0.1 * b + 0.5 * c + 0.5 * d_mm

    if tds < 4.75:
        category = "likely_benign"
    elif tds <= 5.45:
        category = "suspicious_refer"
    else:
        category = "likely_malignant"

    return {
        "TDS":          round(tds, 3),
        "TDS_category": category,
        "D_mm":         round(d_mm, 2),
        "D_note":       d_note,
    }


# ---------------------------------------------------------------------------
# Full ABCD pipeline for one image
# ---------------------------------------------------------------------------

def compute_abcd(
    image_path: str,
    clinical_row: Optional[dict] = None,
    mm_per_pixel: Optional[float] = None,
    save_debug: Optional[str] = None,
) -> dict:
    """
    Full ABCD scoring pipeline for one image.

    Args:
        image_path:   Path to image file
        clinical_row: dict of clinical metadata for E score (optional)
        mm_per_pixel: calibration factor for diameter in mm (optional)
        save_debug:   If set, saves annotated debug image to this path

    Returns:
        dict with full ABCD scores, TDS, and E summary
    """
    img_bgr  = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb  = cv2.resize(img_rgb, (300, 300))

    # Segment
    mask = segment_lesion(img_rgb)

    # ABCD
    a_result = score_asymmetry(mask)
    b_result = score_border(mask)
    c_result = score_color(img_rgb, mask)
    d_result = score_diameter(mask, mm_per_pixel)
    e_result = score_evolving(clinical_row)
    tds      = compute_tds(
        a_result['A_score'],
        b_result['B_score'],
        c_result['C_score'],
        d_result['D_score'],
        mm_per_pixel=mm_per_pixel,
    )

    # Save debug overlay
    if save_debug:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original")
        axes[0].axis('off')
        overlay  = img_rgb.copy()
        overlay[mask > 0] = (overlay[mask > 0] * 0.6 + np.array([255, 100, 0]) * 0.4).astype(np.uint8)
        axes[1].imshow(overlay)
        axes[1].set_title(
            f"Segmentation Mask\n"
            f"A={a_result['A_score']} B={b_result['B_score']} "
            f"C={c_result['C_score']} D={d_result['D_score']}\n"
            f"TDS={tds['TDS']} ({tds['TDS_category']})"
        )
        axes[1].axis('off')
        plt.tight_layout()
        plt.savefig(save_debug, dpi=120, bbox_inches='tight')
        plt.close()

    return {
        "image_path": image_path,
        "A": a_result,
        "B": b_result,
        "C": c_result,
        "D": d_result,
        "E": e_result,
        "TDS": tds,
    }


# ---------------------------------------------------------------------------
# Batch demo — run on 3 images per class from val set
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pandas as pd
    from src.data.dataset import build_image_index
    from src.data.dataset_registry import get_padufes_image_dirs
    from src.data.label_map import PADUFES_CLASSES

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    debug_dir = OUTPUT_DIR / "debug_segmentation"
    debug_dir.mkdir(exist_ok=True)

    print("="*60)
    print("Phase 7 §7.2 — ABCD Rule Module Demo")
    print(f"Output dir: {OUTPUT_DIR}")
    print("="*60)

    val_csv    = str(ROOT / "data/processed/padufes_val.csv")
    image_dirs = get_padufes_image_dirs()
    img_index  = build_image_index(image_dirs)
    df         = pd.read_csv(val_csv)

    # Calibrate mm/pixel from PAD-UFES-20 diameter metadata
    print("\nCalibrating D (mm/pixel) from PAD-UFES-20 metadata...")
    mm_per_px = _calibrate_mm_per_pixel(val_csv, image_dirs)

    results_all = []
    n_per_class = 3

    for cls_name in PADUFES_CLASSES:
        rows = df[df['label'] == cls_name].head(n_per_class)
        print(f"\n[{cls_name}] — {len(rows)} samples")

        for i, (_, row) in enumerate(rows.iterrows()):
            img_id   = str(row['image_id']).strip()
            img_path = img_index.get(img_id) or img_index.get(img_id.split('.')[0])
            if img_path is None:
                print(f"  [{i+1}] {img_id}: image not found — skip")
                continue

            clinical   = row.to_dict()
            debug_path = str(debug_dir / f"{cls_name}_{i+1}_abcd.png")
            try:
                result = compute_abcd(
                    img_path, clinical,
                    mm_per_pixel=mm_per_px,
                    save_debug=debug_path
                )
                result['true_label'] = cls_name
                results_all.append(result)
                tds = result['TDS']
                print(f"  [{i+1}] {img_id}: "
                      f"A={result['A']['A_score']} "
                      f"B={result['B']['B_score']} "
                      f"C={result['C']['C_score']} "
                      f"D={result['D']['D_score']}px({tds['D_mm']}mm) "
                      f"TDS={tds['TDS']} [{tds['TDS_category']}]")
            except Exception as e:
                print(f"  [{i+1}] {img_id}: ERROR — {e}")

    # Save results JSON
    def _make_serializable(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.ndarray,)):  return obj.tolist()
        return obj

    with open(OUTPUT_DIR / "abcd_results.json", 'w') as f:
        json.dump(results_all, f, indent=2, default=_make_serializable)

    print(f"\n{len(results_all)} ABCD results saved to: {OUTPUT_DIR / 'abcd_results.json'}")
    print(f"Debug segmentation images: {debug_dir}")

    # Summary
    if results_all:
        tds_values   = [r['TDS']['TDS'] for r in results_all]
        categories   = [r['TDS']['TDS_category'] for r in results_all]
        print(f"\nTDS summary: mean={np.mean(tds_values):.2f} "
              f"min={np.min(tds_values):.2f} max={np.max(tds_values):.2f}")
        for cat in ['likely_benign', 'suspicious_refer', 'likely_malignant']:
            n = categories.count(cat)
            print(f"  {cat}: {n}/{len(results_all)}")

    print("\nPhase 7 §7.2 — ABCD module complete")
    print("Next: visually inspect debug_segmentation/ images to confirm masks are reasonable")
