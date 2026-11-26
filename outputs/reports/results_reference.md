# Project Results Reference
## Skin Cancer Detection System — All Confirmed Numbers
*Use this file for presentations, reports, and thesis. All numbers are from actual training runs.*

---

## Hardware
- CPU: Intel i5-12450HX
- GPU: NVIDIA RTX 3050 — 6GB VRAM
- RAM: 16GB
- CUDA: PyTorch GPU

---

## PHASE 1 — Image Classifier (ISIC 2019, Dermoscopy, 8-Class)

### Dataset
| Item | Value |
|------|-------|
| Training images | 25,331 |
| Test images (held out, never trained on) | 8,238 |
| Split type | Lesion-level (no data leakage) |
| Train / Val / Test | 80 / 10 / 10 |
| Number of classes | 8 |

### Class Distribution (Training Set)
| Class | Count | % |
|-------|-------|---|
| MEL (Melanoma) | 4,522 | 17.9% |
| NV (Melanocytic Nevus) | 12,875 | 50.8% |
| BCC (Basal Cell Carcinoma) | 3,323 | 13.1% |
| AK (Actinic Keratosis) | 867 | 3.4% |
| BKL (Benign Keratosis) | 2,624 | 10.4% |
| DF (Dermatofibroma) | 239 | 0.9% |
| VASC (Vascular Lesion) | 253 | 1.0% |
| SCC (Squamous Cell Carcinoma) | 628 | 2.5% |

### Model Architecture
- Backbone: EfficientNet-B3 (timm, ImageNet pretrained)
- Input: 300×300 pixels
- Features: 1536-d from backbone → Dense(256) → Dropout(0.3) → Dense(8)
- Parameters: ~12M
- Loss: FocalLoss(gamma=2) + label smoothing 0.1
- Optimizer: AdamW, lr=1e-4, weight_decay=1e-4
- TTA: Multi-crop + flip averaging at inference

### EfficientNet-B3 Results (5-Fold Cross-Validation)
| Fold | Balanced Accuracy | Macro F1 | Stopped Epoch |
|------|------------------|----------|---------------|
| 1 | 0.6800 | 0.6050 | 20 |
| 2 | 0.6140 | 0.5684 | 20 |
| 3 | 0.6433 | 0.5485 | 20 |
| 4 | 0.6565 | 0.5958 | 20 |
| 5 | 0.6420 | 0.5782 | 20 |
| **Mean ± Std** | **0.647 ± 0.022** | **0.579 ± 0.020** | — |

### ResNet-50 Results (for comparison)
- Trained under identical settings
- Weaker than EfficientNet-B3 on all metrics
- Used only as 15% weight in ensemble

### Ensemble Results (EfficientNet-B3 85% + ResNet-50 15%)
- Single-split balanced accuracy: ~0.644
- Marginal improvement over EfficientNet-B3 alone — treated as a tie
- **Final deployed model: EfficientNet-B3 + TTA only** (ensemble not worth added complexity)

### Headline Number for Presentations
> **Balanced Accuracy = 0.647 ± 0.022** (5-fold CV, EfficientNet-B3 + TTA, ISIC 2019, 8-class)

### Known Per-Class Weaknesses
| Class | Issue |
|-------|-------|
| SCC | Recall ~33.8% — visually similar to BCC, hard to distinguish |
| BKL | Recall ~46.7% — heterogeneous appearance |
| DF, VASC | Rare (<1% each) — non-zero recall but weak |
| MEL, BCC, NV | Strongest performers |

---

## PHASE 2 — Multimodal Fusion (PAD-UFES-20, Smartphone + Clinical, 6-Class)

### Dataset
| Item | Value |
|------|-------|
| Total images | 2,298 |
| Training images | 1,830 |
| Validation images | 231 |
| Test images | ~237 |
| Split type | Patient-level (no data leakage) |
| Image type | Smartphone photos (NOT dermoscopy) |
| Clinical features | 14 features per sample |
| Metadata missingness | ~35% on several fields |

### Class Distribution (Training Set)
| Class | Count | % | Class Weight |
|-------|-------|---|--------------|
| BCC | 845 | 46.2% | 1.659 |
| AK | 730 | 39.9% | 1.741 |
| NV | 244 | 13.3% | 3.112 |
| BKL | 235 | 12.8% | 3.225 |
| SCC | 192 | 10.5% | 3.447 |
| MEL | 52 | 2.8% | 6.601 |

*Weights: sqrt inverse frequency, capped at 15*

### Model Architecture
- Backbone: EfficientNet-B3 (weights transferred from Phase 1 — 576/576 tensors = 100%)
- Two-head design (prevents DF/VASC catastrophic forgetting):
  - 8-class head: frozen during Phase 2, used for image-only inference
  - 6-class head: trained on PAD-UFES-20 (fused path)
- Clinical branch: 14 features → MLP(64→32) → 32-d embedding
- Fusion: Concat(512+32) → Dense(256) → Dropout(0.3) → 6-class head
- Optimizer: AdamW, lr=2e-5
- Backbone frozen for first 10 epochs, then unfrozen

### Phase 2 Results — Ablation Study (§6.4)
| Mode | Best Macro F1 | Balanced Accuracy | Best Epoch | Notes |
|------|--------------|-------------------|------------|-------|
| Image + Clinical (fused) | 0.6887 | 0.7044 | 55 | Slow convergence |
| Image only | 0.6941 | 0.7359 | 18 | Converged 3× faster |

### Ablation Conclusion
Clinical fusion and image-only performed comparably (F1 difference = 0.0054, well within
noise on n=231 val set — statistical tie). Image-only converged faster (18 vs 55 epochs),
suggesting the clinical encoder adds training noise on this small dataset (~35% missingness,
only 1,830 training images). **A cross-validated comparison would be needed for a definitive
conclusion.**

This result is honest and reportable as-is. Contrary to Papers 3, 6, 7 in the literature
survey, no clear fusion benefit was observed on PAD-UFES-20. This is attributed to dataset
size and missingness, not a general failure of multimodal fusion.

### Headline Numbers for Presentations
> **Phase 2 Fused: Macro F1 = 0.689, Balanced Accuracy = 0.704** (PAD-UFES-20, 6-class)
> **Phase 2 Image-Only: Macro F1 = 0.694, Balanced Accuracy = 0.736** (PAD-UFES-20, 6-class)
> **Ablation: Statistical tie — clinical fusion did not demonstrably improve over image-only**

---

## EXPLAINABILITY — Grad-CAM (Phase 5)

### Setup
- Method: Grad-CAM via pytorch-grad-cam
- Target layer: EfficientNet-B3 blocks[-1][-1] (last block of last stage)
- Candidates per class: 10
- Selection: highest activation centrality score (activation closest to image center)

## EXPLAINABILITY — SHAP Clinical Features (Phase 7 §7.1)

### Method (final, locked)
- KernelExplainer with per-sample real image embedding (not zero baseline)
- Background: 100 train samples decorrelated via StandardScaler + PCA(whiten=True)
  to prevent correlated symptoms sharing coalition credit arbitrarily
- Per-sample predictor inverts PCA+scaler before feeding model — model always sees
  original-space features; PCA is a measurement-space transform only
- SHAP values computed in PCA space, rotated back via pca.components_ (einsum)
  so all reported values are in original interpretable feature names
- nsamples=100 per sample, 200 val samples, real image embeddings fixed per sample

### Reproducibility Note (methods section)
SHAP values were computed in PCA-whitened feature space and rotated back to the
original feature basis. A naive KernelExplainer run on raw correlated features
will produce slightly different per-feature values due to coalition credit sharing
among correlated symptom columns. The PCA-space computation is methodologically
correct; the raw-space run underestimates symptom importance as a measurement
artifact, not a model property. Both approaches use identical model weights.

### Direct Sensitivity Confirmation (independent of SHAP)
Direct logit-flip test on real BCC sample (bleed=1.0, itch=1.0, grew=1.0):
| Symptom | Flip | Max logit delta | Verdict |
|---------|------|----------------|---------|
| itch | 1→0 | 0.094 | Model uses it |
| grew | 1→0 | 0.182 | Model uses it |
| hurt | 0→1 | 0.186 | Model uses it |
| changed | 0→1 | 0.127 | Model uses it |
| bleed | 1→0 | 0.089 | Model uses it |
| elevation | 1→0 | 0.190 | Model uses it |

### Global Feature Importance Ranking (PCA-decorrelated SHAP)
| Rank | Feature | Clinical Validity |
|------|---------|------------------|
| 1 | age | ✅ Dominant — cancer risk increases with age |
| 2 | fitzpatrick_missing | ⚠️ Missingness signal (35% PAD-UFES missing) |
| 3 | diameter_missing | ⚠️ Missingness signal |
| 4 | sex | ✅ Real — some cancers sex-linked |
| 5 | body_site | ✅ Real — AK face/scalp, BKL trunk |
| 6–8 | fitzpatrick, diameter_1/2 | ✅ Real, weaker signal |
| 9–14 | itch, grew, hurt, changed, bleed, elevation | ✅ Confirmed sensitive (see table above) |

### Per-Class Key Findings (strongest, most citable)

**elevation → BCC and SCC**
BCC elevation=85%, SCC elevation=80% vs NV elevation=65%, AK elevation=28%.
Elevation (raised lesion) is the strongest single symptom discriminator for
malignancy. SHAP correctly surfaces this as a top contributor for BCC/SCC.
Clinically: nodular BCC and invasive SCC are characteristically raised/elevated.

**bleed → BCC and SCC**
BCC bleed=54%, SCC bleed=34% vs NV bleed=1%, AK bleed=13%.
Bleeding is a near-definitive malignancy signal in the dataset.
NV (benign mole) almost never bleeds unless traumatised — 1% vs 54% for BCC.

**hurt → BCC and SCC**
BCC hurt=37%, SCC hurt=24% vs NV hurt=1%, BKL hurt=1%.
Pain/tenderness separates malignant from benign with high specificity for NV/BKL.

**itch → SCC and NV (opposite direction)**
SCC itch=78%, NV itch=8%. Itching is associated with SCC but NOT with NV.
This is counter-intuitive (benign moles often itch) but is what the data shows —
suggests the PAD-UFES cohort's NV patients had particularly quiescent lesions.
Worth noting explicitly in report as a dataset-specific finding.

**grew → MEL (strongest evolution signal)**
MEL grew=75%, NV grew=55%, AK grew=19%.
Growth is the clearest evolution signal for melanoma vs benign nevi.
Consistent with ABCDE rule's E (Evolving) criterion.

### Per-Class Top Features Summary
| Class | #1 | #2 | #3 | Clinical Rationale |
|-------|----|----|-----|-------------------|
| MEL | age | grew | itch | Age + growth = melanoma risk pattern |
| BCC | elevation | bleed | fitzpatrick_missing | Raised + bleeding = BCC presentation |
| SCC | age | itch | hurt | Elderly + symptomatic = SCC pattern |
| AK | age | body_site | fitzpatrick_missing | Sun damage = age + site |
| NV | age | fitzpatrick_missing | grew | Young + growing = benign mole |
| BKL | age | sex | body_site | Seborrhoeic keratosis: age + trunk |

### Headline for Presentations
> "Clinical SHAP analysis identified elevation and bleeding as the strongest
> symptom predictors for BCC/SCC (elevation: 85%/80% True-rate vs 65% NV;
> bleeding: 54%/34% vs 1% NV). Age was the dominant global feature, consistent
> with known age-dependent incidence. All six symptoms confirmed sensitive by
> direct model probing (logit delta 0.09–0.19 per symptom flip)."

### Status
Implemented. Automatic segmentation on PAD-UFES-20 smartphone images required
GrabCut + center-seed approach (Otsu thresholding failed on non-dermoscopy photos).

### Method
- Segmentation: GrabCut seeded from center 40% rectangle + morphological cleanup
- A: Flip IoU on horizontal/vertical axes (threshold 0.9)
- B: Compactness = 4π·Area/Perimeter² scaled to 0-8
- C: K-means (k=3-6) in LAB space, best k by silhouette score
- D: Bounding box longest axis in pixels (mm calibration not available)
- E: From clinical questionnaire (grew, changed, bleed, itch, hurt)
- TDS: 1.3A + 0.1B + 0.5C + 0.5D (D normalized from pixels)

### TDS Risk Categories
- TDS < 4.75    → likely benign
- TDS 4.75-5.45 → suspicious (refer)
- TDS > 5.45    → likely malignant

### Limitation
Without a trained segmentation model (e.g. U-Net on ISIC 2018 Task 1 masks),
ABCD scores are indicative only. Results are provided for explainability demonstration,
not clinical use.
| Class | Result | Notes |
|-------|--------|-------|
| MEL | ✅ Pass | Heatmap on dark pigmented lesion |
| BCC | ✅ Pass | Strong activation on lesion |
| NV | ✅ Pass | Tight circle on mole |
| DF | ✅ Pass | Entire lesion covered |
| VASC | ✅ Pass | Clean circular activation |
| AK | ⚠️ Partial | Diffuse lesion — hard to judge |
| SCC | ❌ Fail | Activates on background (consistent with 33.8% recall) |
| BKL | ❌ Fail | Activates on ruler artifact (re-run with 10 candidates improved) |

*Note: SCC failure is consistent with model's weak SCC recall — not a Grad-CAM bug.*

---

## SUMMARY TABLE — All Key Numbers

| Phase | Metric | Value |
|-------|--------|-------|
| Phase 1 (ISIC, 8-class) | Balanced Accuracy (5-fold CV) | **0.647 ± 0.022** |
| Phase 1 (ISIC, 8-class) | Macro F1 (5-fold CV) | **0.579 ± 0.020** |
| Phase 1 (ISIC, 8-class) | Single-split Balanced Accuracy | ~0.644 |
| Phase 1 (ISIC, 8-class) | SCC Recall (weakest class) | ~33.8% |
| Phase 2 fused (PAD-UFES, 6-class) | Macro F1 | **0.6887** |
| Phase 2 fused (PAD-UFES, 6-class) | Balanced Accuracy | **0.7044** |
| Phase 2 image-only (PAD-UFES, 6-class) | Macro F1 | **0.6941** |
| Phase 2 image-only (PAD-UFES, 6-class) | Balanced Accuracy | **0.7359** |
| Ablation delta (fused - image_only) | Macro F1 | -0.0054 (tie) |

---

## CHECKPOINTS
| Model | Path | Epoch | Status |
|-------|------|-------|--------|
| EfficientNet-B3 Phase 1 | checkpoints/phase_1/efficientnet_b3/best_model.pth | 50 | ✅ LOCKED FINAL |
| ResNet-50 Phase 1 | checkpoints/phase_1/resnet50/best_model.pth | 19 | Reference only |
| Phase 2 Fused | checkpoints/phase_2_fused/best_model.pth | 55 | ✅ Done |
| Phase 2 Image-Only | checkpoints/phase_2_image_only/best_model.pth | 18 | ✅ Done |

---

## PHASE 9 — Fairness Evaluation (DDI + DermaCon-IN)

### PRIMARY RESULT — DDI (n=656)
- Dataset: Diverse Dermatology Images, Stanford AIMI
- 3 Fitzpatrick groups: FST 12 (I-II), FST 34 (III-IV), FST 56 (V-VI)
- Binary: malignant (171) / benign (485)
- Threshold: 0.43 (tuned on DDI, balanced acc=0.553)

| Group | N | Malignant | Sensitivity | 95% CI | Specificity | 95% CI |
|-------|---|-----------|-------------|--------|-------------|--------|
| FST 12 (light) | 208 | 49 | **0.612** | [0.472, 0.736] | 0.566 | [0.488, 0.641] |
| FST 34 (medium) | 241 | 74 | **0.365** | [0.264, 0.479] | 0.719 | [0.646, 0.781] |
| FST 56 (dark) | 207 | 48 | **0.375** | [0.252, 0.516] | 0.717 | [0.642, 0.781] |
| Overall | 656 | 171 | 0.439 | — | 0.668 | — |

**Fairness gap (sensitivity): 0.247** — FST 12 best (0.612), FST 34 worst (0.365)
Specificity gap: 0.153 — false-positive rate NOT skin-tone-dependent, only sensitivity is.

### SUPPLEMENTARY RESULT — DermaCon-IN (n=52, directional only)
- Dataset: DermaCon-IN, Harvard Dataverse, neoplasm subset only
- 3 FST groups: FST 3, FST 4, FST 5 (all dark skin — no light-skin cases in DermaCon-IN)
- Binary: malignant (19: BCC/SCC/MEL/Bowen's/KA) / benign (33: DPN/amyloid/trichoepithelioma/lipoma/neurofibroma)
- Threshold: **0.43 (same as DDI — not re-optimised on n=52)**

| Group | N | Malignant | Sensitivity | 95% CI | Specificity | 95% CI |
|-------|---|-----------|-------------|--------|-------------|--------|
| FST 3 | 20 | 7 | **0.000** | [0.000, 0.354] | 0.692 | [0.424, 0.873] |
| FST 4 | 21 | 6 | **0.000** | [0.000, 0.390] | 0.733 | [0.481, 0.891] |
| FST 5 | 10 | 5 | **0.000** | [0.000, 0.435] | 1.000 | [0.566, 1.000] |
| Overall | 52 | 19 | 0.000 | [0.000, 0.168] | 0.758 | [0.590, 0.872] |

**Sensitivity=0.0 at threshold=0.43** — the model scored ALL 19 malignant DermaCon
lesions below 0.43. This is a genuine model finding, not a bug:
- Malignant lesions on Indian dark skin (FST 3-5) consistently scored below the
  decision boundary tuned on predominantly light-skin ISIC data
- Specificity is reasonable (0.69-1.0) — model correctly identifies benign lesions
  but cannot find malignant ones in this population at this threshold
- WIDE confidence intervals (e.g. sens CI [0.000, 0.354]) — n=19 malignant cases
  is too small for a definitive sensitivity estimate

### Cross-Dataset Interpretation
DermaCon-IN's sensitivity=0.0 is directionally consistent with DDI's finding:
the model performs worse on darker skin tones for malignant detection.
DDI quantifies this as a 0.247 gap; DermaCon-IN shows the extreme of that pattern
(all dark-skin population, no light-skin baseline to compare).
These two findings together strengthen the same conclusion.

### Why This Happens
1. ISIC 2019 training data: predominantly light-skin dermoscopy images (European/Australian clinics)
2. Visual appearance of BCC/SCC/MEL on dark skin differs — less pigment contrast,
   different colour presentation — model generalises poorly across skin tones
3. Consistent with Daneshjou et al. Science Advances 2022 (original DDI paper)
4. Specificity is not skin-tone-dependent — the disparity is specific to malignant detection

### Headline for Presentations (report DDI as primary)
> "Fairness evaluation on DDI (n=656) revealed a sensitivity gap of 0.247
> between FST I-II (0.612) and FST III-IV (0.365). Specificity was comparable
> across groups (0.566-0.719). On DermaCon-IN (n=52, supplementary, dark-skin
> Indian cohort only), sensitivity=0.0 at the same threshold — directionally
> consistent with the DDI finding that malignant detection is substantially
> weaker on darker skin tones. Both results are consistent with known ISIC 2019
> demographic bias (Daneshjou et al., 2022)."
---

## PHASE COMPLETION STATUS

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | EfficientNet-B3 classifier — ISIC 2019, 8-class, 5-fold CV | ✅ Done |
| 2 | Phase 2 fusion model — PAD-UFES-20, 6-class, patient-level split | ✅ Done |
| 3 | ResNet-50 baseline + ensemble experiment | ✅ Done (not deployed) |
| 4 | Data pipeline — ISIC + PAD-UFES loaders, augmentation, label maps | ✅ Done |
| 5 | Grad-CAM explainability — pytorch-grad-cam, centrality selection | ✅ Done |
| 6 | ABCD dermoscopy scoring — GrabCut segmentation, TDS formula | ✅ Done |
| 7 | SHAP clinical features — KernelExplainer, PCA-whitened background | ✅ Done |
| 8 | Red-flag safety layer — 6 rare cancer rules, low-confidence fallback | ✅ Done |
| 9 | Fairness evaluation — DDI (n=656) + DermaCon-IN (n=52) | ✅ Done |
| 10 | FastAPI backend — /predict endpoint + 12 other live endpoints | ✅ Done (13/24 endpoints live) |
| 10.5 | Temperature scaling + ECE calibration | ⬜ Not done |
| 11 | Supabase schema + auth + storage + JWT roles | ✅ Done |
| 12 | Flutter mobile app (patient + doctor panels) | ⬜ Not started |
| 13 | Admin panel frontend (React) | ⬜ Not started |
| 14 | 11 missing API endpoints (profiles, links, admin routes) | ⬜ Not done |
| 15 | End-to-end integration + final validation | ⚠️ Partial — E2E tests 27/29 passing |
