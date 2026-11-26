# Assets

Visual evidence of the project — dataset samples, training results, explainability outputs, and fairness analysis.

---

## `images/isic_samples/` — ISIC 2019 Dermoscopy Samples

One example image per class from the ISIC 2019 training set. All images are dermoscopy photographs.

| File | Class | Full Name |
|------|-------|-----------|
| `MEL_ISIC_0000002.jpg` | MEL | Melanoma |
| `NV_ISIC_0000000.jpg` | NV | Melanocytic Nevus |
| `BCC_ISIC_0024331.jpg` | BCC | Basal Cell Carcinoma |
| `AK_ISIC_0024468.jpg` | AK | Actinic Keratosis |
| `BKL_ISIC_0010491.jpg` | BKL | Benign Keratosis |
| `SCC_ISIC_0024329.jpg` | SCC | Squamous Cell Carcinoma |
| `DF_ISIC_0024318.jpg` | DF | Dermatofibroma |
| `VASC_ISIC_0024370.jpg` | VASC | Vascular Lesion |

---

## `images/ddi_samples/` — DDI Diverse Dermatology Images

Five samples from the DDI dataset covering all three Fitzpatrick skin tone groups. These are **clinical photographs**, not dermoscopy — showing the real-world diversity the model is evaluated on for fairness.

| File | Skin Tone Group | Label | Disease |
|------|----------------|-------|---------|
| `FST12_basal_cell_carcinoma_000005.png` | FST I–II (light) | Malignant | BCC |
| `FST12_benign_nevus_000042.png` | FST I–II (light) | Benign | Melanocytic Nevi |
| `FST34_basal_cell_carcinoma_000010.png` | FST III–IV (medium) | Malignant | BCC |
| `FST34_benign_nevus_000036.png` | FST III–IV (medium) | Benign | Melanocytic Nevi |
| `FST56_melanoma_in_situ_000001.png` | FST V–VI (dark) | Malignant | Melanoma in Situ |

---

## `images/padufes_samples/` — PAD-UFES-20 Smartphone Samples

One smartphone image per class from PAD-UFES-20. Unlike ISIC, these are taken with real patient smartphones under uncontrolled conditions — the domain used for Phase 2 multimodal fusion training.

| File | Class | Full Name | Type |
|------|-------|-----------|------|
| `BCC_PAT_46_881_939.png` | BCC | Basal Cell Carcinoma | Cancer |
| `SCC_PAT_380_1540_959.png` | SCC | Squamous Cell Carcinoma | Cancer |
| `MEL_PAT_680_1289_182.png` | MEL | Melanoma | Cancer |
| `ACK_PAT_1545_1867_547.png` | ACK | Actinic Keratosis | Pre-cancer |
| `NEV_PAT_1516_1765_530.png` | NEV | Nevus | Benign |
| `SEK_PAT_1549_1882_230.png` | SEK | Seborrhoeic Keratosis | Benign |

---

## `results/` — Training & Evaluation Results

Publication-quality figures from training runs, cross-validation, and model comparison.

| File | What It Shows |
|------|---------------|
| `fig01_phase1_loss_f1_curves.png` | Phase 1 training loss + F1 curves over 60 epochs |
| `fig02_phase1_cv_folds.png` | 5-fold cross-validation balanced accuracy per fold |
| `fig03_phase1_per_class_f1.png` | Per-class F1 scores (EfficientNet-B3) |
| `fig04_phase1_confusion_matrix.png` | Phase 1 confusion matrix (8 classes) |
| `fig05_phase1_auc_per_class.png` | ROC-AUC per class |
| `fig06_phase2_ablation.png` | Phase 2 ablation: image-only vs fused model |
| `fig09_phase1_model_comparison.png` | EfficientNet-B3 vs ResNet-50 vs Ensemble |
| `phase1_confusion_matrix.png` | Final Phase 1 confusion matrix (single-split) |
| `phase1_roc_curves.png` | ROC curves per class |
| `cm_efficientnet_b3.png` | Confusion matrix — EfficientNet-B3 |
| `cm_efficientnet_b3_tta.png` | Confusion matrix — EfficientNet-B3 + TTA |
| `cm_ensemble.png` | Confusion matrix — Ensemble |
| `cm_weighted_ensemble_tta.png` | Confusion matrix — Weighted Ensemble + TTA |

---

## `explainability/` — Grad-CAM & SHAP

| File | What It Shows |
|------|---------------|
| `gradcam_00_MEL.png` | Grad-CAM activation map — Melanoma |
| `gradcam_01_BCC.png` | Grad-CAM activation map — Basal Cell Carcinoma |
| `gradcam_02_SCC.png` | Grad-CAM activation map — SCC (known weak class) |
| `gradcam_03_AK.png` | Grad-CAM activation map — Actinic Keratosis |
| `gradcam_04_NV.png` | Grad-CAM activation map — Melanocytic Nevus |
| `gradcam_05_BKL.png` | Grad-CAM activation map — Benign Keratosis |
| `gradcam_06_DF.png` | Grad-CAM activation map — Dermatofibroma |
| `gradcam_07_VASC.png` | Grad-CAM activation map — Vascular Lesion |
| `shap_summary_bar.png` | Global SHAP feature importance (clinical features) |
| `shap_summary_beeswarm.png` | SHAP beeswarm — feature value vs impact distribution |
| `shap_per_class.png` | Per-class SHAP — top features per diagnostic class |
| `symptom_correlation.png` | Symptom correlation matrix |

---

## `fairness/` — Fairness & Clinical Analysis

| File | What It Shows |
|------|---------------|
| `fig07_fairness_ddi_skin_tone.png` | DDI fairness — sensitivity/specificity by skin tone (FST groups) |
| `fig08_fairness_dermacon.png` | DermaCon-IN fairness — dark-skin Indian cohort |
| `ddi_fairness_plot.png` | Detailed DDI fairness with confidence intervals |
| `dermacon_fairness_plot.png` | Detailed DermaCon-IN fairness |
| `symptom_per_class_heatmap.png` | Per-class symptom true-rate heatmap (PAD-UFES-20) |
| `symptom_distribution.png` | Overall symptom distribution across dataset |
