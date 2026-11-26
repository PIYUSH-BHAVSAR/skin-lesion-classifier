# Skin Lesion Classification System

A multi-phase deep learning system for skin cancer detection, combining dermoscopy and smartphone image classification, multimodal clinical data fusion, Grad-CAM + SHAP explainability, and fairness evaluation across skin tones.

Built as a final year project. Backend is production-ready with a FastAPI REST API, Supabase database, JWT authentication, and a React admin panel.

---

## Results at a Glance

| Phase | Task | Model | Key Metric |
|-------|------|-------|------------|
| Phase 1 | 8-class dermoscopy (ISIC 2019) | EfficientNet-B3 + TTA | Balanced Accuracy **0.647 ± 0.022** (5-fold CV), Macro F1 **0.579 ± 0.020** |
| Phase 2 | 6-class smartphone (PAD-UFES-20) — image only | EfficientNet-B3 (transfer) | Balanced Accuracy **0.736**, Macro F1 **0.694** |
| Phase 2 | 6-class smartphone + 14 clinical features (fused) | EfficientNet-B3 + MLP fusion | Balanced Accuracy **0.704**, Macro F1 **0.689** |
| Fairness | Sensitivity by skin tone (DDI, n=656) | — | Gap: **0.247** (FST I–II vs III–IV) |

---

## Dataset Samples

### ISIC 2019 — Dermoscopy (8 classes)
| MEL | NV | BCC | AK |
|-----|----|-----|----|
| ![MEL](assets/images/isic_samples/MEL_ISIC_0000002.jpg) | ![NV](assets/images/isic_samples/NV_ISIC_0000000.jpg) | ![BCC](assets/images/isic_samples/BCC_ISIC_0024331.jpg) | ![AK](assets/images/isic_samples/AK_ISIC_0024468.jpg) |

| BKL | SCC | DF | VASC |
|-----|-----|----|------|
| ![BKL](assets/images/isic_samples/BKL_ISIC_0010491.jpg) | ![SCC](assets/images/isic_samples/SCC_ISIC_0024329.jpg) | ![DF](assets/images/isic_samples/DF_ISIC_0024318.jpg) | ![VASC](assets/images/isic_samples/VASC_ISIC_0024370.jpg) |

### PAD-UFES-20 — Smartphone Photos (6 classes)
| BCC | SCC | MEL | ACK | NEV | SEK |
|-----|-----|-----|-----|-----|-----|
| ![BCC](assets/images/padufes_samples/BCC_PAT_46_881_939.png) | ![SCC](assets/images/padufes_samples/SCC_PAT_380_1540_959.png) | ![MEL](assets/images/padufes_samples/MEL_PAT_680_1289_182.png) | ![ACK](assets/images/padufes_samples/ACK_PAT_1545_1867_547.png) | ![NEV](assets/images/padufes_samples/NEV_PAT_1516_1765_530.png) | ![SEK](assets/images/padufes_samples/SEK_PAT_1549_1882_230.png) |

### DDI — Fairness Evaluation (3 skin tone groups)
| FST I–II (light) | FST III–IV (medium) | FST V–VI (dark) |
|------------------|---------------------|-----------------|
| ![FST12](assets/images/ddi_samples/FST12_basal_cell_carcinoma_000005.png) | ![FST34](assets/images/ddi_samples/FST34_basal_cell_carcinoma_000010.png) | ![FST56](assets/images/ddi_samples/FST56_melanoma_in_situ_000001.png) |

---

## Training Results

### Phase 1 — Loss & F1 Curves · Cross-Validation · Per-Class F1
| Training Curves | 5-Fold CV | Per-Class F1 |
|-----------------|-----------|--------------|
| ![curves](assets/results/fig01_phase1_loss_f1_curves.png) | ![cv](assets/results/fig02_phase1_cv_folds.png) | ![per_class](assets/results/fig03_phase1_per_class_f1.png) |

### Model Comparison · Confusion Matrix · ROC-AUC
| Model Comparison | Confusion Matrix | ROC-AUC |
|------------------|-----------------|---------|
| ![compare](assets/results/fig09_phase1_model_comparison.png) | ![cm](assets/results/fig04_phase1_confusion_matrix.png) | ![auc](assets/results/fig05_phase1_auc_per_class.png) |

### Phase 2 Ablation — Image-Only vs Clinical Fusion
![ablation](assets/results/fig06_phase2_ablation.png)

---

## Explainability

### Grad-CAM — Activation Maps per Class
| MEL | BCC | SCC | AK |
|-----|-----|-----|----|
| ![mel](assets/explainability/gradcam_00_MEL.png) | ![bcc](assets/explainability/gradcam_01_BCC.png) | ![scc](assets/explainability/gradcam_02_SCC.png) | ![ak](assets/explainability/gradcam_03_AK.png) |

| NV | BKL | DF | VASC |
|----|-----|----|------|
| ![nv](assets/explainability/gradcam_04_NV.png) | ![bkl](assets/explainability/gradcam_05_BKL.png) | ![df](assets/explainability/gradcam_06_DF.png) | ![vasc](assets/explainability/gradcam_07_VASC.png) |

### SHAP — Clinical Feature Importance (PAD-UFES-20)
| Global Bar | Beeswarm | Per-Class |
|-----------|----------|-----------|
| ![bar](assets/explainability/shap_summary_bar.png) | ![beeswarm](assets/explainability/shap_summary_beeswarm.png) | ![per_class](assets/explainability/shap_per_class.png) |

> Top global features: **age** (dominant), followed by **elevation** and **bleed** as the strongest symptom predictors for BCC/SCC. All 6 symptoms confirmed sensitive by direct model probing (logit delta 0.09–0.19 per flip).

---

## Fairness Evaluation

| DDI — Sensitivity by Skin Tone | DermaCon-IN — Dark Skin Cohort |
|--------------------------------|-------------------------------|
| ![ddi](assets/fairness/fig07_fairness_ddi_skin_tone.png) | ![dermacon](assets/fairness/fig08_fairness_dermacon.png) |

**Key finding**: Sensitivity gap of **0.247** between FST I–II (0.612) and FST III–IV (0.365) on DDI (n=656). Specificity is comparable across groups — the disparity is specific to malignant detection, consistent with ISIC 2019's demographic bias ([Daneshjou et al., 2022](https://www.science.org/doi/10.1126/sciadv.abq6147)).

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Input                                │
│          Image (dermoscopy / smartphone)                    │
│          + Optional: 14 clinical features                   │
└───────────────────────┬─────────────────────────────────────┘
                        │
          ┌─────────────▼──────────────┐
          │     EfficientNet-B3        │  ← ImageNet pretrained
          │     (Phase 1: ISIC 2019)   │    300×300 input
          │     Balanced Acc: 0.647    │    FocalLoss + TTA
          └─────────────┬──────────────┘
                        │ Transfer weights (100%)
          ┌─────────────▼──────────────┐
          │  Phase 2 Dual-Head Model   │
          │  ┌──────────┐ ┌─────────┐ │
          │  │ 8-class  │ │ 6-class │ │  ← Prevents catastrophic forgetting
          │  │ (frozen) │ │ (fused) │ │
          │  └──────────┘ └────┬────┘ │
          │            Clinical MLP   │
          │            (14 → 64 → 32) │
          └─────────────┬──────────────┘
                        │
     ┌──────────────────┼────────────────────┐
     │                  │                    │
┌────▼─────┐    ┌───────▼──────┐    ┌────────▼────────┐
│ Grad-CAM │    │ SHAP Clinical│    │  ABCD Safety    │
│ (visual  │    │ (feature     │    │  Layer + Red-   │
│  explain)│    │  importance) │    │  Flag Rules     │
└──────────┘    └──────────────┘    └─────────────────┘
                        │
          ┌─────────────▼──────────────┐
          │      FastAPI Backend       │
          │  13 live endpoints         │
          │  JWT auth (3 roles)        │
          │  Supabase + RLS            │
          └─────────────┬──────────────┘
                        │
          ┌─────────────▼──────────────┐
          │     React Admin Panel      │
          │  User mgmt · Monitoring    │
          └────────────────────────────┘
```

---

## Project Structure

```
├── src/
│   ├── models/          # EfficientNet-B3, ResNet-50, fusion model
│   ├── data/            # Data loaders, augmentation, label maps
│   ├── training/        # Training loops, focal loss, schedulers
│   ├── evaluation/      # Metrics, cross-validation, model selection
│   ├── explainability/  # Grad-CAM, SHAP, ABCD scoring
│   ├── calibration/     # Temperature scaling, ECE
│   ├── safety/          # Red-flag rules, low-confidence fallback
│   └── api/             # FastAPI app, auth, Supabase schema
├── configs/             # YAML configs for all training phases
├── frontend/            # React admin panel (Vite)
├── data/processed/      # Split metadata CSVs (no images)
├── docs/                # API reference, setup guides, dataset specs
├── assets/              # Sample images, result figures, explainability plots
├── results/             # Phase 1 metrics JSON + plots
├── outputs/reports/     # Full evaluation: confusion matrices, SHAP, fairness
├── dataset/             # Metadata CSVs only (images downloaded separately)
├── .env.example         # Environment variable template
└── requirements.txt     # Python dependencies
```

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/<your-username>/skin-lesion-classifier.git
cd skin-lesion-classifier
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in: SUPABASE_URL, SUPABASE_KEY, JWT_SECRET
```

### 3. Download datasets

See **[docs/DATASETS.md](docs/DATASETS.md)** for download links and where to place files.

### 4. Run the API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: `http://localhost:8000/docs`

### 5. Run the admin panel

```bash
cd frontend
npm install
npm run dev
```

---

## API Endpoints (13 live)

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| GET | `/health` | ❌ | System health check |
| POST | `/auth/signup` | ❌ | Register user |
| POST | `/auth/login` | ❌ | Login + get JWT |
| POST | `/auth/refresh` | ❌ | Refresh access token |
| GET | `/auth/me` | ✅ | Current user profile |
| POST | `/predict` | ✅ | Skin lesion prediction |
| POST | `/patients` | ✅ 🔐 | Create patient record |
| GET | `/patients/{id}` | ✅ 🔐 | List patients |
| GET | `/patients/{id}/history` | ✅ | Patient prediction history |
| POST | `/lesion-cases` | ✅ | Create lesion case |
| GET | `/predictions/{id}` | ✅ | Get prediction result |
| POST | `/doctor-review` | ✅ 🔐 | Submit doctor review |

**Roles**: `patient` · `doctor` · `admin` — enforced via JWT + Supabase RLS.

Full reference: [docs/API_ENDPOINTS.md](docs/API_ENDPOINTS.md) · Examples: [docs/API_EXAMPLES.md](docs/API_EXAMPLES.md)

---

## Datasets

| Dataset | Images | Type | Role |
|---------|-------:|------|------|
| [ISIC 2019](https://challenge.isic-archive.com/data/) | 25,331 | Dermoscopy | Phase 1 training |
| [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) | 2,298 | Smartphone + clinical | Phase 2 training |
| [DDI](https://stanfordaimi.azurewebsites.net/datasets/35856163-73c4-496f-9c31-4885a23628d5) | 656 | Clinical | Fairness evaluation |
| [DermaCon-IN](https://dataverse.harvard.edu/) | 52 (subset) | Clinical | Supplementary fairness |

Images are not included in this repository. See [docs/DATASETS.md](docs/DATASETS.md) for download instructions.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML framework | PyTorch 2.1 + timm (EfficientNet-B3) |
| Explainability | pytorch-grad-cam, SHAP KernelExplainer |
| Augmentation | Albumentations |
| Backend API | FastAPI + Uvicorn |
| Database | Supabase (PostgreSQL + RLS) |
| Auth | JWT (access + refresh tokens, 3 roles) |
| Frontend | React + Vite + Lucide |
| Training hardware | NVIDIA RTX 3050 6GB, CUDA |

---

## Key Design Decisions

**Lesion-level train/val/test split** — ISIC 2019 contains duplicate images of the same lesion. All splits are on `lesion_id` to prevent leakage. Split metadata is in `data/processed/`.

**FocalLoss over CrossEntropy** — class imbalance in ISIC 2019 (NV = 51%) handled with FocalLoss(γ=2) + label smoothing 0.1, not oversampling.

**TTA at inference** — multi-crop + flip averaging improves balanced accuracy without retraining.

**Phase 2 dual-head** — the Phase 1 8-class head is frozen during Phase 2 fine-tuning to prevent catastrophic forgetting of dermoscopy knowledge while training the 6-class fusion head on PAD-UFES-20.

**Ablation on fusion** — clinical fusion and image-only are statistically tied on PAD-UFES-20 (ΔF1 = 0.005). The clinical encoder adds training noise at this dataset size (n=1,830, 35% feature missingness). Reported honestly — no cherry-picking.

**SHAP in PCA-whitened space** — raw correlated symptom columns share coalition credit arbitrarily in KernelSHAP. Features are PCA-whitened before SHAP computation and rotated back so reported values are in the original interpretable feature basis.

---

## Documentation

| Doc | Contents |
|-----|---------|
| [docs/DATASETS.md](docs/DATASETS.md) | Dataset specs, download links, missingness stats, fairness results |
| [docs/API_ENDPOINTS.md](docs/API_ENDPOINTS.md) | Full API endpoint reference |
| [docs/API_EXAMPLES.md](docs/API_EXAMPLES.md) | cURL / Python / JS code examples |
| [docs/API_WORKFLOWS.md](docs/API_WORKFLOWS.md) | Auth flows, RBAC matrix, architecture diagrams |
| [docs/JWT_AUTH.md](docs/JWT_AUTH.md) | JWT implementation: token lifecycle, roles, security |
| [docs/SUPABASE_SETUP.md](docs/SUPABASE_SETUP.md) | Supabase project creation, schema, storage setup |
| [docs/ADMIN_PANEL_GUIDE.md](docs/ADMIN_PANEL_GUIDE.md) | Admin panel usage and configuration |

---

## License

**© 2026 Piyush Bhavsar. All Rights Reserved.**

This repository is publicly visible for academic review and evaluation purposes only. Copying, reusing, distributing, or building on this code — in whole or in part — is not permitted without prior written permission from the author.

See [LICENSE](LICENSE) for full terms. For permissions or enquiries: piyushbhavsar1665@gmail.com

---

Dataset licenses apply separately:
- ISIC 2019: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- PAD-UFES-20: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- DDI: Non-commercial research use only (signed agreement required)
