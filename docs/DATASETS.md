# Datasets — Specification & Download Guide

This project uses four public datasets. Full image directories are **not included** in the repository due to size. Download instructions and exact specifications are below.

---

## 1. ISIC 2019 (Primary Training Dataset)

| Attribute | Detail |
|-----------|--------|
| **Host / Access** | [challenge.isic-archive.com](https://challenge.isic-archive.com/data/) — free, no registration |
| **Total images** | 25,331 training + 8,238 test |
| **Image format** | JPEG, variable resolution |
| **Image type** | Dermoscopy |
| **Classes** | 8 (see below) |
| **Download size** | ~9 GB (training images) |
| **Place files in** | `dataset/ISIC_2019_Training_Input/` |

### Class Distribution (Training Set)
| Code | Full Name | Count | % |
|------|-----------|------:|--:|
| NV | Melanocytic Nevus | 12,875 | 50.8% |
| MEL | Melanoma | 4,522 | 17.9% |
| BCC | Basal Cell Carcinoma | 3,323 | 13.1% |
| BKL | Benign Keratosis | 2,624 | 10.4% |
| AK | Actinic Keratosis | 867 | 3.4% |
| SCC | Squamous Cell Carcinoma | 628 | 2.5% |
| VASC | Vascular Lesion | 253 | 1.0% |
| DF | Dermatofibroma | 239 | 0.9% |

**Key caveat**: Contains HAM10000 as a subset. Split by `lesion_id` (not `image_id`) to avoid leakage — this project does this correctly in `data/processed/`.

---

## 2. PAD-UFES-20 (Multimodal Fusion Dataset)

| Attribute | Detail |
|-----------|--------|
| **Host / Access** | [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1) — free, direct download |
| **Total images** | 2,298 |
| **Unique patients** | 1,373 |
| **Image format** | PNG, real smartphone photos (variable resolution) |
| **Classes** | 6 (see below) |
| **Clinical features** | 14 per sample (age, sex, Fitzpatrick, symptoms) |
| **Missing data** | ~35% on Fitzpatrick, sex, diameter fields |
| **Download size** | ~700 MB |
| **Place files in** | `dataset/padufes/images/` and metadata at `dataset/padufes/metadata.csv` |

### Class Distribution
| Code | Full Name | Type | Count |
|------|-----------|------|------:|
| BCC | Basal Cell Carcinoma | Cancer | 845 |
| AK | Actinic Keratosis | Pre-cancer | 730 |
| NV | Nevus | Benign | 244 |
| BKL | Seborrhoeic Keratosis | Benign | 235 |
| SCC | Squamous Cell Carcinoma | Cancer | 192 |
| MEL | Melanoma | Cancer | 52 |

**Key caveat**: Only dataset with real smartphone images and clinical metadata — both are required for Phase 2 (multimodal fusion).

### Clinical Feature Missingness (Phase 2 Training Set, n=2,061)
| Feature | Missing |
|---------|--------:|
| age | 0.0% |
| sex | 34.3% |
| fitzpatrick | 34.3% |
| diameter_1, diameter_2 | 34.3% |
| itch, grew, hurt, changed, bleed, elevation | 0.0% |

### Per-Class Symptom True-Rate
| Class | itch | grew | hurt | changed | bleed | elevation |
|-------|-----:|-----:|-----:|--------:|------:|----------:|
| MEL | 18.8% | 75.0% | 0.0% | 66.7% | 0.0% | 29.2% |
| BCC | 76.5% | 50.5% | 36.6% | 9.3% | 54.2% | 85.4% |
| SCC | 78.4% | 44.9% | 24.0% | 15.6% | 34.1% | 80.2% |
| AK | 78.5% | 19.0% | 6.6% | 4.4% | 13.3% | 28.3% |
| NV | 8.4% | 54.9% | 1.4% | 8.4% | 0.9% | 64.7% |
| BKL | 29.2% | 47.0% | 1.0% | 2.5% | 2.5% | 77.2% |

---

## 3. DDI — Diverse Dermatology Images (Fairness Evaluation Only)

| Attribute | Detail |
|-----------|--------|
| **Host / Access** | [Stanford AIMI](https://stanfordaimi.azurewebsites.net/datasets/35856163-73c4-496f-9c31-4885a23628d5) — requires registration + signed Research Use Agreement |
| **Total images** | 656 |
| **Image format** | JPEG, clinical photographs (not dermoscopy) |
| **Labels** | Binary: malignant / benign |
| **Skin tone labels** | Fitzpatrick groups: FST 12 (I–II), FST 34 (III–IV), FST 56 (V–VI) |
| **Download size** | ~500 MB |
| **Place files in** | `dataset/ddi/` |

**Usage in this project**: Held-out fairness evaluation only — never used for training. Measures sensitivity/specificity gaps across skin tones.

| Group | N | Malignant | Sensitivity | Specificity |
|-------|---|----------:|------------:|------------:|
| FST I–II (light) | 208 | 49 | 0.612 | 0.566 |
| FST III–IV (medium) | 241 | 74 | 0.365 | 0.719 |
| FST V–VI (dark) | 207 | 48 | 0.375 | 0.717 |
| **Overall** | **656** | **171** | **0.439** | **0.668** |

**Fairness gap (sensitivity): 0.247** — model substantially underperforms on darker skin tones for malignant detection.

---

## 4. DermaCon-IN (Supplementary Fairness Evaluation)

| Attribute | Detail |
|-----------|--------|
| **Host / Access** | [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) — free registration |
| **Subset used** | Neoplasm cases only: 52 images (19 malignant, 33 benign) |
| **Population** | Indian patients, FST 3–5 (all dark skin — no light-skin baseline) |
| **Image format** | Clinical photographs |
| **Place files in** | `dataset/dermacon/DATASET/` |

**Usage in this project**: Supplementary fairness evaluation. At the same threshold as DDI (0.43), sensitivity = 0.0 on all 19 malignant cases — directionally consistent with DDI finding.

---

## Combined Coverage Summary

| Dataset | Images | Classes | Format | Role |
|---------|-------:|--------:|--------|------|
| ISIC 2019 | 25,331 | 8 | Dermoscopy JPEG | Phase 1 training |
| PAD-UFES-20 | 2,298 | 6 | Smartphone PNG + 14 clinical features | Phase 2 training (fusion) |
| DDI | 656 | 2 (binary) | Clinical JPEG | Fairness evaluation |
| DermaCon-IN | 52 (subset) | 2 (binary) | Clinical | Supplementary fairness |

---

## Quick Setup (after downloading)

```bash
# Verify ISIC split (no lesion leakage)
python -c "import pandas as pd; df=pd.read_csv('data/processed/all_splits_metadata.csv'); print(df['split'].value_counts())"

# Verify PAD-UFES class balance
python -c "import pandas as pd; df=pd.read_csv('data/processed/padufes_train.csv'); print(df['label'].value_counts())"

# Verify DDI metadata
python -c "import pandas as pd; df=pd.read_csv('dataset/ddi/ddi_metadata.csv'); print(df['skin_tone'].value_counts()); print('Malignant:', df['malignant'].sum())"
```
