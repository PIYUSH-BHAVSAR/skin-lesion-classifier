# Phase 1 — Confusion Analysis
**Model:** EfficientNet-B3 + TTA (Final Phase 1 model)
**Split:** Validation set (`isic_val.csv`, 2,555 images, 8 classes)
**Generated:** Phase 4 §4.5 evaluation run

---

## AK and SCC Confusion Breakdown

### Raw Numbers (EfficientNet-B3 + TTA)

| True Class | Correct | Confused as BCC | Confused as BKL | Confused as SCC | Confused as MEL | Other |
|------------|---------|-----------------|-----------------|-----------------|-----------------|-------|
| AK (n=61)  | 13 (21.3%) | 16 (26.2%) | 13 (21.3%) | 11 (18.0%) | 7 (11.5%) | 1 (1.6%) |
| SCC (n=68) | 23 (33.8%) | 19 (27.9%) | 11 (16.2%) | — | 7 (10.3%) + 7→AK (10.3%) | 1 (1.5%) |

### Corrected Clinical Framing (canonical — cite this section in all reports)

AK, SCC, and BCC share overlapping visual and dermoscopic features (rough texture,
scaly surface, indistinct borders, similar coloring), even though they are biologically
distinct conditions arising from different cell types. Only AK-to-SCC represents an
actual clinical progression (actinic keratosis is a recognised precursor to squamous
cell carcinoma); BCC is a separate, parallel non-melanoma cancer, not a further stage
of this progression.

**What this means for the model's errors:**
The model's AK/SCC/BCC confusion cluster reflects genuine visual similarity between
these lesion types — a difficulty also documented in the dermoscopy literature.
This is NOT a sign of a broken model; it is a known hard problem even for experienced
dermatologists using dermoscopy. Paper 8 (PAD-UFES-20 baseline) reported the same
SEK↔ACK confusion pattern for the same biological reason.

**What is NOT correct to say:**
- ~~"AK progresses to SCC which progresses to BCC"~~ — BCC is not downstream of SCC.
- ~~"AK→SCC→BCC progression pathway"~~ — this conflates two separate cancer lineages.

**What IS correct to say:**
- AK can progress to SCC (pre-malignant → malignant, squamous lineage).
- BCC arises independently from basal cells — a parallel, separate cancer type.
- The confusion cluster {AK, SCC, BCC, BKL} exists because all four share surface
  texture and coloring features in dermoscopic images, not because of biological
  progression relationships.

---

## Why AK and SCC Have Low Recall

### Sample size
- AK: only 61 validation samples — confidence intervals on per-class metrics are wide.
- SCC: only 68 validation samples — same limitation.
- With this few samples, a 10% recall swing is ~6 images. Not statistically robust.

### Visual ambiguity
Dermoscopic AK and SCC are genuinely difficult to distinguish, even for dermatologists.
Both present as rough, scaly, pink-to-red lesions with irregular borders.
The ISIC 2019 challenge leaderboard shows similar confusion for these classes across
all submitted models, including those trained on much larger datasets.

### Implication for deployment
The rule-based safety layer (Phase 8) handles the clinical consequence: any low-confidence
prediction (< 0.55 softmax) routes to "Uncertain — refer to dermatologist" rather than
presenting a specific AK or SCC label to the user. This is the correct clinical safeguard
for a screening tool — flag uncertainty explicitly rather than forcing a low-confidence label.

---

## Supporting Literature
- **Paper 8** (Pacheco et al., PAD-UFES-20, 2020): reports SEK (BKL) ↔ ACK (AK) confusion
  as a consistent finding, attributing it to shared surface texture features.
- **ISIC 2019 Challenge Leaderboard**: top-performing models show AK and SCC as the two
  consistently lowest-recall classes across all architectures.
- **Esteva et al. (2017)**: notes that AK-vs-SCC distinction is considered difficult even
  under expert dermoscopic evaluation.

---

## Single Source of Truth

This file is the **canonical reference** for the AK/SCC/BCC confusion analysis.
All other documents (Stage report, synopsis update, API response descriptions) should
cite or quote this file rather than re-deriving the framing independently.
Do not reproduce the incorrect "AK→SCC→BCC progression" framing anywhere.
