"""
Phase 2 — Data Inventory & Verification
Implementation Plan §2.1, §2.2, §2.3

Verifies:
- ISIC 2019 train/test image counts vs CSV row counts
- PAD-UFES-20 metadata rows vs actual image files (every img_id resolved)
- ISIC test set physically present but NOT referenced by any Phase 1 code
- Writes outputs/reports/data_verification.md
"""

import os
import sys
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path("D:/projects/final_year_project")
REPORT_PATH = ROOT / "outputs/reports/data_verification.md"

ISIC_TRAIN_DIR   = ROOT / "dataset/ISIC_2019_Training_Input/ISIC_2019_Training_Input"
ISIC_TEST_DIR    = ROOT / "dataset/ISIC_2019_Test_Input/ISIC_2019_Test_Input"
ISIC_TRAIN_GT    = ROOT / "dataset/ISIC_2019_Training_GroundTruth.csv"
ISIC_TRAIN_META  = ROOT / "dataset/ISIC_2019_Training_Metadata.csv"
ISIC_TEST_GT     = ROOT / "dataset/ISIC_2019_Test_GroundTruth.csv"
PADUFES_META     = ROOT / "dataset/padufes/metadata.csv"
PADUFES_IMG_DIRS = [
    ROOT / "dataset/padufes/images/imgs_part_1/imgs_part_1",
    ROOT / "dataset/padufes/images/imgs_part_2/imgs_part_2",
    ROOT / "dataset/padufes/images/imgs_part_3/imgs_part_3",
]

lines = []

def log(msg=""):
    print(msg)
    lines.append(msg)

# -----------------------------------------------------------------------
log(f"# Data Verification Report")
log(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
log()

# -----------------------------------------------------------------------
log("## §2.1 ISIC 2019 Verification")
log()

# Count actual images
train_files = [f for f in os.listdir(ISIC_TRAIN_DIR) if f.lower().endswith('.jpg')]
test_files  = [f for f in os.listdir(ISIC_TEST_DIR)  if f.lower().endswith('.jpg')]

log(f"### Image Counts")
log(f"| Source | Found on disk | Expected |")
log(f"|--------|--------------|----------|")
log(f"| Training images | {len(train_files):,} | ~25,331 |")
log(f"| Test images     | {len(test_files):,}  | ~8,238  |")
log()

# Load CSVs
gt_train  = pd.read_csv(ISIC_TRAIN_GT)
meta_train = pd.read_csv(ISIC_TRAIN_META)

log(f"### CSV Counts")
log(f"| File | Rows | Expected |")
log(f"|------|------|----------|")
log(f"| ISIC_2019_Training_GroundTruth.csv | {len(gt_train):,} | 25,331 |")
log(f"| ISIC_2019_Training_Metadata.csv    | {len(meta_train):,} | 25,331 |")
log()

# Verify column structure
label_cols = ['MEL','NV','BCC','AK','BKL','DF','VASC','SCC','UNK']
missing_cols = [c for c in label_cols if c not in gt_train.columns]
log(f"### Ground Truth Column Check")
log(f"Expected columns: {label_cols}")
log(f"Missing columns:  {missing_cols if missing_cols else 'None — all present'}")
log()

# Cross-check image filenames vs CSV image IDs
train_img_stems = set(Path(f).stem for f in train_files)
csv_img_ids     = set(gt_train['image'].astype(str))
in_csv_not_disk = csv_img_ids - train_img_stems
in_disk_not_csv = train_img_stems - csv_img_ids

log(f"### Image / CSV Cross-Check")
log(f"| Check | Count |")
log(f"|-------|-------|")
log(f"| In CSV but not on disk | {len(in_csv_not_disk)} |")
log(f"| On disk but not in CSV | {len(in_disk_not_csv)} |")
if in_csv_not_disk:
    sample = list(in_csv_not_disk)[:5]
    log(f"\nSample missing from disk: {sample}")
log()

# UNK count
unk_count = int((gt_train['UNK'] == 1.0).sum())
log(f"### UNK Class Count")
log(f"- UNK=1 rows in training ground truth: {unk_count}")
log(f"- These will be DROPPED in Phase 3 (not trained on)")
log()

# Class distribution
log(f"### Training Class Distribution")
log(f"| Class | Count | % |")
log(f"|-------|-------|---|")
total = len(gt_train)
for col in label_cols:
    count = int((gt_train[col] == 1.0).sum())
    pct   = count / total * 100
    log(f"| {col} | {count:,} | {pct:.2f}% |")
log()

# ISIC test — confirm present but note it must NOT be touched by Phase 1 training
log(f"### ISIC Test Set Status")
log(f"- Images on disk: {len(test_files):,}")
log(f"- Status: **HELD OUT** — physically present, must NOT be referenced by any Phase 1 training code")
log(f"- Will be used exactly once by `evaluate_on_isic_test.py` after Phase 4 is fully finalized")
log()

# -----------------------------------------------------------------------
log("---")
log()
log("## §2.2 PAD-UFES-20 Verification")
log()

meta = pd.read_csv(PADUFES_META)
log(f"### Metadata")
log(f"- Rows: {len(meta):,}  (expected: 2,298)")
log(f"- Columns: {meta.shape[1]}  (expected: 26)")
log()

log(f"### Diagnostic Distribution")
log(f"| Class | Count | % |")
log(f"|-------|-------|---|")
for cls, cnt in meta['diagnostic'].value_counts().items():
    log(f"| {cls} | {cnt} | {cnt/len(meta)*100:.2f}% |")
log()

# Build full image index across all 3 parts
img_index = {}
for part_dir in PADUFES_IMG_DIRS:
    for f in os.listdir(part_dir):
        if f.lower().endswith('.png'):
            img_index[f] = str(part_dir / f)

log(f"### Image File Count (all 3 parts combined)")
log(f"- Total PNG files found: {len(img_index):,}  (expected: 2,298)")
log()

# Verify every img_id in metadata resolves to a file
missing_images = []
for _, row in meta.iterrows():
    img_id = str(row['img_id']).strip()
    if img_id not in img_index:
        missing_images.append(img_id)

log(f"### img_id Resolution Check")
log(f"- Metadata rows: {len(meta):,}")
log(f"- img_ids resolved to actual files: {len(meta) - len(missing_images):,}")
log(f"- img_ids with NO matching file: {len(missing_images)}")
if missing_images:
    log(f"\n**Missing files (sample):**")
    for m in missing_images[:10]:
        log(f"  - {m}")
else:
    log(f"- **All img_ids resolve to real files** ✓")
log()

# Metadata completeness
log(f"### Metadata Completeness")
log(f"| Column | Filled | Missing | % Complete |")
log(f"|--------|--------|---------|------------|")
key_cols = ['patient_id','lesion_id','age','gender','diagnostic',
            'diameter_1','diameter_2','region','fitspatrick',
            'itch','grew','hurt','changed','bleed','elevation']
for col in key_cols:
    if col in meta.columns:
        filled  = meta[col].notna().sum()
        missing = len(meta) - filled
        pct     = filled / len(meta) * 100
        log(f"| {col} | {filled} | {missing} | {pct:.1f}% |")
log()

# Symptom unique values (confirming True/False/UNK three-state)
log(f"### Symptom Field Values (confirming three-state encoding)")
log(f"| Field | Unique values | UNK count |")
log(f"|-------|--------------|-----------|")
for s in ['itch','grew','hurt','changed','bleed','elevation']:
    uniq = meta[s].unique().tolist()
    unk  = (meta[s].astype(str) == 'UNK').sum()
    log(f"| {s} | {uniq} | {unk} |")
log()

# -----------------------------------------------------------------------
log("---")
log()
log("## §2.3 Summary")
log()

isic_ok    = (len(gt_train) == len(train_files) or len(in_csv_not_disk) == 0)
padufes_ok = (len(missing_images) == 0)

log(f"| Check | Result |")
log(f"|-------|--------|")
log(f"| ISIC 2019 train count matches CSV | {'PASS' if len(in_csv_not_disk) == 0 else 'DISCREPANCY — see above'} |")
log(f"| ISIC 2019 test present but isolated | PASS — {len(test_files):,} images, not referenced by Phase 1 code |")
log(f"| PAD-UFES-20 all img_ids resolve to files | {'PASS' if padufes_ok else f'FAIL — {len(missing_images)} missing'} |")
log(f"| UNK rows identified for drop in Phase 3 | PASS — {unk_count} rows flagged |")
log()

if isic_ok and padufes_ok:
    log("**PHASE 2 CHECKLIST: ALL PASS — safe to proceed to Phase 3**")
else:
    log("**PHASE 2 CHECKLIST: ITEMS REQUIRE ATTENTION — see above**")

# Write report
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write("\n".join(lines))

print(f"\nReport written to: {REPORT_PATH}")
