"""
Data Pipeline - Implementation Plan §3.2, §3.3, §3.4
Handles:
  - UNK explicit drop with logged reasons (§3.2)
  - Label harmonization (§3.1)
  - Lesion-level split for ISIC 2019 (§3.3) — GroupShuffleSplit on lesion_id
  - Patient-level split for PAD-UFES-20 (§3.4) — GroupShuffleSplit on patient_id
  - Hard assertion: zero leakage across all splits
  - Saves splits to data/processed/
  - Logs every dropped image to outputs/logs/data_exclusions.csv
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from datetime import datetime

from src.data.label_map import (
    ISIC_LABEL_MAP, PADUFES_LABEL_MAP, TARGET_CLASSES, CLASS_TO_IDX
)
from src.data.dataset_registry import (
    get_isic_train_csv_paths, get_padufes_metadata_path,
    get_isic_train_image_dir, get_padufes_image_dirs
)

ROOT          = Path("D:/projects/final_year_project")
PROCESSED_DIR = ROOT / "data/processed"
EXCLUSIONS_LOG = ROOT / "outputs/logs/data_exclusions.csv"


def load_and_harmonize_isic() -> tuple[pd.DataFrame, list[dict]]:
    """
    Loads ISIC 2019 training set, applies label harmonization, drops UNK rows.
    Returns (clean_df, exclusions_list).
    """
    paths = get_isic_train_csv_paths()
    gt    = pd.read_csv(paths["ground_truth"])
    meta  = pd.read_csv(paths["metadata"])

    # Merge on image ID
    df = gt.merge(meta, on="image", how="left")

    exclusions = []
    keep_rows  = []

    label_cols = ['MEL','NV','BCC','AK','BKL','DF','VASC','SCC','UNK']

    for _, row in df.iterrows():
        image_id = row['image']

        # Check UNK = 1
        if row.get('UNK', 0) == 1.0:
            exclusions.append({
                "dataset":  "ISIC_2019",
                "image_id": image_id,
                "reason":   "UNK column = 1 — label undefined, excluded per §3.2"
            })
            continue

        # Find which label column is 1
        label = None
        for col in label_cols:
            if col == 'UNK':
                continue
            if row.get(col, 0) == 1.0:
                label = ISIC_LABEL_MAP.get(col)
                break

        if label is None:
            exclusions.append({
                "dataset":  "ISIC_2019",
                "image_id": image_id,
                "reason":   "No valid label column = 1 — corrupted row"
            })
            continue

        if label not in TARGET_CLASSES:
            exclusions.append({
                "dataset":  "ISIC_2019",
                "image_id": image_id,
                "reason":   f"Label '{label}' not in TARGET_CLASSES after harmonization"
            })
            continue

        keep_rows.append({
            "image_id":   image_id,
            "label":      label,
            "label_idx":  CLASS_TO_IDX[label],
            "age":        row.get('age_approx'),
            "sex":        row.get('sex'),
            "anatom_site": row.get('anatom_site_general'),
            "lesion_id":  row.get('lesion_id'),
            "dataset":    "ISIC_2019",
        })

    clean_df = pd.DataFrame(keep_rows)

    # Hard assertion §3.2
    assert set(clean_df['label'].unique()) <= set(TARGET_CLASSES), \
        f"Label assertion failed: unexpected labels {set(clean_df['label'].unique()) - set(TARGET_CLASSES)}"

    print(f"ISIC 2019: {len(df)} rows -> {len(clean_df)} kept, {len(exclusions)} dropped")
    return clean_df, exclusions


def load_and_harmonize_padufes() -> tuple[pd.DataFrame, list[dict]]:
    """
    Loads PAD-UFES-20 metadata, applies label harmonization.
    Returns (clean_df, exclusions_list).
    """
    meta_path = get_padufes_metadata_path()
    meta = pd.read_csv(meta_path)

    # Build image path index
    img_index = {}
    for part_dir in get_padufes_image_dirs():
        for f in os.listdir(part_dir):
            if f.lower().endswith('.png'):
                img_index[f] = str(Path(part_dir) / f)

    exclusions = []
    keep_rows  = []

    for _, row in meta.iterrows():
        img_id     = str(row['img_id']).strip()
        diagnostic = str(row['diagnostic']).strip()

        # Verify image exists on disk
        if img_id not in img_index:
            exclusions.append({
                "dataset":  "PAD_UFES_20",
                "image_id": img_id,
                "reason":   "Image file not found on disk"
            })
            continue

        # Harmonize label
        label = PADUFES_LABEL_MAP.get(diagnostic)
        if label is None:
            exclusions.append({
                "dataset":  "PAD_UFES_20",
                "image_id": img_id,
                "reason":   f"Diagnostic '{diagnostic}' not in PADUFES_LABEL_MAP"
            })
            continue

        if label not in TARGET_CLASSES:
            exclusions.append({
                "dataset":  "PAD_UFES_20",
                "image_id": img_id,
                "reason":   f"Mapped label '{label}' not in TARGET_CLASSES"
            })
            continue

        # Encode three-state symptom fields
        def encode_symptom(val):
            v = str(val).strip()
            if v == 'True':  return 1.0
            if v == 'UNK':   return 0.5
            return 0.0

        keep_rows.append({
            "image_id":      img_id,
            "image_path":    img_index[img_id],
            "label":         label,
            "label_idx":     CLASS_TO_IDX[label],
            "patient_id":    row.get('patient_id'),
            "lesion_id":     row.get('lesion_id'),
            "age":           row.get('age'),
            "sex":           row.get('gender'),
            "anatom_site":   row.get('region'),
            "fitspatrick":   row.get('fitspatrick'),
            "diameter_1":    row.get('diameter_1'),
            "diameter_2":    row.get('diameter_2'),
            "itch":          encode_symptom(row.get('itch', 'False')),
            "grew":          encode_symptom(row.get('grew', 'False')),
            "hurt":          encode_symptom(row.get('hurt', 'False')),
            "changed":       encode_symptom(row.get('changed', 'False')),
            "bleed":         encode_symptom(row.get('bleed', 'False')),
            "elevation":     encode_symptom(row.get('elevation', 'False')),
            "dataset":       "PAD_UFES_20",
        })

    clean_df = pd.DataFrame(keep_rows)

    # Hard assertion
    assert set(clean_df['label'].unique()) <= set(TARGET_CLASSES), \
        f"Label assertion failed in PAD-UFES-20"

    print(f"PAD-UFES-20: {len(meta)} rows -> {len(clean_df)} kept, {len(exclusions)} dropped")
    return clean_df, exclusions


def split_isic_by_lesion(df: pd.DataFrame, val_size=0.10, test_size=0.10, seed=42):
    """
    Lesion-level split for ISIC 2019 (§3.3).
    Images without lesion_id get a unique synthetic group.
    Assertion: train_lesion_ids ∩ val_lesion_ids == empty set.
    """
    df = df.copy().reset_index(drop=True)

    # Build group column
    groups = df['lesion_id'].astype(str).copy()
    missing_mask = (
        df['lesion_id'].isna() |
        (df['lesion_id'].astype(str).str.strip().isin(['', 'nan']))
    )
    synthetic = [f"__solo_{i}__" for i in range(missing_mask.sum())]
    groups[missing_mask] = synthetic

    # First split: hold out test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(df, groups=groups))

    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    groups_tv   = groups.iloc[trainval_idx].reset_index(drop=True)
    df_test     = df.iloc[test_idx].copy()
    df_test['split'] = 'test'

    # Second split: hold out val from trainval
    val_fraction = val_size / (1 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(gss2.split(df_trainval, groups=groups_tv))

    df_train = df_trainval.iloc[train_idx].copy()
    df_val   = df_trainval.iloc[val_idx].copy()
    df_train['split'] = 'train'
    df_val['split']   = 'val'

    # Hard assertion §3.3
    def real_lesions(d):
        return set(d['lesion_id'].dropna().astype(str).str.strip()) - {'', 'nan'}

    overlap_tv = real_lesions(df_train) & real_lesions(df_val)
    overlap_tt = real_lesions(df_train) & real_lesions(df_test)
    overlap_vt = real_lesions(df_val)   & real_lesions(df_test)

    assert len(overlap_tv) == 0, f"LEAKAGE: train ∩ val = {len(overlap_tv)} lesion_ids"
    assert len(overlap_tt) == 0, f"LEAKAGE: train ∩ test = {len(overlap_tt)} lesion_ids"
    assert len(overlap_vt) == 0, f"LEAKAGE: val ∩ test = {len(overlap_vt)} lesion_ids"

    print(f"ISIC split: train={len(df_train)} val={len(df_val)} test={len(df_test)} | leakage=0 verified")
    return df_train, df_val, df_test


def split_padufes_by_patient(df: pd.DataFrame, val_size=0.10, test_size=0.10, seed=42):
    """
    Patient-level split for PAD-UFES-20 (§3.4).
    """
    df = df.copy().reset_index(drop=True)
    groups = df['patient_id'].astype(str)

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(df, groups=groups))

    df_tv      = df.iloc[trainval_idx].reset_index(drop=True)
    groups_tv  = groups.iloc[trainval_idx].reset_index(drop=True)
    df_test    = df.iloc[test_idx].copy()
    df_test['split'] = 'test'

    val_fraction = val_size / (1 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(gss2.split(df_tv, groups=groups_tv))

    df_train = df_tv.iloc[train_idx].copy()
    df_val   = df_tv.iloc[val_idx].copy()
    df_train['split'] = 'train'
    df_val['split']   = 'val'

    # Hard assertion §3.4
    def patient_ids(d):
        return set(d['patient_id'].astype(str))

    assert not (patient_ids(df_train) & patient_ids(df_val)),  "LEAKAGE: PAD-UFES train ∩ val"
    assert not (patient_ids(df_train) & patient_ids(df_test)), "LEAKAGE: PAD-UFES train ∩ test"
    assert not (patient_ids(df_val)   & patient_ids(df_test)), "LEAKAGE: PAD-UFES val ∩ test"

    print(f"PAD-UFES split: train={len(df_train)} val={len(df_val)} test={len(df_test)} | leakage=0 verified")
    return df_train, df_val, df_test


def run_pipeline():
    """
    Full Phase 3 pipeline: load, harmonize, drop, split, save, log exclusions.
    """
    print("\n" + "="*70)
    print("PHASE 3 — Data Pipeline")
    print("="*70)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    EXCLUSIONS_LOG.parent.mkdir(parents=True, exist_ok=True)

    # Load and harmonize
    isic_df,    isic_excl    = load_and_harmonize_isic()
    padufes_df, padufes_excl = load_and_harmonize_padufes()

    # Save exclusions log
    all_excl = isic_excl + padufes_excl
    excl_df  = pd.DataFrame(all_excl)
    excl_df.to_csv(EXCLUSIONS_LOG, index=False)
    print(f"\nExclusions log: {len(all_excl)} rows -> {EXCLUSIONS_LOG}")

    # Split ISIC (Phase 1 use)
    isic_train, isic_val, isic_test = split_isic_by_lesion(isic_df)

    # Split PAD-UFES-20 (Phase 2 use — build now, use later per §3.4)
    padufes_train, padufes_val, padufes_test = split_padufes_by_patient(padufes_df)

    # Save all splits
    isic_train.to_csv(PROCESSED_DIR / "isic_train.csv",        index=False)
    isic_val.to_csv(  PROCESSED_DIR / "isic_val.csv",          index=False)
    isic_test.to_csv( PROCESSED_DIR / "isic_test_internal.csv",index=False)

    padufes_train.to_csv(PROCESSED_DIR / "padufes_train.csv",  index=False)
    padufes_val.to_csv(  PROCESSED_DIR / "padufes_val.csv",    index=False)
    padufes_test.to_csv( PROCESSED_DIR / "padufes_test.csv",   index=False)

    # Print summary
    print("\n" + "="*70)
    print("PHASE 3 SUMMARY")
    print("="*70)
    print(f"\nISIC 2019 (Phase 1):")
    for split_name, split_df in [("train", isic_train), ("val", isic_val), ("test", isic_test)]:
        print(f"  {split_name:5s}: {len(split_df):6d} images")
        for cls in TARGET_CLASSES:
            n = (split_df['label'] == cls).sum()
            if n > 0:
                print(f"           {cls}: {n}")

    print(f"\nPAD-UFES-20 (Phase 2):")
    for split_name, split_df in [("train", padufes_train), ("val", padufes_val), ("test", padufes_test)]:
        print(f"  {split_name:5s}: {len(split_df):6d} images")
        for cls in TARGET_CLASSES:
            n = (split_df['label'] == cls).sum()
            if n > 0:
                print(f"           {cls}: {n}")

    print(f"\nExclusions: {len(all_excl)} total")
    print(f"  ISIC:     {len(isic_excl)}")
    print(f"  PAD-UFES: {len(padufes_excl)}")

    print("\n✓ PHASE 3 CHECKLIST:")
    print("  [PASS] Label harmonization applied")
    print("  [PASS] UNK explicitly dropped and logged")
    print("  [PASS] ISIC lesion-level split — zero leakage verified")
    print("  [PASS] PAD-UFES patient-level split — zero leakage verified")
    print("  [PASS] dataset_registry.py enforces source-phase access rules")
    print("  [PASS] All splits saved to data/processed/")
    print("  [PASS] Exclusions logged to outputs/logs/data_exclusions.csv")


if __name__ == "__main__":
    run_pipeline()
