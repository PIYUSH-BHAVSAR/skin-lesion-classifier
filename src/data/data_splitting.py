"""
Data Splitting Script - Implementation Plan §2.3
Creates train/validation/test splits stratified by lesion_id (ISIC 2019) and patient_id (PAD-UFES-20).

Fix applied (run_002):
- ISIC 2019 now splits by lesion_id using GroupShuffleSplit to prevent
  the same lesion appearing in both train and val (was causing 59.9% val leakage).
- Images with no lesion_id are treated as their own group (safe to split by image).

Strategy:
- ISIC 2019:
    - Group all images by lesion_id first
    - GroupShuffleSplit: 80% lesion-groups → train, 20% lesion-groups → val
    - ISIC official test set held out completely (already separate)
- PAD-UFES-20:
    - Split by patient_id (unchanged - was already correct)
    - 60% train / 20% val / 20% test

Final splits:
    - Train: ~80% ISIC train + 60% PAD-UFES
    - Val:   ~20% ISIC train + 20% PAD-UFES  (zero lesion overlap with train)
    - Test:  ISIC official test set + 20% PAD-UFES (completely held out)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import json
from typing import Tuple
from datetime import datetime


class DataSplitter:
    """Creates train/val/test splits with proper patient/lesion stratification"""

    def __init__(self, data_dir: str, harmonized_data_dir: str):
        self.data_dir = Path(data_dir)
        self.harmonized_data_dir = Path(harmonized_data_dir)
        self.split_report = {
            "timestamp": datetime.now().isoformat(),
            "version": "run_002_clean_split",
            "strategy": "GroupShuffleSplit on lesion_id (ISIC) + patient_id (PAD-UFES)",
            "splits": {}
        }

    # ------------------------------------------------------------------
    # ISIC 2019
    # ------------------------------------------------------------------
    def split_isic_2019(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split ISIC 2019 using GroupShuffleSplit on lesion_id.
        Images without lesion_id get a unique synthetic group so they
        can be safely split at the image level.
        """
        print("\n" + "="*80)
        print("SPLITTING ISIC 2019 DATASET  (GroupShuffleSplit on lesion_id)")
        print("="*80)

        isic_train_full = pd.read_csv(
            self.harmonized_data_dir / "ISIC_2019_train_harmonized.csv"
        )
        isic_test = pd.read_csv(
            self.harmonized_data_dir / "ISIC_2019_test_harmonized.csv"
        )

        print(f"\nOriginal ISIC 2019 training pool: {len(isic_train_full)} images")
        print(f"Official test set (held out):     {len(isic_test)} images")

        # Build group column:
        # - Use lesion_id where available
        # - Assign unique synthetic ID to images without lesion_id
        groups = isic_train_full['lesion_id'].astype(str).copy()
        missing_mask = (
            isic_train_full['lesion_id'].isna() |
            (isic_train_full['lesion_id'].astype(str).str.strip() == '') |
            (isic_train_full['lesion_id'].astype(str) == 'nan')
        )
        # Each missing-lesion image gets a unique group so it stays atomic
        synthetic_ids = [f"__no_lesion_{i}__" for i in range(missing_mask.sum())]
        groups[missing_mask] = synthetic_ids

        print(f"\nGroup stats:")
        print(f"  Images with real lesion_id:      {(~missing_mask).sum()}")
        print(f"  Images with synthetic group id:  {missing_mask.sum()}")
        print(f"  Total unique groups:             {groups.nunique()}")

        # GroupShuffleSplit — 80% train / 20% val at the group level
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        train_idx, val_idx = next(gss.split(isic_train_full, groups=groups))

        isic_train_split = isic_train_full.iloc[train_idx].copy()
        isic_val_split   = isic_train_full.iloc[val_idx].copy()

        isic_train_split['split'] = 'train'
        isic_val_split['split']   = 'val'
        isic_test_split           = isic_test.copy()
        isic_test_split['split']  = 'test'

        # Verify zero leakage
        train_lesions = set(
            isic_train_split['lesion_id'].dropna().astype(str)
        ) - {'', 'nan'}
        val_lesions = set(
            isic_val_split['lesion_id'].dropna().astype(str)
        ) - {'', 'nan'}
        overlap = train_lesions & val_lesions
        print(f"\nLeakage check after fix:")
        print(f"  Train lesion groups: {len(train_lesions)}")
        print(f"  Val   lesion groups: {len(val_lesions)}")
        print(f"  Overlap:             {len(overlap)}  ← must be 0")
        assert len(overlap) == 0, "Lesion leakage still present!"

        print(f"\nISIC 2019 Final Splits:")
        print(f"  Train: {len(isic_train_split)}")
        print(f"  Val:   {len(isic_val_split)}")
        print(f"  Test:  {len(isic_test_split)}")

        self._log_split_stats(
            "ISIC_2019",
            isic_train_split, isic_val_split, isic_test_split
        )
        return isic_train_split, isic_val_split, isic_test_split

    # ------------------------------------------------------------------
    # PAD-UFES-20
    # ------------------------------------------------------------------
    def split_padufes_20(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split PAD-UFES-20 by patient_id (unchanged — was already correct).
        60% train / 20% val / 20% test.
        """
        print("\n" + "="*80)
        print("SPLITTING PAD-UFES-20 DATASET  (patient_id groups — unchanged)")
        print("="*80)

        padufes = pd.read_csv(
            self.harmonized_data_dir / "PAD_UFES_20_harmonized.csv"
        )
        print(f"\nTotal PAD-UFES-20 images: {len(padufes)}")

        unique_patients = padufes['patient_id'].unique()
        print(f"Unique patients: {len(unique_patients)}")

        # Patient-level label (most common diagnosis per patient)
        patient_labels = (
            padufes.groupby('patient_id')['label']
            .agg(lambda x: x.value_counts().index[0])
            .reset_index()
        )
        patient_labels.columns = ['patient_id', 'label']

        # First split: 80% (train+val) vs 20% test — stratified by label
        train_val_pts, test_pts = train_test_split(
            patient_labels,
            test_size=0.20,
            stratify=patient_labels['label'],
            random_state=42
        )

        # Second split: 75% train vs 25% val of remainder → 60% / 20%
        train_pts, val_pts = train_test_split(
            train_val_pts,
            test_size=0.25,
            stratify=train_val_pts['label'],
            random_state=42
        )

        train_ids = set(train_pts['patient_id'])
        val_ids   = set(val_pts['patient_id'])
        test_ids  = set(test_pts['patient_id'])

        padufes_train = padufes[padufes['patient_id'].isin(train_ids)].copy()
        padufes_val   = padufes[padufes['patient_id'].isin(val_ids)].copy()
        padufes_test  = padufes[padufes['patient_id'].isin(test_ids)].copy()

        padufes_train['split'] = 'train'
        padufes_val['split']   = 'val'
        padufes_test['split']  = 'test'

        # Verify zero leakage
        assert not (train_ids & val_ids),  "Patient leakage: train ∩ val"
        assert not (train_ids & test_ids), "Patient leakage: train ∩ test"
        assert not (val_ids   & test_ids), "Patient leakage: val ∩ test"

        print(f"\nPAD-UFES-20 Final Splits:")
        print(f"  Train: {len(padufes_train)} images ({len(train_ids)} patients)")
        print(f"  Val:   {len(padufes_val)} images ({len(val_ids)} patients)")
        print(f"  Test:  {len(padufes_test)} images ({len(test_ids)} patients)")
        print(f"  Patient leakage: 0 ✓")

        self._log_split_stats(
            "PAD_UFES_20",
            padufes_train, padufes_val, padufes_test
        )
        return padufes_train, padufes_val, padufes_test

    # ------------------------------------------------------------------
    # Combine + save
    # ------------------------------------------------------------------
    def combine_splits(
        self,
        isic_train, isic_val, isic_test,
        padufes_train, padufes_val, padufes_test
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

        print("\n" + "="*80)
        print("COMBINING SPLITS")
        print("="*80)

        combined_train = pd.concat([isic_train, padufes_train], ignore_index=True)
        combined_val   = pd.concat([isic_val,   padufes_val],   ignore_index=True)
        combined_test  = pd.concat([isic_test,  padufes_test],  ignore_index=True)

        print(f"\nFinal combined splits:")
        print(f"  Train: {len(combined_train):6d}  "
              f"(ISIC {len(isic_train)} + PAD-UFES {len(padufes_train)})")
        print(f"  Val:   {len(combined_val):6d}  "
              f"(ISIC {len(isic_val)} + PAD-UFES {len(padufes_val)})")
        print(f"  Test:  {len(combined_test):6d}  "
              f"(ISIC {len(isic_test)} + PAD-UFES {len(padufes_test)})")
        print(f"  Total: {len(combined_train)+len(combined_val)+len(combined_test):6d}")

        print(f"\n[COMBINED TRAIN] Class distribution:")
        self._print_dist(combined_train)

        print(f"\n[COMBINED VAL] Class distribution:")
        self._print_dist(combined_val)

        self._log_split_stats("combined", combined_train, combined_val, combined_test)
        return combined_train, combined_val, combined_test

    def save_splits(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        output_dir: str
    ):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        train.to_csv(output_path / "train_split.csv", index=False)
        val.to_csv(output_path   / "val_split.csv",   index=False)
        test.to_csv(output_path  / "test_split.csv",  index=False)
        pd.concat([train, val, test]).to_csv(
            output_path / "all_splits_metadata.csv", index=False
        )

        with open(output_path / "splitting_report.json", 'w') as f:
            json.dump(self.split_report, f, indent=2, default=str)

        total = len(train) + len(val) + len(test)
        print(f"\n✓ Splits saved to {output_path}")
        print(f"  train_split.csv  : {len(train):6d}  ({len(train)/total*100:.1f}%)")
        print(f"  val_split.csv    : {len(val):6d}  ({len(val)/total*100:.1f}%)")
        print(f"  test_split.csv   : {len(test):6d}  ({len(test)/total*100:.1f}%)")

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        print("\n" + "#"*80)
        print("DATA SPLITTING  v2  (clean lesion-group split) — §2.3")
        print("#"*80)

        isic_train, isic_val, isic_test       = self.split_isic_2019()
        padufes_train, padufes_val, padufes_test = self.split_padufes_20()
        train, val, test = self.combine_splits(
            isic_train, isic_val, isic_test,
            padufes_train, padufes_val, padufes_test
        )
        print("\n✓ Splitting complete — zero leakage verified")
        return train, val, test

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _print_dist(self, df: pd.DataFrame):
        for cls, cnt in df['label'].value_counts().items():
            print(f"  {cls:6s}: {cnt:6d} ({cnt/len(df)*100:5.1f}%)")

    def _log_split_stats(self, name, train, val, test):
        self.split_report["splits"][name] = {
            "train": len(train),
            "val":   len(val),
            "test":  len(test),
            "total": len(train) + len(val) + len(test),
            "train_class_dist": train['label'].value_counts().to_dict(),
            "val_class_dist":   val['label'].value_counts().to_dict(),
            "test_class_dist":  test['label'].value_counts().to_dict(),
        }


if __name__ == "__main__":
    dataset_dir       = "d:/projects/final_year_project/dataset"
    harmonized_dir    = "d:/projects/final_year_project/data/processed"
    output_dir        = "d:/projects/final_year_project/data/processed"

    splitter = DataSplitter(dataset_dir, harmonized_dir)
    train, val, test  = splitter.run()
    splitter.save_splits(train, val, test, output_dir)
