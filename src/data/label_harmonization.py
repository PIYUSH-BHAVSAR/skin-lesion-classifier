"""
Label Harmonization Script - Implementation Plan §2.2
Harmonizes labels between ISIC 2019 and PAD-UFES-20 datasets.

Label Mapping:
- ISIC 2019 classes (9): MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK
- PAD-UFES-20 classes: BCC, ACK, NEV, SEK, SCC, MEL

Harmonization Strategy:
- Direct match: MEL→MEL, NV→NEV, BCC→BCC, SCC→SCC
- Map SEK→BKL (seborrheic keratosis equivalent)
- Map ACK→AK (actinic keratosis - PAD uses "ACK" instead of "AK")
- Drop classes not in ISIC 2019: None (all PAD-UFES classes have mappings)
- Handle UNK class: Only in ISIC 2019, PAD-UFES has no unknowns
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, Tuple, List


class LabelHarmonizer:
    """Harmonizes labels across ISIC 2019 and PAD-UFES-20 datasets"""
    
    # Define label mapping from PAD-UFES-20 to ISIC 2019 standardized labels
    PADUFES_TO_ISIC_MAPPING = {
        'NEV': 'NV',        # Nevus (same lesion type, different naming)
        'BCC': 'BCC',       # Basal Cell Carcinoma (same)
        'SCC': 'SCC',       # Squamous Cell Carcinoma (same)
        'MEL': 'MEL',       # Melanoma (same)
        'ACK': 'AK',        # Actinic Keratosis (PAD uses ACK, ISIC uses AK)
        'SEK': 'BKL',       # Seborrheic Keratosis -> Benign Keratosis-like (closest match)
    }
    
    # Standardized class names (ISIC 2019 format)
    ISIC_CLASSES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
    
    # Classes used in this project (subset excluding UNK, DF, VASC)
    PROJECT_CLASSES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'SCC']
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.harmonization_report = {
            "timestamp": pd.Timestamp.now().isoformat(),
            "mappings_applied": {},
            "class_distribution_before": {},
            "class_distribution_after": {},
            "data_samples": {}
        }
    
    def harmonize_isic_2019(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and harmonize ISIC 2019 dataset.
        Already in ISIC format, just validate and restructure.
        """
        print("\n" + "="*80)
        print("HARMONIZING ISIC 2019 DATASET")
        print("="*80)
        
        # Load data
        gt_train = pd.read_csv(self.data_dir / "ISIC_2019_Training_GroundTruth.csv")
        meta_train = pd.read_csv(self.data_dir / "ISIC_2019_Training_Metadata.csv")
        
        gt_test = pd.read_csv(self.data_dir / "ISIC_2019_Test_GroundTruth.csv")
        meta_test = pd.read_csv(self.data_dir / "ISIC_2019_Test_Metadata.csv")
        
        # Merge training data
        train_data = gt_train.merge(meta_train, on="image", how="left")
        test_data = gt_test.merge(meta_test, on="image", how="left")
        
        # Get one-hot encoded columns
        class_columns = self.ISIC_CLASSES
        
        # Convert one-hot to single label
        train_labels = train_data[class_columns].idxmax(axis=1)
        test_labels = test_data[class_columns].idxmax(axis=1)
        
        # Create harmonized dataframes
        train_harmonized = pd.DataFrame({
            'image_id': train_data['image'],
            'label': train_labels,
            'age': train_data['age_approx'],
            'sex': train_data['sex'],
            'anatom_site': train_data['anatom_site_general'],
            'lesion_id': train_data['lesion_id'] if 'lesion_id' in train_data.columns else None,
            'dataset': 'ISIC_2019',
            'split': 'train'
        })
        
        # Handle test set which may not have lesion_id
        test_harmonized = pd.DataFrame({
            'image_id': test_data['image'],
            'label': test_labels,
            'age': test_data['age_approx'],
            'sex': test_data['sex'],
            'anatom_site': test_data['anatom_site_general'],
            'lesion_id': test_data['lesion_id'] if 'lesion_id' in test_data.columns else None,
            'dataset': 'ISIC_2019',
            'split': 'test'
        })
        
        # Log distribution
        print("\n[ISIC 2019 - TRAINING SET] Label Distribution (Before Harmonization):")
        train_dist = train_labels.value_counts()
        for label in self.ISIC_CLASSES:
            count = train_dist.get(label, 0)
            percentage = (count / len(train_labels)) * 100
            print(f"  {label:6s}: {count:6d} ({percentage:6.2f}%)")
        
        self.harmonization_report["class_distribution_before"]["ISIC_2019_train"] = train_dist.to_dict()
        
        print("\n[ISIC 2019 - TEST SET] Label Distribution (Before Harmonization):")
        test_dist = test_labels.value_counts()
        for label in self.ISIC_CLASSES:
            count = test_dist.get(label, 0)
            percentage = (count / len(test_labels)) * 100
            print(f"  {label:6s}: {count:6d} ({percentage:6.2f}%)")
        
        self.harmonization_report["class_distribution_before"]["ISIC_2019_test"] = test_dist.to_dict()
        
        print(f"\n✓ ISIC 2019 harmonized: {len(train_harmonized)} train + {len(test_harmonized)} test samples")
        
        return train_harmonized, test_harmonized
    
    def harmonize_padufes_20(self) -> pd.DataFrame:
        """
        Load and harmonize PAD-UFES-20 dataset.
        Maps PAD-UFES classes to ISIC 2019 standard format.
        """
        print("\n" + "="*80)
        print("HARMONIZING PAD-UFES-20 DATASET")
        print("="*80)
        
        # Load metadata
        metadata = pd.read_csv(self.data_dir / "padufes" / "metadata.csv")
        
        print("\n[PAD-UFES-20] Original Label Distribution:")
        original_dist = metadata['diagnostic'].value_counts()
        for label, count in original_dist.items():
            percentage = (count / len(metadata)) * 100
            print(f"  {label:6s}: {count:6d} ({percentage:6.2f}%)")
        
        self.harmonization_report["class_distribution_before"]["PAD_UFES_20"] = original_dist.to_dict()
        
        # Apply label mapping
        metadata['label_harmonized'] = metadata['diagnostic'].map(self.PADUFES_TO_ISIC_MAPPING)
        
        # Check for unmapped labels
        unmapped = metadata[metadata['label_harmonized'].isna()]
        if len(unmapped) > 0:
            print(f"\n[WARNING] {len(unmapped)} samples with unmapped labels:")
            print(unmapped['diagnostic'].unique())
        else:
            print("\n✓ All labels successfully mapped")
        
        # Log mapping
        print("\n[LABEL MAPPING] PAD-UFES-20 → ISIC 2019 Standard:")
        for padufes_label, isic_label in self.PADUFES_TO_ISIC_MAPPING.items():
            count = (metadata['diagnostic'] == padufes_label).sum()
            print(f"  {padufes_label:6s} → {isic_label:6s}: {count:6d} samples")
        
        self.harmonization_report["mappings_applied"] = self.PADUFES_TO_ISIC_MAPPING
        
        # Create harmonized dataframe
        padufes_harmonized = pd.DataFrame({
            'image_id': metadata['img_id'],
            'label': metadata['label_harmonized'],
            'age': metadata['age'],
            'sex': metadata['gender'],
            'anatom_site': metadata['region'],
            'lesion_id': metadata['lesion_id'],
            'patient_id': metadata['patient_id'],
            'diameter_1': metadata['diameter_1'],
            'diameter_2': metadata['diameter_2'],
            'fitspatrick': metadata['fitspatrick'],
            'itch': metadata['itch'],
            'grew': metadata['grew'],
            'hurt': metadata['hurt'],
            'changed': metadata['changed'],
            'bleed': metadata['bleed'],
            'elevation': metadata['elevation'],
            'dataset': 'PAD_UFES_20',
        })
        
        print("\n[PAD-UFES-20 - AFTER HARMONIZATION] Label Distribution:")
        harmonized_dist = padufes_harmonized['label'].value_counts()
        for label in sorted(harmonized_dist.index):
            count = harmonized_dist[label]
            percentage = (count / len(padufes_harmonized)) * 100
            print(f"  {label:6s}: {count:6d} ({percentage:6.2f}%)")
        
        self.harmonization_report["class_distribution_after"]["PAD_UFES_20"] = harmonized_dist.to_dict()
        
        print(f"\n✓ PAD-UFES-20 harmonized: {len(padufes_harmonized)} samples")
        
        return padufes_harmonized
    
    def validate_harmonization(self, isic_train: pd.DataFrame, isic_test: pd.DataFrame, 
                               padufes: pd.DataFrame):
        """Validate harmonization results"""
        print("\n" + "="*80)
        print("VALIDATION")
        print("="*80)
        
        all_data = pd.concat([isic_train, isic_test, padufes], ignore_index=True)
        
        # Check label consistency
        print("\n[HARMONIZED DATASET] Combined Label Distribution:")
        final_dist = all_data['label'].value_counts()
        for label in sorted(final_dist.index):
            count = final_dist[label]
            percentage = (count / len(all_data)) * 100
            print(f"  {label:6s}: {count:6d} ({percentage:6.2f}%)")
        
        self.harmonization_report["class_distribution_after"]["combined"] = final_dist.to_dict()
        
        # Check for invalid labels
        print("\n[LABEL VALIDATION]:")
        invalid_labels = all_data[~all_data['label'].isin(self.ISIC_CLASSES)]['label'].unique()
        if len(invalid_labels) > 0:
            print(f"  ✗ Found invalid labels: {invalid_labels}")
        else:
            print(f"  ✓ All labels are valid ISIC classes")
        
        # Check for missing values in key fields
        print("\n[COMPLETENESS CHECK]:")
        for col in ['image_id', 'label', 'dataset']:
            missing = all_data[col].isna().sum()
            if missing > 0:
                print(f"  ✗ {col}: {missing} missing values")
            else:
                print(f"  ✓ {col}: complete")
        
        # Summary statistics
        print("\n[SUMMARY STATISTICS]:")
        print(f"  Total samples: {len(all_data)}")
        print(f"  ISIC 2019: {len(isic_train) + len(isic_test)} samples")
        print(f"  PAD-UFES-20: {len(padufes)} samples")
        print(f"  Unique classes: {all_data['label'].nunique()}")
        print(f"  Datasets: {all_data['dataset'].unique().tolist()}")
        
        return all_data
    
    def run_harmonization(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run complete label harmonization"""
        print("\n" + "#"*80)
        print("LABEL HARMONIZATION - Implementation Plan §2.2")
        print("#"*80)
        
        # Harmonize both datasets
        isic_train, isic_test = self.harmonize_isic_2019()
        padufes = self.harmonize_padufes_20()
        
        # Validate
        combined = self.validate_harmonization(isic_train, isic_test, padufes)
        
        print("\n✓ Label harmonization complete")
        print("\nNext steps (Implementation Plan §2.3):")
        print("  Train/val/test splitting by lesion_id/patient_id (§2.3)")
        
        return isic_train, isic_test, padufes, combined
    
    def save_harmonized_data(self, isic_train: pd.DataFrame, isic_test: pd.DataFrame, 
                            padufes: pd.DataFrame, output_dir: str):
        """Save harmonized data to CSV files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save individual datasets
        isic_train.to_csv(output_path / "ISIC_2019_train_harmonized.csv", index=False)
        isic_test.to_csv(output_path / "ISIC_2019_test_harmonized.csv", index=False)
        padufes.to_csv(output_path / "PAD_UFES_20_harmonized.csv", index=False)
        
        # Save combined
        combined = pd.concat([isic_train, isic_test, padufes], ignore_index=True)
        combined.to_csv(output_path / "all_datasets_harmonized.csv", index=False)
        
        # Save report
        with open(output_path / "harmonization_report.json", 'w') as f:
            json.dump(self.harmonization_report, f, indent=2, default=str)
        
        print(f"\n✓ Harmonized data saved to: {output_path}")
        print(f"  - ISIC_2019_train_harmonized.csv")
        print(f"  - ISIC_2019_test_harmonized.csv")
        print(f"  - PAD_UFES_20_harmonized.csv")
        print(f"  - all_datasets_harmonized.csv")
        print(f"  - harmonization_report.json")


if __name__ == "__main__":
    # Set dataset path
    dataset_dir = "d:/projects/final_year_project/dataset"
    output_dir = "d:/projects/final_year_project/data/processed"
    
    # Run harmonization
    harmonizer = LabelHarmonizer(dataset_dir)
    isic_train, isic_test, padufes, combined = harmonizer.run_harmonization()
    
    # Save results
    harmonizer.save_harmonized_data(isic_train, isic_test, padufes, output_dir)
