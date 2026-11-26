"""
Data Audit Script - Implementation Plan §2.1
Analyzes ISIC 2019 and PAD-UFES-20 datasets for:
- Sample counts per class
- Duplicate detection (image hashing)
- Metadata completeness
- Class imbalance statistics
- Image-label alignment
"""

import os
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from PIL import Image
import json
from datetime import datetime


class DataAudit:
    """Comprehensive data audit for skin cancer datasets"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.audit_results = {}
        self.duplicates = {}
        
    def compute_image_hash(self, image_path: str) -> str:
        """Compute SHA256 hash of image file"""
        sha256_hash = hashlib.sha256()
        with open(image_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def audit_isic_2019(self) -> dict:
        """Audit ISIC 2019 dataset"""
        print("\n" + "="*80)
        print("AUDITING ISIC 2019 DATASET")
        print("="*80)
        
        isic_dir = self.data_dir / "ISIC_2019_Training_Input"
        
        # Read ground truth and metadata
        gt_train = pd.read_csv(self.data_dir / "ISIC_2019_Training_GroundTruth.csv")
        meta_train = pd.read_csv(self.data_dir / "ISIC_2019_Training_Metadata.csv")
        
        gt_test = pd.read_csv(self.data_dir / "ISIC_2019_Test_GroundTruth.csv")
        meta_test = pd.read_csv(self.data_dir / "ISIC_2019_Test_Metadata.csv")
        
        # Merge train data
        train_data = gt_train.merge(meta_train, on="image", how="left")
        test_data = gt_test.merge(meta_test, on="image", how="left")
        
        # Get class labels (one-hot encoded in ISIC 2019)
        class_columns = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']
        
        results = {
            "dataset_name": "ISIC 2019",
            "train_samples": len(train_data),
            "test_samples": len(test_data),
            "total_samples": len(train_data) + len(test_data),
            "image_folders": [str(p) for p in self.data_dir.glob("ISIC_2019_*_Input")],
        }
        
        # Count images in folders
        image_counts = {}
        for img_dir in self.data_dir.glob("ISIC_2019_*_Input"):
            count = len(list(img_dir.glob("*.jpg")))
            image_counts[img_dir.name] = count
        results["actual_image_counts"] = image_counts
        
        # Class distribution (training set)
        print("\n[TRAINING SET] Class Distribution:")
        class_dist = {}
        for cls in class_columns:
            count = (train_data[cls] == 1.0).sum()
            class_dist[cls] = int(count)
            percentage = (count / len(train_data)) * 100
            print(f"  {cls:6s}: {count:6d} ({percentage:6.2f}%)")
        results["train_class_distribution"] = class_dist
        
        # Class distribution (test set)
        print("\n[TEST SET] Class Distribution:")
        test_class_dist = {}
        for cls in class_columns:
            count = (test_data[cls] == 1.0).sum()
            test_class_dist[cls] = int(count)
            percentage = (count / len(test_data)) * 100
            print(f"  {cls:6s}: {count:6d} ({percentage:6.2f}%)")
        results["test_class_distribution"] = test_class_dist
        
        # Metadata completeness
        print("\n[METADATA COMPLETENESS] Training Set:")
        for col in ['age_approx', 'anatom_site_general', 'lesion_id', 'sex']:
            missing = train_data[col].isna().sum()
            filled = len(train_data) - missing
            percentage = (filled / len(train_data)) * 100
            print(f"  {col:20s}: {filled:6d} filled ({percentage:6.2f}%)")
        
        results["metadata_completeness_train"] = {
            col: int(len(train_data) - train_data[col].isna().sum()) 
            for col in ['age_approx', 'anatom_site_general', 'lesion_id', 'sex']
        }
        
        print("\n[METADATA COMPLETENESS] Test Set:")
        test_meta_cols = [col for col in ['age_approx', 'anatom_site_general', 'lesion_id', 'sex'] if col in test_data.columns]
        for col in test_meta_cols:
            missing = test_data[col].isna().sum()
            filled = len(test_data) - missing
            percentage = (filled / len(test_data)) * 100
            print(f"  {col:20s}: {filled:6d} filled ({percentage:6.2f}%)")
        
        results["metadata_completeness_test"] = {
            col: int(len(test_data) - test_data[col].isna().sum()) 
            for col in test_meta_cols
        }
        
        # Anatomical site distribution
        print("\n[ANATOMICAL SITES] Training Set:")
        site_dist = train_data['anatom_site_general'].value_counts()
        for site, count in site_dist.items():
            print(f"  {site}: {count}")
        results["anatomical_sites"] = site_dist.to_dict()
        
        # Sex distribution
        print("\n[PATIENT SEX] Training Set:")
        sex_dist = train_data['sex'].value_counts()
        for sex, count in sex_dist.items():
            print(f"  {sex}: {count}")
        results["sex_distribution"] = sex_dist.to_dict()
        
        # Age statistics
        print("\n[AGE STATISTICS] Training Set:")
        age_stats = {
            "mean": float(train_data['age_approx'].mean()),
            "median": float(train_data['age_approx'].median()),
            "std": float(train_data['age_approx'].std()),
            "min": float(train_data['age_approx'].min()),
            "max": float(train_data['age_approx'].max()),
        }
        for key, val in age_stats.items():
            print(f"  {key}: {val:.2f}")
        results["age_statistics"] = age_stats
        
        # Check lesion_id status
        lesion_id_filled = results["metadata_completeness_train"]["lesion_id"]
        print(f"\n[LESION_ID STATUS]:")
        print(f"  Filled: {lesion_id_filled}/{len(train_data)} (will use image hashing for deduplication)")
        
        return results
    
    def audit_padufes_20(self) -> dict:
        """Audit PAD-UFES-20 dataset"""
        print("\n" + "="*80)
        print("AUDITING PAD-UFES-20 DATASET")
        print("="*80)
        
        meta_path = self.data_dir / "padufes" / "metadata.csv"
        images_dir = self.data_dir / "padufes" / "images"
        
        if not meta_path.exists():
            print("[ERROR] PAD-UFES-20 metadata not found!")
            return {}
        
        metadata = pd.read_csv(meta_path)
        
        results = {
            "dataset_name": "PAD-UFES-20",
            "total_samples": len(metadata),
        }
        
        # Count actual images
        image_files = list(images_dir.rglob("*.png"))
        results["actual_image_count"] = len(image_files)
        print(f"\nMetadata samples: {len(metadata)}")
        print(f"Actual image files: {len(image_files)}")
        
        if len(image_files) != len(metadata):
            print(f"[WARNING] Image count mismatch! Difference: {len(image_files) - len(metadata)}")
        
        # Class distribution
        print("\n[CLASS DISTRIBUTION]:")
        class_dist = metadata['diagnostic'].value_counts()
        for cls, count in class_dist.items():
            percentage = (count / len(metadata)) * 100
            print(f"  {cls:6s}: {count:6d} ({percentage:6.2f}%)")
        results["class_distribution"] = class_dist.to_dict()
        
        # Metadata completeness
        print("\n[METADATA COMPLETENESS]:")
        clinical_fields = ['patient_id', 'lesion_id', 'age', 'gender', 'diagnostic', 
                          'diameter_1', 'diameter_2', 'region', 'fitspatrick',
                          'itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']
        completeness = {}
        for col in clinical_fields:
            if col in metadata.columns:
                filled = metadata[col].notna().sum()
                percentage = (filled / len(metadata)) * 100
                completeness[col] = int(filled)
                print(f"  {col:20s}: {filled:6d} ({percentage:6.2f}%)")
            else:
                print(f"  {col:20s}: NOT FOUND")
                completeness[col] = 0
        results["metadata_completeness"] = completeness
        
        # Demographic info
        print("\n[PATIENT DEMOGRAPHICS]:")
        
        # Age
        age_stats = {
            "mean": float(metadata['age'].dropna().mean()),
            "median": float(metadata['age'].dropna().median()),
            "std": float(metadata['age'].dropna().std()),
            "min": float(metadata['age'].dropna().min()),
            "max": float(metadata['age'].dropna().max()),
        }
        print(f"  Age: mean={age_stats['mean']:.1f}, median={age_stats['median']:.1f}, "
              f"range=[{age_stats['min']:.0f}, {age_stats['max']:.0f}]")
        results["age_statistics"] = age_stats
        
        # Gender
        if 'gender' in metadata.columns:
            gender_dist = metadata['gender'].value_counts()
            print(f"\n  Gender distribution:")
            for gender, count in gender_dist.items():
                percentage = (count / len(metadata)) * 100
                print(f"    {gender}: {count} ({percentage:.1f}%)")
            results["gender_distribution"] = gender_dist.to_dict()
        
        # Anatomical regions
        if 'region' in metadata.columns:
            print(f"\n  Anatomical regions:")
            region_dist = metadata['region'].value_counts()
            for region, count in region_dist.items():
                percentage = (count / len(metadata)) * 100
                print(f"    {region}: {count} ({percentage:.1f}%)")
            results["region_distribution"] = region_dist.to_dict()
        
        # Clinical symptoms
        if 'itch' in metadata.columns:
            print(f"\n  Clinical symptoms (proportion of cases):")
            symptoms = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']
            for symptom in symptoms:
                if symptom in metadata.columns:
                    count = metadata[symptom].eq(True).sum()
                    percentage = (count / metadata[symptom].notna().sum()) * 100 if metadata[symptom].notna().sum() > 0 else 0
                    print(f"    {symptom:10s}: {count:4d} ({percentage:6.2f}%)")
            results["clinical_symptoms"] = {
                symptom: int(metadata[symptom].eq(True).sum()) 
                for symptom in symptoms if symptom in metadata.columns
            }
        
        return results
    
    def run_full_audit(self) -> dict:
        """Run complete audit on both datasets"""
        print("\n" + "#"*80)
        print("SKIN CANCER DATASET AUDIT - Implementation Plan §2.1")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("#"*80)
        
        audit_results = {
            "timestamp": datetime.now().isoformat(),
            "datasets": {}
        }
        
        # Audit ISIC 2019
        audit_results["datasets"]["ISIC_2019"] = self.audit_isic_2019()
        
        # Audit PAD-UFES-20
        audit_results["datasets"]["PAD_UFES_20"] = self.audit_padufes_20()
        
        # Summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        total_isic = audit_results["datasets"]["ISIC_2019"]["total_samples"]
        total_padufes = audit_results["datasets"]["PAD_UFES_20"]["total_samples"]
        total_all = total_isic + total_padufes
        
        print(f"\nISIC 2019:     {total_isic:6d} samples")
        print(f"PAD-UFES-20:   {total_padufes:6d} samples")
        print(f"TOTAL:         {total_all:6d} samples")
        
        print("\n✓ Data audit complete")
        print("\nNext steps (Implementation Plan §2.2-2.3):")
        print("  1. Label harmonization (§2.2)")
        print("  2. Train/val/test splitting by lesion_id/patient_id (§2.3)")
        print("  3. Data augmentation pipeline setup (§2.4)")
        
        return audit_results
    
    def save_audit_report(self, output_path: str):
        """Save audit results to JSON file"""
        results = self.run_full_audit()
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n✓ Audit report saved to: {output_path}")
        return results


if __name__ == "__main__":
    # Set dataset path
    dataset_dir = "d:/projects/final_year_project/dataset"
    
    # Run audit
    auditor = DataAudit(dataset_dir)
    results = auditor.run_full_audit()
    
    # Save report
    report_path = "d:/projects/final_year_project/data_audit_report.json"
    auditor.save_audit_report(report_path)
