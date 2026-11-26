"""
Phase 6 §6.3 — Clinical feature extraction and encoding for PAD-UFES-20.
Handles missing values with median/mode imputation + missingness indicator flags.
"""

import numpy as np
import pandas as pd
import torch
from pathlib import Path

SITE_MAP = {
    'FACE': 0, 'FOREARM': 1, 'CHEST': 2, 'BACK': 3, 'ARM': 4,
    'NOSE': 5, 'HAND': 6, 'NECK': 7, 'THIGH': 8, 'EAR': 9,
    'SCALP': 10, 'FOOT': 11, 'LIP': 12, 'ABDOMEN': 13,
}
SEX_MAP = {'FEMALE': 0.0, 'MALE': 1.0}


class ClinicalFeatureExtractor:
    """
    Extracts and normalizes 14-dimensional clinical feature vector from PAD-UFES metadata.
    Features:
      0:  age (normalized)
      1:  sex (binary, 0=female 1=male)
      2:  anatom_site (normalized ordinal)
      3:  fitspatrick (normalized, 0 if missing)
      4:  fitspatrick_missing (missingness flag)
      5:  diameter_1 (log-normalized, 0 if missing)
      6:  diameter_2 (log-normalized, 0 if missing)
      7:  diameter_missing (missingness flag)
      8:  itch      (0/0.5/1 three-state)
      9:  grew      (0/0.5/1 three-state)
      10: hurt      (0/0.5/1 three-state)
      11: changed   (0/0.5/1 three-state)
      12: bleed     (0/0.5/1 three-state)
      13: elevation (0/0.5/1 three-state)
    """

    FEATURE_DIM = 14

    def __init__(self, train_csv: str):
        """Compute imputation statistics from training set."""
        df = pd.read_csv(train_csv)
        self.age_mean  = float(df['age'].dropna().mean())
        self.age_std   = float(df['age'].dropna().std())
        self.fitz_mode = float(df['fitspatrick'].dropna().mode().iloc[0])
        self.d1_mean   = float(np.log(df['diameter_1'].dropna() + 1).mean())
        self.d2_mean   = float(np.log(df['diameter_2'].dropna() + 1).mean())
        print(f"ClinicalFeatureExtractor fitted: age_mean={self.age_mean:.1f}, fitz_mode={self.fitz_mode}")

    def encode_row(self, row: pd.Series) -> np.ndarray:
        """Encode a single metadata row to a 14-d feature vector."""
        feats = np.zeros(self.FEATURE_DIM, dtype=np.float32)

        # Age
        age = row.get('age')
        if pd.notna(age):
            feats[0] = (float(age) - self.age_mean) / max(self.age_std, 1e-6)
        else:
            feats[0] = 0.0  # imputed to mean

        # Sex
        sex = str(row.get('sex', '')).upper().strip()
        feats[1] = SEX_MAP.get(sex, 0.5)  # 0.5 = unknown

        # Anatomical site
        site = str(row.get('anatom_site', '')).upper().strip()
        feats[2] = SITE_MAP.get(site, 0) / len(SITE_MAP)

        # Fitzpatrick + missingness flag
        fitz = row.get('fitspatrick')
        if pd.notna(fitz):
            feats[3] = (float(fitz) - 1.0) / 5.0   # scale [1-6] to [0-1]
            feats[4] = 0.0                            # not missing
        else:
            feats[3] = (self.fitz_mode - 1.0) / 5.0  # imputed
            feats[4] = 1.0                             # missing flag

        # Diameter + missingness flag
        d1 = row.get('diameter_1')
        d2 = row.get('diameter_2')
        if pd.notna(d1) and pd.notna(d2):
            feats[5] = np.log(float(d1) + 1) / 4.0
            feats[6] = np.log(float(d2) + 1) / 4.0
            feats[7] = 0.0
        else:
            feats[5] = self.d1_mean / 4.0
            feats[6] = self.d2_mean / 4.0
            feats[7] = 1.0  # missing flag

        # Symptoms (three-state)
        # PAD-UFES-20 stores these as float 1.0/0.0/0.5 OR string 'True'/'False'/'UNK'
        # depending on how the CSV was loaded. Handle both.
        symptoms = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']
        for i, sym in enumerate(symptoms):
            raw = row.get(sym, 0.0)
            # Try numeric first (PAD-UFES CSV stores 1.0/0.0/0.5)
            try:
                fval = float(raw)
                if fval == 1.0:
                    feats[8 + i] = 1.0
                elif fval == 0.5:
                    feats[8 + i] = 0.5
                else:
                    feats[8 + i] = 0.0
            except (ValueError, TypeError):
                # Fall back to string comparison
                val = str(raw).strip()
                if val in ('True', '1', 'yes'):
                    feats[8 + i] = 1.0
                elif val in ('UNK', '0.5'):
                    feats[8 + i] = 0.5
                else:
                    feats[8 + i] = 0.0

        return feats

    def encode_batch(self, rows: list[pd.Series]) -> torch.Tensor:
        """Encode a list of rows to (N, 14) tensor."""
        arr = np.stack([self.encode_row(r) for r in rows])
        return torch.from_numpy(arr)
