"""
Clinical data distribution analysis — understand why SHAP symptom features = 0.

Examines the actual PAD-UFES-20 training data to determine:
1. Value counts for each clinical feature (how constant are the symptom fields?)
2. UNK / missing rates per field
3. Per-class distributions for symptoms (is there any per-class signal?)
4. Encoded feature statistics (mean, std, min, max after ClinicalFeatureExtractor)

Usage:
    python -m src.explainability.analyse_clinical_data
"""

import sys
sys.path.insert(0, "D:/projects/final_year_project")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT      = Path("D:/projects/final_year_project")
TRAIN_CSV = str(ROOT / "data/processed/padufes_train.csv")
VAL_CSV   = str(ROOT / "data/processed/padufes_val.csv")
OUT_DIR   = ROOT / "outputs/reports/clinical_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYMPTOM_COLS = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']
ALL_CLIN     = ['age', 'sex', 'anatom_site', 'fitspatrick',
                'diameter_1', 'diameter_2'] + SYMPTOM_COLS

from src.data.label_map import PADUFES_CLASSES


def run():
    from src.data.clinical_features import ClinicalFeatureExtractor
    FEATURE_NAMES = [
        "age", "sex", "body_site", "fitzpatrick", "fitzpatrick_missing",
        "diameter_1", "diameter_2", "diameter_missing",
        "itch", "grew", "hurt", "changed", "bleed", "elevation",
    ]

    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)
    all_df   = pd.concat([train_df, val_df], ignore_index=True)
    N        = len(all_df)

    print("="*65)
    print("Clinical Data Distribution Analysis")
    print(f"Total samples: {N}  (train={len(train_df)}, val={len(val_df)})")
    print("="*65)

    # ------------------------------------------------------------------
    # 1. Raw value counts for symptom columns
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("1. RAW VALUE COUNTS — SYMPTOM FIELDS")
    print(f"{'='*65}")
    symptom_summary = {}
    for col in SYMPTOM_COLS:
        if col not in all_df.columns:
            print(f"  {col}: COLUMN NOT FOUND in CSV")
            continue
        # Values stored as float 0.0/0.5/1.0 in processed CSV
        numeric = pd.to_numeric(all_df[col], errors='coerce')
        counts  = numeric.value_counts(dropna=False).sort_index(ascending=False)
        total   = len(all_df)
        label_map = {1.0: 'True (1.0)', 0.5: 'UNK (0.5)', 0.0: 'False (0.0)'}
        print(f"\n  {col}:")
        for val, cnt in counts.items():
            lbl = label_map.get(val, str(val))
            print(f"    {lbl:15s}  {cnt:5d}  ({100*cnt/total:.1f}%)")
        symptom_summary[col] = counts.to_dict()

    # ------------------------------------------------------------------
    # 2. Missing / UNK rates for ALL clinical fields
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("2. MISSING / UNK RATES — ALL CLINICAL FIELDS")
    print(f"{'='*65}")
    for col in ALL_CLIN:
        if col not in all_df.columns:
            continue
        n_null = all_df[col].isna().sum()
        n_unk  = (all_df[col].astype(str).str.strip() == 'UNK').sum()
        n_miss = n_null + n_unk
        print(f"  {col:20s}  missing={n_null:4d} ({100*n_null/N:.1f}%)  "
              f"UNK={n_unk:4d} ({100*n_unk/N:.1f}%)  "
              f"total_unavailable={n_miss:4d} ({100*n_miss/N:.1f}%)")

    # ------------------------------------------------------------------
    # 3. Per-class symptom rates (True only)
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("3. PER-CLASS SYMPTOM TRUE-RATE (%)")
    print(f"{'='*65}")
    label_col = 'label' if 'label' in all_df.columns else 'diagnostic'

    # Map PAD-UFES diagnostic to canonical label if needed
    if label_col == 'diagnostic':
        from src.data.label_map import PADUFES_LABEL_MAP
        all_df['label'] = all_df['diagnostic'].map(PADUFES_LABEL_MAP)
        label_col = 'label'

    header = f"  {'Class':6s}" + "".join([f"  {s:10s}" for s in SYMPTOM_COLS])
    print(header)
    print("  " + "-"*(len(header)-2))

    class_symptom_data = {}
    for cls in PADUFES_CLASSES:
        sub = all_df[all_df[label_col] == cls]
        if len(sub) == 0:
            continue
        row_vals = []
        for col in SYMPTOM_COLS:
            if col not in sub.columns:
                row_vals.append(float('nan'))
                continue
            # Values are stored as float 1.0/0.0/0.5 in the processed CSV
            n_true = (pd.to_numeric(sub[col], errors='coerce') == 1.0).sum()
            row_vals.append(100.0 * n_true / len(sub))
        class_symptom_data[cls] = row_vals
        vals_str = "".join([f"  {v:9.1f}%" for v in row_vals])
        print(f"  {cls:6s}{vals_str}  (n={len(sub)})")

    # ------------------------------------------------------------------
    # 4. Encoded feature statistics (after ClinicalFeatureExtractor)
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("4. ENCODED FEATURE STATISTICS (after ClinicalFeatureExtractor)")
    print(f"{'='*65}")
    extractor = ClinicalFeatureExtractor(TRAIN_CSV)
    encoded   = np.stack([
        extractor.encode_row(row) for _, row in all_df.iterrows()
    ])   # (N, 14)

    print(f"  {'Feature':25s}  {'Mean':7s}  {'Std':7s}  {'Min':7s}  {'Max':7s}  {'NonZero%':8s}")
    print("  " + "-"*75)
    for i, fname in enumerate(FEATURE_NAMES):
        col_vals  = encoded[:, i]
        nonzero   = 100.0 * np.count_nonzero(col_vals) / N
        print(f"  {fname:25s}  "
              f"{col_vals.mean():7.4f}  "
              f"{col_vals.std():7.4f}  "
              f"{col_vals.min():7.4f}  "
              f"{col_vals.max():7.4f}  "
              f"{nonzero:7.1f}%")

    # ------------------------------------------------------------------
    # 5. Key diagnosis: are symptom columns constant?
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("5. DIAGNOSIS — WHY SHAP SYMPTOMS = 0")
    print(f"{'='*65}")
    for i, fname in enumerate(FEATURE_NAMES[8:], start=8):   # symptoms are indices 8-13
        col_vals = encoded[:, i]
        std      = col_vals.std()
        unique   = np.unique(col_vals)
        dominant = pd.Series(col_vals).value_counts(normalize=True).iloc[0]
        verdict  = "CONSTANT (no signal)" if dominant > 0.90 else \
                   "LOW VARIANCE"         if dominant > 0.70 else \
                   "OK (has variance)"
        print(f"  {FEATURE_NAMES[i]:25s}  std={std:.4f}  "
              f"dominant_val={dominant:.1%}  unique={len(unique)}  → {verdict}")

    # ------------------------------------------------------------------
    # 6. Plots
    # ------------------------------------------------------------------
    # Plot A: Symptom True/False/UNK rates as stacked bar
    fig, ax = plt.subplots(figsize=(12, 5))
    x       = np.arange(len(SYMPTOM_COLS))
    width   = 0.25
    for j, val_str in enumerate(['True', 'False', 'UNK']):
        rates = []
        for col in SYMPTOM_COLS:
            if col not in all_df.columns:
                rates.append(0)
                continue
            n = (all_df[col].astype(str).str.strip() == val_str).sum()
            rates.append(100.0 * n / N)
        color = {'True': '#e74c3c', 'False': '#2ecc71', 'UNK': '#95a5a6'}[val_str]
        ax.bar(x + j*width, rates, width, label=val_str, color=color)

    ax.set_xticks(x + width)
    ax.set_xticklabels(SYMPTOM_COLS, rotation=20)
    ax.set_ylabel("% of samples")
    ax.set_title("PAD-UFES-20 — Symptom Field Value Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "symptom_distribution.png", dpi=150)
    plt.close()

    # Plot B: Per-class symptom True rate heatmap
    if class_symptom_data:
        mat    = np.array(list(class_symptom_data.values()))
        labels = list(class_symptom_data.keys())
        fig, ax = plt.subplots(figsize=(10, 4))
        im      = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0, vmax=100)
        ax.set_xticks(range(len(SYMPTOM_COLS)))
        ax.set_xticklabels(SYMPTOM_COLS, rotation=20)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        plt.colorbar(im, ax=ax, label="% True")
        for i in range(len(labels)):
            for j in range(len(SYMPTOM_COLS)):
                ax.text(j, i, f"{mat[i,j]:.0f}%",
                        ha='center', va='center', fontsize=9,
                        color='black' if mat[i,j] < 60 else 'white')
        ax.set_title("Per-Class Symptom True-Rate (%) — PAD-UFES-20")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "symptom_per_class_heatmap.png", dpi=150)
        plt.close()

    # Plot C: Encoded feature std (variance available for SHAP to detect)
    stds = encoded.std(axis=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ['#e74c3c' if s > 0.01 else '#aaaaaa' for s in stds]
    ax.bar(FEATURE_NAMES, stds, color=colors)
    ax.set_ylabel("Std of encoded value across all samples")
    ax.set_title("Encoded Feature Variance — low std → SHAP cannot detect signal")
    ax.axhline(0.01, color='red', linestyle='--', alpha=0.5, label='std=0.01 threshold')
    ax.legend()
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(OUT_DIR / "encoded_feature_variance.png", dpi=150)
    plt.close()

    print(f"\nPlots saved to: {OUT_DIR}")
    print("symptom_distribution.png")
    print("symptom_per_class_heatmap.png")
    print("encoded_feature_variance.png")


if __name__ == "__main__":
    run()
