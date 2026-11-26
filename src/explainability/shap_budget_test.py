"""
SHAP budget + correlation diagnostic.

Check A: nsamples=100 vs 500 vs 1000 on 15 val samples
         → if symptom SHAP grows with budget, it was a sampling artifact
Check B: Pairwise Pearson correlation among 6 symptom columns
         → high correlation = KernelExplainer coalition instability

Usage:
    python -m src.explainability.shap_budget_test
"""

import sys
sys.path.insert(0, "D:/projects/final_year_project")

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT        = Path("D:/projects/final_year_project")
PHASE2_CKPT = str(ROOT / "checkpoints/phase_2_fused/best_model.pth")
TRAIN_CSV   = str(ROOT / "data/processed/padufes_train.csv")
VAL_CSV     = str(ROOT / "data/processed/padufes_val.csv")
OUT_DIR     = ROOT / "outputs/reports/shap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NAMES = [
    "age", "sex", "body_site", "fitzpatrick", "fitzpatrick_miss",
    "diameter_1", "diameter_2", "diameter_miss",
    "itch", "grew", "hurt", "changed", "bleed", "elevation",
]
SYMPTOM_NAMES = FEATURE_NAMES[8:]
SEP = "=" * 65


def load_model_and_extractor(device):
    from src.models.fusion import TwoHeadFusionModel
    from src.models.backbones import build_model
    from src.data.clinical_features import ClinicalFeatureExtractor
    import torchvision.transforms as T
    from PIL import Image
    from src.data.dataset import build_image_index
    from src.data.dataset_registry import get_padufes_image_dirs

    ckpt     = torch.load(PHASE2_CKPT, map_location=device, weights_only=False)
    backbone = build_model('efficientnet_b3', num_classes=8, pretrained=False)
    model    = TwoHeadFusionModel(backbone=backbone, clinical_dropout=0.3)
    model.load_state_dict(ckpt['model'])
    model    = model.to(device).eval()

    extractor  = ClinicalFeatureExtractor(TRAIN_CSV)
    img_index  = build_image_index(get_padufes_image_dirs())
    transform  = T.Compose([
        T.Resize((300, 300)), T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, extractor, img_index, transform


def get_embeddings_and_feats(model, extractor, img_index, transform,
                              df, n, device, seed=42):
    """Return (n, 14) clinical feats and (n, 512) real image embeddings."""
    from PIL import Image
    rows       = df.sample(n=min(n, len(df)), random_state=seed)
    clin_feats = []
    img_embeds = []
    used_rows  = []
    model.eval()
    with torch.no_grad():
        for _, row in rows.iterrows():
            img_id   = str(row['image_id']).strip()
            img_path = img_index.get(img_id) or img_index.get(img_id.split('.')[0])
            embed    = torch.zeros(512)
            if img_path:
                try:
                    img    = Image.open(img_path).convert('RGB')
                    tensor = transform(img).unsqueeze(0).to(device)
                    embed  = model(tensor)['image_features'].squeeze(0).cpu()
                except Exception:
                    pass
            clin_feats.append(extractor.encode_row(row))
            img_embeds.append(embed)
            used_rows.append(row)
    return np.stack(clin_feats), torch.stack(img_embeds), used_rows


def make_per_sample_predictor(model, img_embedding, device):
    """Correct predictor: fixes this sample's real image embedding."""
    model.eval()
    fixed = img_embedding.unsqueeze(0).to(device)

    def predict_fn(clin_array: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            c    = torch.from_numpy(clin_array.astype(np.float32)).to(device)
            B    = c.shape[0]
            img  = fixed.expand(B, -1)
            ce   = model.clinical_encoder(c)
            fus  = model.fusion(torch.cat([img, ce], dim=1))
            logits = model.head_6class(fus)
            return torch.softmax(logits, dim=1).cpu().numpy()
    return predict_fn


# ---------------------------------------------------------------------------
# CHECK A — nsamples budget sweep
# ---------------------------------------------------------------------------
def check_A_budget_sweep(model, extractor, img_index, transform,
                          train_df, val_df, device):
    import shap

    print(f"\n{SEP}")
    print("CHECK A — SHAP nsamples budget sweep")
    print("Testing: nsamples = 100 / 500 / 1000  on 15 val samples")
    print(SEP)

    N_EXPLAIN    = 15
    N_BACKGROUND = 100
    BUDGETS      = [100, 500, 1000]

    # Background from train
    bg_rows = train_df.sample(n=N_BACKGROUND, random_state=42)
    bg_feat = np.stack([extractor.encode_row(r) for _, r in bg_rows.iterrows()])

    # Val samples + embeddings
    ex_feat, ex_embeds, _ = get_embeddings_and_feats(
        model, extractor, img_index, transform, val_df, N_EXPLAIN, device, seed=7
    )

    # Store results: budget → mean|SHAP| per feature
    budget_results = {}

    for nsamples in BUDGETS:
        print(f"\n  --- nsamples={nsamples} ---")
        all_shap = np.zeros((N_EXPLAIN, 14, 6), dtype=np.float32)

        for i in range(N_EXPLAIN):
            predict_fn = make_per_sample_predictor(model, ex_embeds[i], device)
            explainer  = shap.KernelExplainer(predict_fn, bg_feat)
            sv = explainer.shap_values(ex_feat[i:i+1], nsamples=nsamples, silent=True)
            if isinstance(sv, list):
                sv = np.stack(sv, axis=2)
            elif isinstance(sv, np.ndarray):
                if   sv.shape == (1, 14, 6):  pass
                elif sv.shape == (14, 6, 1):  sv = sv.transpose(2, 0, 1)
                elif sv.shape == (1, 6, 14):  sv = sv.transpose(0, 2, 1)
            all_shap[i] = sv[0]

        mean_abs = np.abs(all_shap).mean(axis=(0, 2))  # (14,)
        budget_results[nsamples] = mean_abs
        print(f"  {'Feature':20s}  {'Mean|SHAP|':10s}")
        print("  " + "-"*35)
        for j, name in enumerate(FEATURE_NAMES):
            flag = " ← SYMPTOM" if j >= 8 else ""
            print(f"  {name:20s}  {mean_abs[j]:.6f}{flag}")

    # Summary: did symptom SHAP grow with budget?
    print(f"\n  --- Budget sweep summary (symptom features only) ---")
    print(f"  {'Feature':20s}" + "".join([f"  n={b}" for b in BUDGETS]))
    print("  " + "-" * 55)
    for j, name in enumerate(SYMPTOM_NAMES, start=8):
        vals = "".join([f"  {budget_results[b][j]:.5f}" for b in BUDGETS])
        trend = ""
        if budget_results[1000][j] > budget_results[100][j] * 2:
            trend = "  ↑ GREW WITH BUDGET (sampling artifact)"
        elif budget_results[1000][j] < 1e-5:
            trend = "  → STILL ZERO (not a budget issue)"
        else:
            trend = "  → STABLE"
        print(f"  {name:20s}{vals}{trend}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(14)
    w = 0.25
    colors = ['#3498db', '#e67e22', '#e74c3c']
    for k, (nsamples, color) in enumerate(zip(BUDGETS, colors)):
        ax.bar(x + k*w, budget_results[nsamples], w,
               label=f'nsamples={nsamples}', color=color, alpha=0.8)
    ax.set_xticks(x + w)
    ax.set_xticklabels(FEATURE_NAMES, rotation=35, ha='right')
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title("SHAP Budget Sweep — do symptoms grow with nsamples?")
    ax.legend()
    ax.axvline(7.5, color='gray', linestyle='--', alpha=0.5, label='symptom boundary')
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_budget_sweep.png", dpi=150)
    plt.close()
    print(f"\n  Plot saved: shap_budget_sweep.png")

    return budget_results


# ---------------------------------------------------------------------------
# CHECK B — Symptom pairwise correlation
# ---------------------------------------------------------------------------
def check_B_symptom_correlation(extractor, train_df):
    print(f"\n{SEP}")
    print("CHECK B — Pairwise Pearson correlation among 6 symptom columns")
    print(SEP)

    # Encode all training samples
    encoded = np.stack([extractor.encode_row(r) for _, r in train_df.iterrows()])
    sym_enc = encoded[:, 8:14]   # (N, 6)

    # Also check raw CSV values directly
    raw_cols = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']
    raw_mat  = np.zeros((len(train_df), 6))
    for j, col in enumerate(raw_cols):
        raw_mat[:, j] = pd.to_numeric(train_df[col], errors='coerce').fillna(0).values

    print(f"\n  Raw symptom value correlation (Pearson):")
    print(f"  {'':10s}" + "".join([f"  {n:8s}" for n in SYMPTOM_NAMES]))
    raw_corr = np.corrcoef(raw_mat.T)
    for i, name in enumerate(SYMPTOM_NAMES):
        row_str = "".join([f"  {raw_corr[i,j]:8.3f}" for j in range(6)])
        print(f"  {name:10s}{row_str}")

    # Flag high correlations
    print(f"\n  Pairs with |correlation| > 0.3 (potential KernelExplainer instability):")
    found = False
    for i in range(6):
        for j in range(i+1, 6):
            r = raw_corr[i, j]
            if abs(r) > 0.3:
                print(f"    {SYMPTOM_NAMES[i]:12s} <-> {SYMPTOM_NAMES[j]:12s}  r={r:.3f}  "
                      f"{'HIGH' if abs(r) > 0.5 else 'MODERATE'}")
                found = True
    if not found:
        print("    None found — correlations are low")

    # Variance of encoded symptoms
    print(f"\n  Encoded symptom variance (should be non-zero):")
    for j, name in enumerate(SYMPTOM_NAMES):
        print(f"    {name:12s}  var={sym_enc[:, j].var():.4f}  "
              f"std={sym_enc[:, j].std():.4f}  "
              f"nonzero={100*(sym_enc[:, j] != 0).mean():.1f}%")

    # Heatmap
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(raw_corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(6)); ax.set_xticklabels(SYMPTOM_NAMES, rotation=30, ha='right')
    ax.set_yticks(range(6)); ax.set_yticklabels(SYMPTOM_NAMES)
    plt.colorbar(im, ax=ax)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{raw_corr[i,j]:.2f}", ha='center', va='center',
                    fontsize=9, color='black')
    ax.set_title("Symptom Pairwise Pearson Correlation (PAD-UFES-20 train)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "symptom_correlation.png", dpi=150)
    plt.close()
    print(f"\n  Plot saved: symptom_correlation.png")

    return raw_corr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import shap
    print(f"shap version: {shap.__version__}")
    print(f"shap KernelExplainer location: {shap.__file__}")

    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    model, extractor, img_index, transform = load_model_and_extractor(device)
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)

    # Check B first — fast, no GPU needed
    corr = check_B_symptom_correlation(extractor, train_df)

    # Check A — budget sweep (takes ~10-15 min for nsamples=1000 × 15 samples)
    budget_results = check_A_budget_sweep(
        model, extractor, img_index, transform,
        train_df, val_df, device
    )

    # Final verdict
    print(f"\n{SEP}")
    print("FINAL VERDICT")
    print(SEP)
    sym_at_100  = np.array([budget_results[100][j]  for j in range(8, 14)])
    sym_at_1000 = np.array([budget_results[1000][j] for j in range(8, 14)])
    grew        = (sym_at_1000 > sym_at_100 * 2).sum()

    if grew >= 3:
        print("  SAMPLING ARTIFACT CONFIRMED — symptoms grew with nsamples.")
        print("  Action: rerun full SHAP at nsamples=500, the symptom values are real.")
    elif sym_at_1000.max() < 1e-5:
        print("  NOT A SAMPLING ARTIFACT — symptoms still zero at nsamples=1000.")
        print("  KernelExplainer background distribution causes symptom attribution collapse.")
        print("  Action: try shap.PermutationExplainer as cross-check.")
    else:
        print("  PARTIAL — some symptoms grew, some didn't.")
        print("  Inspect shap_budget_sweep.png for per-feature detail.")

    max_corr = np.abs(corr - np.eye(6)).max()
    print(f"\n  Max symptom pairwise correlation: {max_corr:.3f}")
    if max_corr > 0.5:
        print("  HIGH CORRELATION detected — KernelExplainer coalition instability likely.")
    else:
        print("  Correlations are low — not a coalition attribution issue.")
