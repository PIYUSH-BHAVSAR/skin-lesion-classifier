"""
7-check diagnostic script for SHAP symptom SHAP=0 issue.
Answers all 7 questions from the investigation plan.

Usage:
    python -m src.explainability.diagnose_shap_symptoms
"""

import sys
sys.path.insert(0, "D:/projects/final_year_project")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

ROOT             = Path("D:/projects/final_year_project")
PHASE2_CKPT      = str(ROOT / "checkpoints/phase_2_fused/best_model.pth")
TRAIN_CSV        = str(ROOT / "data/processed/padufes_train.csv")
VAL_CSV          = str(ROOT / "data/processed/padufes_val.csv")

FEATURE_NAMES = [
    "age",              # 0
    "sex",              # 1
    "body_site",        # 2
    "fitzpatrick",      # 3
    "fitzpatrick_miss", # 4
    "diameter_1",       # 5
    "diameter_2",       # 6
    "diameter_miss",    # 7
    "itch",             # 8  ← symptoms start
    "grew",             # 9
    "hurt",             # 10
    "changed",          # 11
    "bleed",            # 12
    "elevation",        # 13
]
SYMPTOM_INDICES = list(range(8, 14))
SYMPTOM_NAMES   = FEATURE_NAMES[8:]

SEP = "=" * 65


def load_model(device):
    from src.models.fusion import TwoHeadFusionModel
    from src.models.backbones import build_model
    ckpt     = torch.load(PHASE2_CKPT, map_location=device, weights_only=False)
    backbone = build_model('efficientnet_b3', num_classes=8, pretrained=False)
    model    = TwoHeadFusionModel(backbone=backbone, clinical_dropout=0.3)
    model.load_state_dict(ckpt['model'])
    model    = model.to(device).eval()
    return model, ckpt


def check_1_predictor_varies_symptoms(model, device):
    """
    CHECK 1: Does the SHAP predictor actually see different values at indices 8-13?
    Build two clinical vectors identical except symptoms are all-0 vs all-1.
    Run both through predict_fn and compare outputs.
    """
    print(f"\n{SEP}")
    print("CHECK 1 — Does predict_fn vary symptom indices 8-13?")
    print(SEP)

    # Use a realistic non-zero image embedding (mean of random ImageNet-like)
    img_embed = torch.randn(1, 512, device=device) * 0.1

    def predict_fn_verbose(clinical_array: np.ndarray, label: str) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            clin   = torch.from_numpy(clinical_array.astype(np.float32)).to(device)
            B      = clin.shape[0]
            img_b  = img_embed.expand(B, -1)
            clin_e = model.clinical_encoder(clin)
            fused  = model.fusion(torch.cat([img_b, clin_e], dim=1))
            logits = model.head_6class(fused)
            probs  = torch.softmax(logits, dim=1)
        print(f"  [{label}] symptoms in: {clinical_array[0, 8:14].tolist()}")
        print(f"  [{label}] probs out:   {probs[0].cpu().numpy().round(4).tolist()}")
        return probs.cpu().numpy()

    # Base vector: all zeros
    base = np.zeros((1, 14), dtype=np.float32)
    base[0, 0] = 0.5  # set age to non-zero so it's realistic

    # Variant A: all symptoms OFF
    vec_off = base.copy()
    vec_off[0, 8:14] = 0.0

    # Variant B: all symptoms ON
    vec_on = base.copy()
    vec_on[0, 8:14] = 1.0

    probs_off = predict_fn_verbose(vec_off, "symptoms=OFF")
    probs_on  = predict_fn_verbose(vec_on,  "symptoms=ON ")

    diff = np.abs(probs_on - probs_off).max()
    print(f"\n  Max probability difference (ON vs OFF): {diff:.6f}")
    if diff < 1e-5:
        print("  RESULT: OUTPUT IS IDENTICAL — predictor bug or model ignores symptoms")
    else:
        print("  RESULT: Output changes — predictor works correctly")
    return diff


def check_2_encoder_index_mapping(model, device):
    """
    CHECK 2: What indices does encode_row() actually assign to each field?
    Print a real row's encoding alongside feature names.
    """
    print(f"\n{SEP}")
    print("CHECK 2 — Encoder index mapping for a real row")
    print(SEP)

    from src.data.clinical_features import ClinicalFeatureExtractor
    extractor = ClinicalFeatureExtractor(TRAIN_CSV)
    df        = pd.read_csv(TRAIN_CSV)

    # Find a row that has symptoms=True so we can verify they land in the right place
    mask = df['itch'] == 1.0
    if mask.any():
        row = df[mask].iloc[0]
    else:
        row = df.iloc[0]

    enc = extractor.encode_row(row)
    print(f"  Raw row symptoms: itch={row.get('itch')} grew={row.get('grew')} "
          f"hurt={row.get('hurt')} changed={row.get('changed')} "
          f"bleed={row.get('bleed')} elevation={row.get('elevation')}")
    print(f"\n  {'Index':6s}  {'Feature':20s}  {'Encoded':10s}")
    print("  " + "-" * 42)
    for i, name in enumerate(FEATURE_NAMES):
        marker = " ← SYMPTOM" if i >= 8 else ""
        print(f"  {i:6d}  {name:20s}  {enc[i]:10.4f}{marker}")

    # Verify symptoms land at 8-13
    symptom_vals = enc[8:14]
    raw_vals     = [row.get(s, 0.0) for s in ['itch','grew','hurt','changed','bleed','elevation']]
    ok = all(abs(symptom_vals[i] - float(raw_vals[i])) < 1e-5 for i in range(6))
    print(f"\n  Index mapping verified: {'OK' if ok else 'MISMATCH — check encode_row order'}")
    return ok


def check_3_model_weights_symptom_dims(model, device):
    """
    CHECK 3: Are the trained weights for symptom input dimensions (8-13) near-zero?
    Inspect model.clinical_encoder's first Linear layer weight columns 8-13.
    """
    print(f"\n{SEP}")
    print("CHECK 3 — Model weight norms for symptom input dimensions")
    print(SEP)

    # clinical_encoder is ClinicalFeatureExtractor.net — a Sequential
    # First layer: nn.Linear(14, 64)
    first_layer = None
    for module in model.clinical_encoder.modules():
        if isinstance(module, nn.Linear):
            first_layer = module
            break

    if first_layer is None:
        print("  Could not find first Linear layer in clinical_encoder")
        return

    W = first_layer.weight.detach().cpu()   # shape (64, 14)
    print(f"  First Linear layer shape: {W.shape}  (out_features=64, in_features=14)")
    print(f"\n  {'Index':6s}  {'Feature':20s}  {'L2 norm of col':15s}  {'Assessment'}")
    print("  " + "-" * 60)

    norms = W.norm(dim=0)   # (14,) — one norm per input feature
    for i, name in enumerate(FEATURE_NAMES):
        norm  = norms[i].item()
        flag  = " ← SYMPTOM" if i >= 8 else ""
        level = "NEAR-ZERO" if norm < 0.05 else "normal"
        print(f"  {i:6d}  {name:20s}  {norm:15.6f}  {level}{flag}")

    symptom_norms  = norms[8:14].numpy()
    other_norms    = norms[0:8].numpy()
    print(f"\n  Symptom cols (8-13) mean L2: {symptom_norms.mean():.6f}")
    print(f"  Other cols   (0-7)  mean L2: {other_norms.mean():.6f}")
    ratio = symptom_norms.mean() / (other_norms.mean() + 1e-9)
    print(f"  Ratio (symptom/other):       {ratio:.4f}")
    if ratio < 0.1:
        print("  RESULT: Symptom weights NEAR-ZERO — model genuinely ignores these dims")
    elif ratio < 0.5:
        print("  RESULT: Symptom weights SUPPRESSED but not zero")
    else:
        print("  RESULT: Symptom weights NORMAL — weights are fine, issue is elsewhere")
    return symptom_norms, other_norms


def check_4_logits_change_on_symptom_flip(model, device):
    """
    CHECK 4: Do output logits actually change when a single symptom is flipped,
    with real image embedding and all other features held fixed?
    Cleanest ground-truth test — no SHAP involved.
    """
    print(f"\n{SEP}")
    print("CHECK 4 — Direct logit change test: flip single symptom, hold all else fixed")
    print(SEP)

    from src.data.clinical_features import ClinicalFeatureExtractor
    import torchvision.transforms as T
    from PIL import Image
    from src.data.dataset import build_image_index
    from src.data.dataset_registry import get_padufes_image_dirs

    extractor = ClinicalFeatureExtractor(TRAIN_CSV)
    val_df    = pd.read_csv(VAL_CSV)
    img_index = build_image_index(get_padufes_image_dirs())
    transform = T.Compose([
        T.Resize((300, 300)), T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    # Find a row with bleed=1.0 (strongest discriminator per heatmap)
    row = None
    for _, r in val_df.iterrows():
        if float(r.get('bleed', 0)) == 1.0:
            img_id   = str(r['image_id']).strip()
            img_path = img_index.get(img_id) or img_index.get(img_id.split('.')[0])
            if img_path:
                row      = r
                break

    if row is None:
        print("  No val row with bleed=1.0 found — using first available row")
        row = val_df.iloc[0]
        img_id   = str(row['image_id']).strip()
        img_path = img_index.get(img_id) or img_index.get(img_id.split('.')[0])

    print(f"  Sample: {row['image_id']}  label={row['label']}")
    print(f"  Raw symptoms: bleed={row.get('bleed')} itch={row.get('itch')} "
          f"grew={row.get('grew')} hurt={row.get('hurt')}")

    # Get real image embedding
    with torch.no_grad():
        img    = Image.open(img_path).convert('RGB')
        tensor = transform(img).unsqueeze(0).to(device)
        out    = model(tensor)
        img_e  = out['image_features']   # (1, 512)

    # Base encoding
    base_enc  = extractor.encode_row(row).copy()

    results = {}
    for sym_idx, sym_name in zip(SYMPTOM_INDICES, SYMPTOM_NAMES):
        orig_val = base_enc[sym_idx]

        # Flip symptom: if 1.0 → 0.0, if 0.0 → 1.0, if 0.5 → 1.0
        flipped = 0.0 if orig_val == 1.0 else 1.0
        flipped_enc         = base_enc.copy()
        flipped_enc[sym_idx] = flipped

        with torch.no_grad():
            # Original
            c_orig   = torch.from_numpy(base_enc.astype(np.float32)).unsqueeze(0).to(device)
            ce_orig  = model.clinical_encoder(c_orig)
            f_orig   = model.fusion(torch.cat([img_e, ce_orig], dim=1))
            l_orig   = model.head_6class(f_orig)

            # Flipped
            c_flip   = torch.from_numpy(flipped_enc.astype(np.float32)).unsqueeze(0).to(device)
            ce_flip  = model.clinical_encoder(c_flip)
            f_flip   = model.fusion(torch.cat([img_e, ce_flip], dim=1))
            l_flip   = model.head_6class(f_flip)

        logit_diff = (l_flip - l_orig).abs().max().item()
        results[sym_name] = {
            "orig": orig_val, "flipped": flipped,
            "max_logit_diff": logit_diff
        }
        status = "MOVES" if logit_diff > 1e-5 else "NO CHANGE"
        print(f"  {sym_name:12s}  {orig_val:.1f}→{flipped:.1f}  "
              f"max_logit_diff={logit_diff:.8f}  {status}")

    any_moves = any(v['max_logit_diff'] > 1e-5 for v in results.values())
    print(f"\n  RESULT: {'At least one symptom moves logits — model IS using them' if any_moves else 'ALL symptoms produce zero logit change — model ignores all symptoms'}")
    return results


def check_5_training_batch_symptom_values(device):
    """
    CHECK 5: What do symptom values look like in actual training batches?
    Run one real DataLoader batch and inspect symptom dimensions.
    """
    print(f"\n{SEP}")
    print("CHECK 5 — Symptom values in real training DataLoader batches")
    print(SEP)

    from src.data.clinical_features import ClinicalFeatureExtractor
    from src.data.padufes_dataset import PADUFESDataset
    from src.data.dataset_registry import get_padufes_image_dirs
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    transform = A.Compose([
        A.Resize(300, 300),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])

    extractor = ClinicalFeatureExtractor(TRAIN_CSV)
    image_dirs = get_padufes_image_dirs()

    try:
        ds = PADUFESDataset(
            TRAIN_CSV, image_dirs, transform, extractor, phase='train'
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
        batch  = next(iter(loader))
        clin   = batch['clinical_features'].numpy()   # (32, 14)

        print(f"  Batch clinical_features shape: {clin.shape}")
        print(f"\n  {'Feature':20s}  {'Mean':8s}  {'Std':8s}  {'Min':8s}  {'Max':8s}  {'NonZero%'}")
        print("  " + "-"*70)
        for i, name in enumerate(FEATURE_NAMES):
            col = clin[:, i]
            nz  = 100*(col != 0).mean()
            flag = " ← SYMPTOM" if i >= 8 else ""
            print(f"  {name:20s}  {col.mean():8.4f}  {col.std():8.4f}  "
                  f"{col.min():8.4f}  {col.max():8.4f}  {nz:7.1f}%{flag}")

        symptom_var = clin[:, 8:14].var(axis=0)
        print(f"\n  Symptom variance per dim: {symptom_var.round(4).tolist()}")
        if symptom_var.max() < 1e-6:
            print("  RESULT: Symptoms CONSTANT in training batch — data loading bug")
        else:
            print("  RESULT: Symptoms have variance in training batch — loading correct")
    except Exception as e:
        print(f"  DataLoader test failed: {e}")
        # Fallback: check directly from CSV
        df  = pd.read_csv(TRAIN_CSV)
        ext = ClinicalFeatureExtractor(TRAIN_CSV)
        sample = df.sample(32, random_state=42)
        clin = np.stack([ext.encode_row(r) for _, r in sample.iterrows()])
        print(f"  Fallback (CSV direct): symptom variance = "
              f"{clin[:, 8:14].var(axis=0).round(4).tolist()}")


def check_6_fused_mode_zero_leak(device):
    """
    CHECK 6: Does the _step() zero-clinical fallback in image_only mode
    ever leak into fused mode? Re-read the trainer logic.
    """
    print(f"\n{SEP}")
    print("CHECK 6 — Does fused mode ever hit the zero-clinical fallback branch?")
    print(SEP)

    trainer_path = ROOT / "src/training/trainer_phase2.py"
    with open(trainer_path, 'r') as f:
        source = f.read()

    # Find the _step method
    step_start = source.find("def _step(")
    step_end   = source.find("\n    def ", step_start + 1)
    step_code  = source[step_start:step_end] if step_end > 0 else source[step_start:step_start+500]

    print("  _step() method source:")
    print("  " + "-"*50)
    for line in step_code.split('\n'):
        print("  " + line)
    print("  " + "-"*50)

    has_zero_fallback = "zeros" in step_code or "zero" in step_code.lower()
    has_mode_check    = "self.mode" in step_code or "mode ==" in step_code
    has_if_not_in     = "'logits_6class' not in" in step_code

    print(f"\n  Contains zero-vector fallback: {has_zero_fallback}")
    print(f"  Contains mode check:           {has_mode_check}")
    print(f"  Contains 'logits_6class' not in check: {has_if_not_in}")

    if has_if_not_in:
        print("\n  WARNING: The 'logits_6class not in out' fallback exists.")
        print("  If mode='fused' but clinical_features=None, this branch fires")
        print("  and uses torch.zeros(32) — silently zeroing clinical branch.")
    else:
        print("\n  RESULT: No suspicious zero-fallback found in _step()")


def check_7_gradient_fresh_model(device):
    """
    CHECK 7: Gradient magnitude through symptom dimensions on a fresh random-weight model.
    If zero even with random weights → numerical/pipeline issue.
    If non-zero with random weights but near-zero with trained weights → training suppressed them.
    """
    print(f"\n{SEP}")
    print("CHECK 7 — Gradient through symptom dims (fresh random-weight model)")
    print(SEP)

    from src.models.fusion import TwoHeadFusionModel
    from src.models.backbones import build_model

    # Fresh untrained model
    backbone_fresh = build_model('efficientnet_b3', num_classes=8, pretrained=False)
    fresh_model    = TwoHeadFusionModel(backbone=backbone_fresh, clinical_dropout=0.3)
    fresh_model    = fresh_model.to(device).train()

    # Also load trained model for comparison
    trained_model, _ = load_model(device)
    trained_model.train()

    from src.data.clinical_features import ClinicalFeatureExtractor
    extractor = ClinicalFeatureExtractor(TRAIN_CSV)
    df        = pd.read_csv(VAL_CSV)

    # Build a small batch from real data
    rows    = df.sample(8, random_state=42)
    clin_np = np.stack([extractor.encode_row(r) for _, r in rows.iterrows()])

    for label, mdl in [("FRESH (random weights)", fresh_model),
                        ("TRAINED (phase2 checkpoint)", trained_model)]:
        clin_t = torch.from_numpy(clin_np.astype(np.float32)).to(device).requires_grad_(True)
        img_z  = torch.zeros(8, 512, device=device)

        # Forward through clinical encoder + fusion + head
        ce     = mdl.clinical_encoder(clin_t)
        fused  = mdl.fusion(torch.cat([img_z, ce], dim=1))
        logits = mdl.head_6class(fused)
        loss   = logits.sum()
        loss.backward()

        grad = clin_t.grad.abs()   # (8, 14)
        print(f"\n  [{label}]")
        print(f"  {'Feature':20s}  {'Mean |grad|':12s}  {'Max |grad|':12s}")
        print("  " + "-"*50)
        for i, name in enumerate(FEATURE_NAMES):
            mg = grad[:, i].mean().item()
            mx = grad[:, i].max().item()
            flag = " ← SYMPTOM" if i >= 8 else ""
            print(f"  {name:20s}  {mg:12.8f}  {mx:12.8f}{flag}")

        symptom_grad = grad[:, 8:14].mean().item()
        other_grad   = grad[:, 0:8].mean().item()
        ratio        = symptom_grad / (other_grad + 1e-12)
        print(f"\n  Symptom mean |grad|: {symptom_grad:.8f}")
        print(f"  Other   mean |grad|: {other_grad:.8f}")
        print(f"  Ratio:               {ratio:.6f}")
        if ratio < 0.01:
            print(f"  RESULT: Symptoms get ~zero gradient — weights will never update")
        else:
            print(f"  RESULT: Gradients reach symptoms — training could update these weights")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Checkpoint: {PHASE2_CKPT}")

    model, ckpt = load_model(device)
    print(f"Model loaded: epoch={ckpt.get('epoch','?')} F1={ckpt.get('best_val_f1',0):.4f}")

    results = {}

    results['check_1'] = check_1_predictor_varies_symptoms(model, device)
    results['check_2'] = check_2_encoder_index_mapping(model, device)
    results['check_3'] = check_3_model_weights_symptom_dims(model, device)
    results['check_4'] = check_4_logits_change_on_symptom_flip(model, device)
    check_5_training_batch_symptom_values(device)
    check_6_fused_mode_zero_leak(device)
    check_7_gradient_fresh_model(device)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*65}")
    print("DIAGNOSTIC SUMMARY")
    print('='*65)
    c1  = results.get('check_1', 1.0)
    c3  = results.get('check_3')
    c4  = results.get('check_4', {})

    print(f"  Check 1  predictor sensitivity:  max_diff={c1:.6f}  "
          f"{'OK' if c1 > 1e-5 else 'PREDICTOR BUG'}")
    if c3 is not None:
        sn, on = c3
        print(f"  Check 3  weight norms:           symptom={sn.mean():.4f}  "
              f"other={on.mean():.4f}  "
              f"{'SUPPRESSED' if sn.mean() < on.mean()*0.3 else 'NORMAL'}")
    any_moves = any(v['max_logit_diff'] > 1e-5 for v in c4.values()) if c4 else None
    if any_moves is not None:
        print(f"  Check 4  logit changes on flip:  "
              f"{'symptoms DO move logits' if any_moves else 'NO logit change — model ignores symptoms'}")

    print(f"\nFull output saved above. Key question: is this a bug or a genuine finding?")
    print("If Check 1 shows diff>0 AND Check 4 shows no change → trained model ignores symptoms (genuine)")
    print("If Check 1 shows diff=0 → predictor bug (SHAP never saw symptom variation)")
    print("If Check 7 fresh model has near-zero gradient → pipeline bug (symptoms never backprop)")
