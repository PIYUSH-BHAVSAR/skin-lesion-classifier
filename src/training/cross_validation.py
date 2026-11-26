"""
Phase 4 §4.5 — 5-fold cross-validation.
Target model: EfficientNet-B3 (locked final model — Fix 2).

Resume logic (two levels):
  1. Fold-level:  Completed folds are logged to CV_CSV immediately.
                  On restart, completed folds are skipped entirely.
  2. Epoch-level: Within each fold, a checkpoint is saved every 5 epochs.
                  On restart, the fold resumes from the last saved epoch
                  (not from epoch 1).

GPU cap: 80% VRAM max (thermal management for laptop).

Usage:
    python -m src.training.cross_validation
"""

import sys
import json
import csv
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm
import yaml

sys.path.insert(0, "D:/projects/final_year_project")

from src.data.dataset import build_dataloader
from src.data.dataset_registry import get_isic_train_image_dir
from src.models.backbones import build_model
from src.training.losses import build_loss
from src.training.trainer import WarmupCosine, EarlyStopping
from src.training.mixup import balanced_mixup_batch, mixup_criterion

ROOT       = Path("D:/projects/final_year_project")
BACKBONE   = "efficientnet_b3"   # locked — Fix 2, do not change
IMAGE_SIZE = 300
CV_EPOCHS  = 20
SAVE_EVERY = 1                   # save fold checkpoint every epoch

CV_CSV     = ROOT / "outputs/reports/cv_results_efficientnet_b3.csv"
CV_JSON    = ROOT / "outputs/reports/cv_results_efficientnet_b3.json"
FOLD_CKPT_DIR = ROOT / "checkpoints/cv_folds"   # per-fold epoch checkpoints


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fold_ckpt_path(fold_num: int) -> Path:
    """Path for the within-fold epoch checkpoint."""
    return FOLD_CKPT_DIR / f"fold_{fold_num:02d}_latest.pth"


def _completed_folds() -> set:
    """Return set of fold numbers already fully completed (in CV_CSV)."""
    if not CV_CSV.exists():
        return set()
    try:
        return set(pd.read_csv(CV_CSV)['fold'].astype(int).tolist())
    except Exception:
        return set()


def _load_prior_results() -> list:
    """Load completed fold results from CV_CSV."""
    if not CV_CSV.exists():
        return []
    rows = []
    for _, row in pd.read_csv(CV_CSV).iterrows():
        rows.append({
            'fold':             int(row['fold']),
            'n_train':          int(row['n_train']),
            'n_val':            int(row['n_val']),
            'balanced_accuracy': float(row['balanced_accuracy']),
            'macro_f1':          float(row['macro_f1']),
            'stopped_epoch':     int(row['stopped_epoch']),
        })
    return rows


def _write_fold_result(fold_num: int, n_train: int, n_val: int,
                       bal_acc: float, macro_f1: float, stopped_epoch: int):
    """Append completed fold result to CSV immediately (crash-safe)."""
    CV_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not CV_CSV.exists()
    with open(CV_CSV, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'fold', 'n_train', 'n_val', 'balanced_accuracy',
            'macro_f1', 'stopped_epoch', 'backbone'
        ])
        if write_header:
            writer.writeheader()
        writer.writerow({
            'fold':              fold_num,
            'n_train':           n_train,
            'n_val':             n_val,
            'balanced_accuracy': round(bal_acc,   4),
            'macro_f1':          round(macro_f1,  4),
            'stopped_epoch':     stopped_epoch,
            'backbone':          BACKBONE,
        })


def _save_fold_ckpt(fold_num, epoch, model, optimizer, scaler,
                    scheduler_epoch, best_bal_acc, best_f1, es_counter):
    """Save within-fold checkpoint every SAVE_EVERY epochs."""
    FOLD_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        'fold':           fold_num,
        'epoch':          epoch + 1,          # next epoch to run
        'model':          model.state_dict(),
        'optimizer':      optimizer.state_dict(),
        'scaler':         scaler.state_dict(),
        'scheduler_epoch': scheduler_epoch,
        'best_bal_acc':   best_bal_acc,
        'best_f1':        best_f1,
        'es_counter':     es_counter,
    }, _fold_ckpt_path(fold_num))


def _load_fold_ckpt(fold_num, model, optimizer, scaler):
    """
    Load within-fold checkpoint if it exists for this fold.
    Returns (start_epoch, best_bal_acc, best_f1, es_counter).
    Returns (0, 0, 0, 0) if no checkpoint found.
    """
    path = _fold_ckpt_path(fold_num)
    if not path.exists():
        return 0, 0.0, 0.0, 0

    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)

    # Only load if checkpoint belongs to this fold
    if ckpt.get('fold') != fold_num:
        return 0, 0.0, 0.0, 0

    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scaler.load_state_dict(ckpt['scaler'])

    start_epoch  = ckpt['epoch']
    best_bal_acc = ckpt['best_bal_acc']
    best_f1      = ckpt['best_f1']
    es_counter   = ckpt['es_counter']

    print(f"  Resumed fold {fold_num} from epoch {start_epoch} "
          f"(best bal_acc={best_bal_acc:.4f}, best f1={best_f1:.4f})")
    return start_epoch, best_bal_acc, best_f1, es_counter


# ---------------------------------------------------------------------------
# Main CV loop
# ---------------------------------------------------------------------------

def run_5fold_cv(config: dict, n_folds: int = 5) -> dict:
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_dir = get_isic_train_image_dir()

    # GPU cap at 75% for thermal management + OOM prevention on 6GB
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.75, device=0)
        import os
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    print(f"\n{'='*70}")
    print(f"5-FOLD CROSS-VALIDATION — {BACKBONE}")
    print(f"Image size:    {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Epochs/fold:   {CV_EPOCHS}  (checkpoint every epoch)")
    print(f"Device:        {device}")
    print(f"GPU cap:       75% + expandable_segments")
    print(f"Resume:        fold-level + epoch-level (every epoch)")
    print(f"Fold CSV:      {CV_CSV}")
    print(f"{'='*70}\n")

    # Load training data
    train_df = pd.read_csv(ROOT / "data/processed/isic_train.csv")
    groups   = train_df['lesion_id'].fillna(train_df['image_id']).astype(str).values
    labels   = train_df['label_idx'].values
    print(f"Training set: {len(train_df)} images")

    # Load completed folds
    done_folds  = _completed_folds()
    cv_results  = {'folds': _load_prior_results(), 'backbone': BACKBONE}

    if done_folds:
        remaining = sorted(set(range(1, n_folds + 1)) - done_folds)
        print(f"Folds already done:  {sorted(done_folds)}")
        print(f"Folds remaining:     {remaining}\n")
    else:
        print("Starting from fold 1\n")

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)

    for fold_idx, (train_idx, val_idx) in enumerate(
            sgkf.split(train_df, labels, groups)):

        fold_num = fold_idx + 1

        # Skip completed folds
        if fold_num in done_folds:
            print(f"Fold {fold_num}/{n_folds} — already done, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"FOLD {fold_num}/{n_folds}  "
              f"(train={len(train_idx)}, val={len(val_idx)})")
        print(f"{'='*60}")

        # Temp CSVs for this fold
        fold_train_csv = ROOT / f"data/processed/_cv_fold_{fold_idx}_train.csv"
        fold_val_csv   = ROOT / f"data/processed/_cv_fold_{fold_idx}_val.csv"
        train_df.iloc[train_idx].to_csv(fold_train_csv, index=False)
        train_df.iloc[val_idx].to_csv(fold_val_csv,     index=False)

        # DataLoaders — batch_size 16 for CV (OOM prevention on 6GB with 300x300)
        train_loader = build_dataloader(
            str(fold_train_csv), [image_dir], IMAGE_SIZE,
            16, 'train', num_workers=2
        )
        val_loader = build_dataloader(
            str(fold_val_csv), [image_dir], IMAGE_SIZE,
            16, 'val', num_workers=2
        )

        # Model + optimiser
        model     = build_model(BACKBONE, num_classes=8, pretrained=True).to(device)
        criterion = build_loss(str(fold_train_csv), device)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('lr', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        scaler    = torch.amp.GradScaler('cuda')
        scheduler = WarmupCosine(
            optimizer, config.get('lr', 1e-4),
            min(5, CV_EPOCHS), CV_EPOCHS
        )
        es = EarlyStopping(patience=5)

        # Resume within-fold checkpoint if available
        start_epoch, best_bal_acc, best_f1, es.counter = _load_fold_ckpt(
            fold_num, model, optimizer, scaler
        )

        # Restore scheduler to correct position
        if start_epoch > 0:
            scheduler.step(start_epoch - 1)

        stopped_at = CV_EPOCHS

        for epoch in range(start_epoch, CV_EPOCHS):

            # --- Train ---
            model.train()
            for batch_i, batch in enumerate(tqdm(
                    train_loader,
                    desc=f"Fold {fold_num} Ep{epoch+1:02d}/{CV_EPOCHS} TRAIN",
                    leave=False)):

                imgs = batch['image'].to(device)
                lbls = batch['label'].to(device)
                imgs, la, lb, lam = balanced_mixup_batch(imgs, lbls)

                optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    logits = model(imgs)
                    loss   = mixup_criterion(criterion, logits, la, lb, lam)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                # Thermal pause every 50 batches
                if batch_i % 50 == 49:
                    torch.cuda.synchronize()
                    time.sleep(0.3)

            scheduler.step(epoch)

            # --- Validate ---
            model.eval()
            preds, true_labels = [], []
            with torch.no_grad():
                for batch in tqdm(
                        val_loader,
                        desc=f"Fold {fold_num} Ep{epoch+1:02d}/{CV_EPOCHS} VAL",
                        leave=False):
                    imgs = batch['image'].to(device)
                    lbls = batch['label'].numpy()
                    with torch.amp.autocast('cuda'):
                        logits = model(imgs)
                    preds.extend(logits.argmax(1).cpu().numpy())
                    true_labels.extend(lbls)

            bal_acc  = balanced_accuracy_score(true_labels, preds)
            macro_f1 = f1_score(true_labels, preds, average='macro', zero_division=0)

            best_bal_acc = max(best_bal_acc, bal_acc)
            best_f1      = max(best_f1, macro_f1)

            print(f"  Fold {fold_num} Ep{epoch+1:02d}  "
                  f"bal_acc={bal_acc:.4f}  macro_f1={macro_f1:.4f}  "
                  f"[best  bal={best_bal_acc:.4f}  f1={best_f1:.4f}]")

            # Save fold checkpoint every epoch
            if (epoch + 1) % SAVE_EVERY == 0:
                _save_fold_ckpt(
                    fold_num, epoch, model, optimizer, scaler,
                    epoch, best_bal_acc, best_f1, es.counter
                )
                print(f"  Checkpoint saved (epoch {epoch+1})")

            # Early stopping
            if es(macro_f1):
                stopped_at = epoch + 1
                print(f"  Early stop at epoch {epoch+1}")
                break

        # Fold complete — write result and cleanup
        _write_fold_result(
            fold_num, len(train_idx), len(val_idx),
            best_bal_acc, best_f1, stopped_at
        )
        cv_results['folds'].append({
            'fold':             fold_num,
            'n_train':          len(train_idx),
            'n_val':            len(val_idx),
            'balanced_accuracy': round(best_bal_acc, 4),
            'macro_f1':          round(best_f1, 4),
            'stopped_epoch':     stopped_at,
        })

        print(f"\nFold {fold_num} COMPLETE  "
              f"bal_acc={best_bal_acc:.4f}  macro_f1={best_f1:.4f}")

        # Delete fold epoch checkpoint — fold is done, not needed
        _fold_ckpt_path(fold_num).unlink(missing_ok=True)

        # Cleanup temp CSVs and GPU memory
        fold_train_csv.unlink(missing_ok=True)
        fold_val_csv.unlink(missing_ok=True)
        del model
        torch.cuda.empty_cache()

    # All folds done — compute summary
    bal_accs = [f['balanced_accuracy'] for f in cv_results['folds']]
    f1s      = [f['macro_f1']          for f in cv_results['folds']]

    cv_results['summary'] = {
        'balanced_acc_mean': round(float(np.mean(bal_accs)), 4),
        'balanced_acc_std':  round(float(np.std(bal_accs)),  4),
        'macro_f1_mean':     round(float(np.mean(f1s)),      4),
        'macro_f1_std':      round(float(np.std(f1s)),       4),
        'n_folds':           n_folds,
        'backbone':          BACKBONE,
        'epochs_per_fold':   CV_EPOCHS,
        'note': (
            'CV balanced_acc_mean is the cross-validated robustness estimate '
            'for the Stage report. Final deployed model was trained for 60 epochs.'
        )
    }

    print(f"\n{'='*70}")
    print(f"5-FOLD CV COMPLETE — {BACKBONE}")
    print(f"  Balanced Acc: {cv_results['summary']['balanced_acc_mean']:.4f} "
          f"± {cv_results['summary']['balanced_acc_std']:.4f}")
    print(f"  Macro F1:     {cv_results['summary']['macro_f1_mean']:.4f} "
          f"± {cv_results['summary']['macro_f1_std']:.4f}")
    print(f"{'='*70}")

    with open(CV_JSON, 'w') as f:
        json.dump(cv_results, f, indent=2)
    print(f"Results saved: {CV_JSON}")

    return cv_results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config',
        default='configs/phase1_final_efficientnet_b3_tta.yaml',
        help='Phase 1 config yaml'
    )
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    p1_cfg = cfg.get('phase_1', cfg)

    print(f"Config:  {args.config}")
    print(f"Backbone locked to: {BACKBONE} (Fix 2)")

    run_5fold_cv(p1_cfg, n_folds=5)
