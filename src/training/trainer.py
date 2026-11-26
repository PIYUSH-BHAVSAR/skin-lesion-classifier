"""
Phase 4 §4.4 — Training loop.
- Checkpoints on best val macro-F1
- Early stopping on macro-F1, patience=10
- Per-class precision/recall/F1 logged every epoch to outputs/reports/phase1_per_class_metrics.csv
- GPU memory capped at 85%
- Mixed precision via torch.amp
- Cosine annealing with linear warmup
- Auto-resume from latest checkpoint
"""

import os
import csv
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, balanced_accuracy_score
from tqdm import tqdm
from typing import Optional
import yaml

from src.data.label_map import TARGET_CLASSES
from src.training.losses import build_loss
from src.data.dataset import build_dataloader
from src.data.dataset_registry import (
    get_isic_train_image_dir, get_isic_train_csv_paths
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.FileHandler('outputs/logs/training.log'),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)

ROOT = Path("D:/projects/final_year_project")
PER_CLASS_CSV = ROOT / "outputs/reports/phase1_per_class_metrics.csv"


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
class WarmupCosine:
    def __init__(self, optimizer, base_lr, warmup_epochs, total_epochs):
        self.opt            = optimizer
        self.base_lr        = base_lr
        self.warmup_epochs  = warmup_epochs
        self.total_epochs   = total_epochs

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / max(self.warmup_epochs, 1)
        else:
            prog = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            lr   = self.base_lr * 0.5 * (1 + np.cos(np.pi * prog))
            lr   = max(lr, 1e-7)
        for pg in self.opt.param_groups:
            pg['lr'] = lr

    def get_lr(self):
        return self.opt.param_groups[0]['lr']


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=10):
        self.patience    = patience
        self.counter     = 0
        self.best        = -np.inf
        self.should_stop = False

    def __call__(self, val):
        if val > self.best:
            self.best    = val
            self.counter = 0
        else:
            self.counter += 1
            log.info(f"  EarlyStopping {self.counter}/{self.patience}")
        if self.counter >= self.patience:
            self.should_stop = True
        return self.should_stop


# ---------------------------------------------------------------------------
# Per-class metrics logger
# ---------------------------------------------------------------------------
def log_per_class_metrics(epoch, split, preds, labels, backbone):
    """
    Appends one row per class per epoch to PER_CLASS_CSV.
    Required by §4.4 — catch DF/VASC collapse early.
    """
    PER_CLASS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not PER_CLASS_CSV.exists()

    rows = []
    for idx, cls in enumerate(TARGET_CLASSES):
        mask  = np.array(labels) == idx
        if mask.sum() == 0:
            p, r, f = 0.0, 0.0, 0.0
        else:
            cls_preds  = (np.array(preds) == idx).astype(int)
            cls_labels = mask.astype(int)
            p = precision_score(cls_labels, cls_preds, zero_division=0)
            r = recall_score(cls_labels, cls_preds, zero_division=0)
            f = f1_score(cls_labels, cls_preds, zero_division=0)
        rows.append({
            "epoch": epoch, "split": split, "backbone": backbone,
            "class": cls, "precision": round(p, 4),
            "recall": round(r, 4), "f1": round(f, 4),
            "support": int(mask.sum()),
        })

    with open(PER_CLASS_CSV, 'a', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class Trainer:

    def __init__(self, model, train_loader, val_loader,
                 criterion, optimizer, scheduler,
                 config, device, backbone_name,
                 checkpoint_dir, log_dir):

        self.model          = model.to(device)
        self.train_loader   = train_loader
        self.val_loader     = val_loader
        self.criterion      = criterion
        self.optimizer      = optimizer
        self.scheduler      = scheduler
        self.config         = config
        self.device         = device
        self.backbone_name  = backbone_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.num_epochs    = config.get('epochs', 60)
        self.save_freq     = config.get('save_freq', 5)
        self.use_amp       = config.get('mixed_precision', True)
        self.grad_clip     = config.get('gradient_clip', 1.0)

        self.scaler  = torch.amp.GradScaler('cuda') if self.use_amp else None
        self.writer  = SummaryWriter(str(log_dir))
        self.es      = EarlyStopping(patience=config.get('early_stopping_patience', 10))

        self.best_val_f1   = -np.inf
        self.start_epoch   = 0
        self.train_losses  = []
        self.val_losses    = []
        self.val_f1s       = []

        self._resume()

    def _resume(self):
        ckpts = sorted(self.checkpoint_dir.glob('ckpt_epoch_*.pth'))
        if not ckpts:
            log.info("Starting from scratch")
            return
        path = ckpts[-1]
        log.info(f"Resuming from {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.start_epoch  = ckpt['epoch']
        self.best_val_f1  = ckpt.get('best_val_f1', -np.inf)
        self.train_losses = ckpt.get('train_losses', [])
        self.val_losses   = ckpt.get('val_losses', [])
        self.val_f1s      = ckpt.get('val_f1s', [])
        self.scheduler.step(self.start_epoch)
        log.info(f"Resumed epoch {self.start_epoch}/{self.num_epochs}, best F1={self.best_val_f1:.4f}")

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss, n = 0.0, 0
        pbar = tqdm(self.train_loader, desc=f"Ep{epoch+1} TRAIN [{self.backbone_name}]")
        for batch in pbar:
            imgs   = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            self.optimizer.zero_grad()

            # Balanced MixUp augmentation §4.3
            from src.training.mixup import balanced_mixup_batch, mixup_criterion
            imgs, labels_a, labels_b, lam = balanced_mixup_batch(imgs, labels)

            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    logits = self.model(imgs)
                    loss   = mixup_criterion(self.criterion, logits, labels_a, labels_b, lam)
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(imgs)
                loss   = mixup_criterion(self.criterion, logits, labels_a, labels_b, lam)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
            total_loss += loss.item()
            n          += 1
            pbar.set_postfix({'loss': f'{total_loss/n:.4f}'})
        return total_loss / n

    def _val_epoch(self, epoch):
        self.model.eval()
        total_loss, n = 0.0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Ep{epoch+1} VAL  [{self.backbone_name}]")
            for batch in pbar:
                imgs   = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                if self.use_amp:
                    with torch.amp.autocast('cuda'):
                        logits = self.model(imgs)
                        loss   = self.criterion(logits, labels)
                else:
                    logits = self.model(imgs)
                    loss   = self.criterion(logits, labels)
                total_loss    += loss.item()
                n             += 1
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                pbar.set_postfix({'loss': f'{total_loss/n:.4f}'})

        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        bal_acc  = balanced_accuracy_score(all_labels, all_preds)

        # Log per-class metrics every epoch §4.4
        log_per_class_metrics(epoch + 1, 'val', all_preds, all_labels, self.backbone_name)

        return total_loss / n, macro_f1, bal_acc

    def train(self):
        log.info(f"Training {self.backbone_name} for {self.num_epochs} epochs")
        for epoch in range(self.start_epoch, self.num_epochs):
            train_loss = self._train_epoch(epoch)
            val_loss, macro_f1, bal_acc = self._val_epoch(epoch)

            self.scheduler.step(epoch)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_f1s.append(macro_f1)

            log.info(
                f"Ep {epoch+1}/{self.num_epochs} "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"macro_F1={macro_f1:.4f} "
                f"bal_acc={bal_acc:.4f} "
                f"lr={self.scheduler.get_lr():.6f}"
            )

            self.writer.add_scalar(f'{self.backbone_name}/Loss/train',    train_loss, epoch)
            self.writer.add_scalar(f'{self.backbone_name}/Loss/val',      val_loss,   epoch)
            self.writer.add_scalar(f'{self.backbone_name}/F1/val_macro',  macro_f1,   epoch)
            self.writer.add_scalar(f'{self.backbone_name}/BalAcc/val',    bal_acc,    epoch)
            self.writer.add_scalar(f'{self.backbone_name}/LR',            self.scheduler.get_lr(), epoch)

            # Best checkpoint on macro-F1
            if macro_f1 > self.best_val_f1:
                self.best_val_f1 = macro_f1
                self._save(epoch, is_best=True)
                log.info(f"  [NEW BEST] macro-F1={self.best_val_f1:.4f}")

            # Periodic checkpoint
            if (epoch + 1) % self.save_freq == 0:
                self._save(epoch)

            if self.es(macro_f1):
                log.info(f"Early stopping at epoch {epoch+1}")
                break

        log.info(f"Training complete. Best val macro-F1: {self.best_val_f1:.4f}")
        self.writer.close()
        self._save_metrics()

    def _save(self, epoch, is_best=False):
        ckpt = {
            'epoch':       epoch + 1,
            'model':       self.model.state_dict(),
            'optimizer':   self.optimizer.state_dict(),
            'best_val_f1': self.best_val_f1,
            'train_losses':self.train_losses,
            'val_losses':  self.val_losses,
            'val_f1s':     self.val_f1s,
        }
        name = 'best_model.pth' if is_best else f'ckpt_epoch_{epoch+1:03d}.pth'
        torch.save(ckpt, self.checkpoint_dir / name)

    def _save_metrics(self):
        path = self.checkpoint_dir / 'training_metrics.json'
        with open(path, 'w') as f:
            json.dump({
                'backbone':     self.backbone_name,
                'train_losses': self.train_losses,
                'val_losses':   self.val_losses,
                'val_f1s':      self.val_f1s,
                'best_val_f1':  self.best_val_f1,
            }, f, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def train_phase1(backbone: str, config_path: str):
    """
    Train a single backbone for Phase 1.
    backbone: 'resnet50' or 'efficientnet_b3'
    """
    from src.models.backbones import build_model

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    p1 = cfg['phase_1']

    # GPU memory cap
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85, device=0)
        log.info("GPU memory cap: 85%")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Device: {device}")

    # Image dir from registry (phase_1 only)
    isic_train_dir = get_isic_train_image_dir()

    image_size = 224 if backbone == 'resnet50' else 300

    train_csv = str(ROOT / "data/processed/isic_train.csv")
    val_csv   = str(ROOT / "data/processed/isic_val.csv")

    train_loader = build_dataloader(
        train_csv, [isic_train_dir], image_size,
        p1['batch_size'], 'train', num_workers=2
    )
    val_loader = build_dataloader(
        val_csv, [isic_train_dir], image_size,
        p1['batch_size'], 'val', num_workers=2
    )

    model     = build_model(backbone, num_classes=8, pretrained=True)
    criterion = build_loss(train_csv, device)
    optimizer = optim.AdamW(model.parameters(), lr=p1['lr'], weight_decay=p1['weight_decay'])
    scheduler = WarmupCosine(optimizer, p1['lr'], p1['warmup_epochs'], p1['epochs'])

    checkpoint_dir = ROOT / f"checkpoints/phase_1/{backbone}"
    log_dir        = ROOT / f"outputs/logs/phase_1_{backbone}"
    log_dir.mkdir(parents=True, exist_ok=True)

    info = model.info()
    log.info(f"Model: {info}")

    trainer = Trainer(
        model, train_loader, val_loader,
        criterion, optimizer, scheduler,
        p1, device, backbone,
        checkpoint_dir, log_dir,
    )
    trainer.train()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/projects/final_year_project")
    backbone = sys.argv[1] if len(sys.argv) > 1 else "resnet50"
    train_phase1(backbone, "D:/projects/final_year_project/configs/phase1_config.yaml")
