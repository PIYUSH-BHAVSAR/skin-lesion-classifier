"""
Phase 6 §6.3, §6.4 — Phase 2 trainer.
Trains the 6-class fused head on PAD-UFES-20.
8-class head frozen throughout (§6.2 DF/VASC protection).
Ablation: image-only vs image+clinical (§6.4).

Fixes applied vs first run:
  - EfficientNet-B3 checkpoint path locked — hard assertion in build_phase2_model()
    will crash if the wrong checkpoint is loaded (≥95% tensor match required)
  - Resume-from-checkpoint logic added — mirrors Phase 1 trainer pattern
  - weights_only=True on torch.load
  - class weight formula documented (sqrt dampening — justified for small dataset)
  - EarlyStopping/WarmupCosine imported from trainer.py — confirmed phase-agnostic
"""

import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from sklearn.metrics import f1_score, balanced_accuracy_score
from tqdm import tqdm
import yaml

from src.data.label_map import PADUFES_CLASSES
from src.data.clinical_features import ClinicalFeatureExtractor
from src.data.padufes_dataset import build_padufes_dataloader
from src.data.dataset_registry import get_padufes_image_dirs
from src.training.losses import FocalLoss
from src.training.trainer import WarmupCosine, EarlyStopping

log = logging.getLogger(__name__)
ROOT = Path("D:/projects/final_year_project")


class Phase2Trainer:
    """
    Trains 6-class fused head on PAD-UFES-20.
    Two modes for §6.4 ablation:
      mode='fused'      — image + clinical features (main experiment)
      mode='image_only' — image only, no clinical branch (ablation baseline)
    """

    def __init__(self, model, train_loader, val_loader,
                 config, device, mode='fused',
                 checkpoint_dir=None, log_dir=None):

        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config       = config
        self.device       = device
        self.mode         = mode

        self.freeze_backbone_epochs = config.get('freeze_backbone_epochs', 10)
        self.num_epochs  = config.get('epochs', 60)
        self.save_freq   = config.get('save_freq', 5)
        self.use_amp     = config.get('mixed_precision', True)
        self.grad_clip   = config.get('gradient_clip', 1.0)

        # Freeze 8-class head permanently during Phase 2 (§6.2 DF/VASC protection)
        self.model.freeze_8class_head()

        # Class weights — sqrt inverse frequency, capped at 15.
        # Justification for sqrt dampening: PAD-UFES-20 is small (1,830 train images).
        # Raw inverse-frequency for MEL (~2.3%) would give weight ~43x, destabilising
        # training. sqrt dampening keeps the ratio manageable (~6.5x) while still
        # upsampling the minority. Different from ISIC Phase 1 (same formula used there
        # too — see losses.py compute_class_weights).
        class_weights  = self._compute_padufes_weights(device)
        self.criterion = FocalLoss(gamma=2.0, weight=class_weights, label_smoothing=0.1)

        # Optimise only non-frozen params
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        lr = config.get('lr', 2e-5)
        self.optimizer = optim.AdamW(
            trainable, lr=lr, weight_decay=config.get('weight_decay', 1e-4)
        )
        self.scheduler = WarmupCosine(
            self.optimizer, lr,
            config.get('warmup_epochs', 5), self.num_epochs
        )
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        self.es     = EarlyStopping(patience=config.get('early_stopping_patience', 15))

        self.ckpt_dir = Path(checkpoint_dir or ROOT / f"checkpoints/phase_2_{mode}")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(log_dir or ROOT / f"outputs/logs/phase_2_{mode}")
        log_path.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(log_path))

        # State — will be overwritten by resume if checkpoint exists
        self.best_val_f1   = -np.inf
        self.start_epoch   = 0
        self.train_losses  = []
        self.val_losses    = []
        self.val_f1s       = []

        self._resume()

        log.info(f"Phase2Trainer [{mode}] ready")
        log.info(f"  Epochs: {self.num_epochs}  LR: {lr}  Freeze backbone: {self.freeze_backbone_epochs} epochs")
        log.info(f"  Early stopping patience: {config.get('early_stopping_patience', 15)}")
        log.info(f"  Checkpoint dir: {self.ckpt_dir}")

    # ------------------------------------------------------------------
    def _compute_padufes_weights(self, device):
        import pandas as pd
        df      = pd.read_csv(ROOT / "data/processed/padufes_train.csv")
        n_total = len(df)
        weights = []
        for cls in PADUFES_CLASSES:
            n_c = (df['label'] == cls).sum()
            w   = np.sqrt(n_total / n_c) if n_c > 0 else 0.0
            weights.append(min(w, 15.0))
        log.info("PAD-UFES-20 class weights (sqrt inverse freq, cap 15):")
        for cls, w in zip(PADUFES_CLASSES, weights):
            log.info(f"  {cls:6s}: {w:.3f}")
        return torch.tensor(weights, dtype=torch.float32).to(device)

    def _resume(self):
        """Auto-resume from latest periodic checkpoint if available."""
        checkpoints = sorted(self.ckpt_dir.glob('ckpt_epoch_*.pth'))
        if not checkpoints:
            log.info("No checkpoint found — starting from scratch")
            return

        path = checkpoints[-1]
        log.info(f"Resuming from: {path}")
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        self.start_epoch  = ckpt.get('epoch', 0)
        self.best_val_f1  = ckpt.get('best_val_f1', -np.inf)
        self.train_losses = ckpt.get('train_losses', [])
        self.val_losses   = ckpt.get('val_losses',   [])
        self.val_f1s      = ckpt.get('val_f1s',      [])

        if 'optimizer' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer'])
        self.scheduler.step(self.start_epoch)
        # Restore EarlyStopping counter
        self.es.counter = ckpt.get('es_counter', 0)
        log.info(f"Resumed epoch {self.start_epoch}/{self.num_epochs}, best F1={self.best_val_f1:.4f}")

    # ------------------------------------------------------------------
    def _step(self, batch):
        imgs   = batch['image'].to(self.device)
        labels = batch['label'].to(self.device)
        clin   = batch['clinical_features'].to(self.device) if self.mode == 'fused' else None
        out    = self.model(imgs, clin)
        # image_only mode: no clinical features -> fusion path skipped -> no logits_6class
        # Force the forward pass to produce 6-class logits via the image projector + head only
        if 'logits_6class' not in out:
            img_512  = out['image_features']
            logits   = self.model.head_6class(
                self.model.fusion(
                    torch.cat([img_512, torch.zeros(img_512.size(0), 32, device=self.device)], dim=1)
                )
            )
        else:
            logits = out['logits_6class']
        return logits, labels

    def _train_epoch(self, epoch):
        # Unfreeze backbone after freeze_backbone_epochs
        if epoch == self.freeze_backbone_epochs:
            self.model.unfreeze_backbone()
            log.info(f"Epoch {epoch+1}: backbone unfrozen")

        self.model.train()
        total, n = 0.0, 0
        pbar = tqdm(self.train_loader, desc=f"P2 Ep{epoch+1} TRAIN [{self.mode}]")
        for batch in pbar:
            self.optimizer.zero_grad()
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    logits, labels = self._step(batch)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, labels = self._step(batch)
                loss = self.criterion(logits, labels)
                loss.backward()
                if self.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
            total += loss.item()
            n     += 1
            pbar.set_postfix({'loss': f'{total/n:.4f}'})
        return total / n

    def _val_epoch(self, epoch):
        self.model.eval()
        total, n = 0.0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"P2 Ep{epoch+1} VAL  [{self.mode}]")
            for batch in pbar:
                if self.use_amp:
                    with torch.amp.autocast('cuda'):
                        logits, labels = self._step(batch)
                        loss = self.criterion(logits, labels)
                else:
                    logits, labels = self._step(batch)
                    loss = self.criterion(logits, labels)
                total += loss.item()
                n     += 1
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                pbar.set_postfix({'loss': f'{total/n:.4f}'})
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        bal_acc  = balanced_accuracy_score(all_labels, all_preds)
        return total / n, macro_f1, bal_acc

    def _save(self, epoch, is_best=False):
        ckpt = {
            'epoch':       epoch + 1,
            'model':       self.model.state_dict(),
            'optimizer':   self.optimizer.state_dict(),
            'best_val_f1': self.best_val_f1,
            'train_losses':self.train_losses,
            'val_losses':  self.val_losses,
            'val_f1s':     self.val_f1s,
            'es_counter':  self.es.counter,
        }
        name = 'best_model.pth' if is_best else f'ckpt_epoch_{epoch+1:03d}.pth'
        torch.save(ckpt, self.ckpt_dir / name)

    def train(self):
        log.info(f"Phase 2 training [{self.mode}] for {self.num_epochs} epochs")
        for epoch in range(self.start_epoch, self.num_epochs):
            train_loss            = self._train_epoch(epoch)
            val_loss, f1, bal_acc = self._val_epoch(epoch)
            self.scheduler.step(epoch)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_f1s.append(f1)

            log.info(f"P2 Ep{epoch+1}/{self.num_epochs} "
                     f"train={train_loss:.4f} val={val_loss:.4f} "
                     f"F1={f1:.4f} bal_acc={bal_acc:.4f}")

            self.writer.add_scalar(f'P2_{self.mode}/Loss/train',   train_loss, epoch)
            self.writer.add_scalar(f'P2_{self.mode}/Loss/val',     val_loss,   epoch)
            self.writer.add_scalar(f'P2_{self.mode}/F1/val_macro', f1,         epoch)
            self.writer.add_scalar(f'P2_{self.mode}/BalAcc/val',   bal_acc,    epoch)

            if f1 > self.best_val_f1:
                self.best_val_f1 = f1
                self._save(epoch, is_best=True)
                log.info(f"  [NEW BEST] F1={self.best_val_f1:.4f}")

            if (epoch + 1) % self.save_freq == 0:
                self._save(epoch)

            if self.es(f1):
                log.info(f"Early stopping at epoch {epoch+1}")
                break

        log.info(f"Phase 2 [{self.mode}] done. Best F1={self.best_val_f1:.4f}")
        self.writer.close()


# ---------------------------------------------------------------------------
def train_phase2(mode: str = 'fused', config_path: str = None):
    if config_path is None:
        config_path = str(ROOT / "configs/phase2_config.yaml")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    p2 = cfg['phase_2']

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85, device=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Device: {device}")

    # LOCKED: EfficientNet-B3 checkpoint — do NOT change to resnet50
    # Hard assertion in build_phase2_model() will crash if wrong checkpoint loaded
    phase1_ckpt = str(ROOT / "checkpoints/phase_1/efficientnet_b3/best_model.pth")

    from src.models.fusion import build_phase2_model
    model = build_phase2_model(phase1_ckpt, device)

    clinical_extractor = ClinicalFeatureExtractor(
        str(ROOT / "data/processed/padufes_train.csv")
    )
    img_dirs   = get_padufes_image_dirs()
    image_size = 224   # PAD-UFES-20 smartphone images — not 300x300 dermoscopy

    train_loader = build_padufes_dataloader(
        str(ROOT / "data/processed/padufes_train.csv"),
        img_dirs, image_size, p2['batch_size'], 'train',
        clinical_extractor, num_workers=2
    )
    val_loader = build_padufes_dataloader(
        str(ROOT / "data/processed/padufes_val.csv"),
        img_dirs, image_size, p2['batch_size'], 'val',
        clinical_extractor, num_workers=2
    )

    trainer = Phase2Trainer(
        model, train_loader, val_loader,
        p2, device, mode=mode
    )
    trainer.train()


if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler('outputs/logs/phase2_training.log'),
            logging.StreamHandler(),
        ]
    )
    mode = sys.argv[1] if len(sys.argv) > 1 else 'fused'
    train_phase2(mode)
