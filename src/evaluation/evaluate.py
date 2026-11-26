"""
Phase 4 §4.5, §4.6 — Evaluation script.
Reports: individual model, TTA, ensemble (ResNet-50 + EfficientNet-B3).
Also used by evaluate_on_isic_test.py for the one-time external validation.
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

from src.data.label_map import TARGET_CLASSES, CLASS_TO_IDX
from src.data.dataset import build_dataloader, SkinDataset, get_val_transforms
from src.evaluation.tta import predict_batch_with_tta, ensemble_predict

ROOT = Path("D:/projects/final_year_project")


def evaluate_model(model, dataloader, device, use_tta=False, image_size=224):
    """Evaluate a single model, with or without TTA."""
    if use_tta:
        probs, labels = predict_batch_with_tta(model, dataloader, image_size, device)
    else:
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                imgs   = batch['image'].to(device)
                labels = batch['label'].numpy()
                logits = model(imgs)
                p      = F.softmax(logits, dim=1).cpu().numpy()
                all_probs.extend(p)
                all_labels.extend(labels)
        probs  = np.array(all_probs)
        labels = np.array(all_labels)

    preds = probs.argmax(axis=1)
    return probs, preds, labels


def compute_metrics(probs, preds, labels, num_classes=8):
    """Compute full metrics suite."""
    metrics = {}
    metrics['accuracy']          = float(accuracy_score(labels, preds))
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(labels, preds))
    metrics['f1_macro']          = float(f1_score(labels, preds, average='macro',  zero_division=0))
    metrics['f1_weighted']       = float(f1_score(labels, preds, average='weighted', zero_division=0))
    metrics['precision_macro']   = float(precision_score(labels, preds, average='macro', zero_division=0))
    metrics['recall_macro']      = float(recall_score(labels, preds, average='macro', zero_division=0))

    # AUC-ROC
    try:
        labels_bin = label_binarize(labels, classes=list(range(num_classes)))
        metrics['auc_roc_macro'] = float(roc_auc_score(labels_bin, probs, average='macro', multi_class='ovr'))
    except Exception:
        metrics['auc_roc_macro'] = None

    # Per-class
    p_pc = precision_score(labels, preds, average=None, zero_division=0, labels=list(range(num_classes)))
    r_pc = recall_score(   labels, preds, average=None, zero_division=0, labels=list(range(num_classes)))
    f_pc = f1_score(       labels, preds, average=None, zero_division=0, labels=list(range(num_classes)))

    metrics['per_class'] = {}
    for i, cls in enumerate(TARGET_CLASSES):
        support = int((labels == i).sum())
        metrics['per_class'][cls] = {
            'precision': float(p_pc[i]),
            'recall':    float(r_pc[i]),
            'f1':        float(f_pc[i]),
            'support':   support,
        }

    metrics['confusion_matrix'] = confusion_matrix(
        labels, preds, labels=list(range(num_classes))
    ).tolist()

    return metrics


def print_metrics(metrics, title=""):
    print(f"\n{'='*70}")
    print(f"{title}")
    print(f"{'='*70}")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"F1 Macro:          {metrics['f1_macro']:.4f}")
    print(f"F1 Weighted:       {metrics['f1_weighted']:.4f}")
    print(f"AUC-ROC Macro:     {metrics.get('auc_roc_macro', 'N/A')}")
    print(f"\n{'Class':<8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>10}")
    print("-"*50)
    for cls, v in metrics['per_class'].items():
        print(f"{cls:<8} {v['precision']:>8.3f} {v['recall']:>8.3f} {v['f1']:>8.3f} {v['support']:>10}")


def plot_confusion_matrix(metrics, title, save_path):
    cm    = np.array(metrics['confusion_matrix'])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=TARGET_CLASSES, yticklabels=TARGET_CLASSES)
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def tune_ensemble_weights(probs_a: np.ndarray, probs_b: np.ndarray,
                           labels: np.ndarray) -> tuple:
    """
    Tune ensemble weight on validation data.
    Searches weight w for: w*probs_b + (1-w)*probs_a
    where b = EfficientNet-B3 (stronger model).
    Returns (best_weight, best_f1).
    """
    best_w   = 0.5
    best_f1  = 0.0
    for w in np.arange(0.0, 1.05, 0.05):
        blended = w * probs_b + (1 - w) * probs_a
        preds   = blended.argmax(axis=1)
        f1      = f1_score(labels, preds, average='macro', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_w  = w
    return round(best_w, 2), round(best_f1, 4)


def print_confusion_breakdown(metrics: dict, focus_classes: list, title: str):
    """
    Print confusion matrix breakdown for specific classes.
    Shows what each focus class is being confused with.
    """
    cm    = np.array(metrics['confusion_matrix'])
    print(f"\n{'='*70}")
    print(f"CONFUSION BREAKDOWN — {title}")
    print(f"{'='*70}")
    for cls in focus_classes:
        if cls not in TARGET_CLASSES:
            continue
        idx       = TARGET_CLASSES.index(cls)
        row       = cm[idx]
        total     = row.sum()
        correct   = cm[idx, idx]
        if total == 0:
            continue
        print(f"\n  {cls} (n={total}, correct={correct}, recall={correct/total:.2%}):")
        confused  = [(TARGET_CLASSES[j], int(row[j]))
                     for j in range(len(TARGET_CLASSES))
                     if j != idx and row[j] > 0]
        confused.sort(key=lambda x: -x[1])
        for conf_cls, count in confused:
            print(f"    -> misclassified as {conf_cls}: {count} ({count/total:.1%})")


def run_full_evaluation(
    resnet_ckpt:   Optional[str],
    effnet_ckpt:   Optional[str],
    val_csv:       str,
    image_dirs:    list,
    results_dir:   str,
    device:        torch.device,
):
    """
    Run evaluation for: ResNet-50, EfficientNet-B3, Weighted Ensemble.
    Each reported with and without TTA.
    Includes confusion breakdown for AK and SCC.
    """
    from src.models.backbones import build_model

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    all_results = {}
    model_probs = {}
    labels      = None

    configs = []
    if resnet_ckpt and Path(resnet_ckpt).exists():
        configs.append(('resnet50', resnet_ckpt, 224))
    if effnet_ckpt and Path(effnet_ckpt).exists():
        configs.append(('efficientnet_b3', effnet_ckpt, 300))

    for backbone, ckpt_path, img_size in configs:
        model = build_model(backbone, num_classes=8, pretrained=False)
        ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        model = model.to(device)

        loader = build_dataloader(val_csv, image_dirs, img_size, 32, 'val', num_workers=2)

        # Without TTA
        probs, preds, labels = evaluate_model(model, loader, device, use_tta=False)
        m = compute_metrics(probs, preds, labels)
        print_metrics(m, f"{backbone} — no TTA")
        plot_confusion_matrix(m, f"{backbone} (no TTA)", results_path / f"cm_{backbone}.png")
        all_results[f"{backbone}_no_tta"] = m
        model_probs[backbone] = probs

        # With TTA
        probs_tta, preds_tta, _ = evaluate_model(model, loader, device,
                                                  use_tta=True, image_size=img_size)
        m_tta = compute_metrics(probs_tta, preds_tta, labels)
        print_metrics(m_tta, f"{backbone} — with TTA")
        plot_confusion_matrix(m_tta, f"{backbone} (TTA)", results_path / f"cm_{backbone}_tta.png")
        all_results[f"{backbone}_tta"] = m_tta
        model_probs[f"{backbone}_tta"] = probs_tta

    # Confusion breakdown for problem classes on best single model
    if 'efficientnet_b3_tta' in all_results:
        print_confusion_breakdown(
            all_results['efficientnet_b3_tta'],
            focus_classes=['AK', 'SCC'],
            title="EfficientNet-B3 + TTA — AK and SCC confusion"
        )

    # Weighted ensemble (tuned on val) — fixes equal-weight drag problem
    if 'resnet50' in model_probs and 'efficientnet_b3' in model_probs:
        print(f"\n{'='*70}")
        print("TUNING ENSEMBLE WEIGHTS on validation data...")

        best_w, best_f1 = tune_ensemble_weights(
            model_probs['resnet50'],
            model_probs['efficientnet_b3'],
            labels
        )
        print(f"Best weight: {best_w:.2f} x EfficientNet + {1-best_w:.2f} x ResNet  (val F1={best_f1:.4f})")

        # Weighted ensemble (no TTA)
        ens_probs = best_w * model_probs['efficientnet_b3'] + \
                    (1 - best_w) * model_probs['resnet50']
        m_ens = compute_metrics(ens_probs, ens_probs.argmax(1), labels)
        print_metrics(m_ens, f"WEIGHTED ENSEMBLE ({best_w:.0%} EffNet + {1-best_w:.0%} ResNet)")
        plot_confusion_matrix(m_ens, "Weighted Ensemble",
                              results_path / "cm_weighted_ensemble.png")
        all_results[f'weighted_ensemble_{best_w}'] = m_ens
        all_results['best_ensemble_weight'] = best_w

        # Weighted ensemble + TTA
        if 'resnet50_tta' in model_probs and 'efficientnet_b3_tta' in model_probs:
            best_w_tta, _ = tune_ensemble_weights(
                model_probs['resnet50_tta'],
                model_probs['efficientnet_b3_tta'],
                labels
            )
            ens_tta = best_w_tta * model_probs['efficientnet_b3_tta'] + \
                      (1 - best_w_tta) * model_probs['resnet50_tta']
            m_ens_tta = compute_metrics(ens_tta, ens_tta.argmax(1), labels)
            print_metrics(m_ens_tta,
                          f"WEIGHTED ENSEMBLE + TTA ({best_w_tta:.0%} EffNet + {1-best_w_tta:.0%} ResNet)")
            plot_confusion_matrix(m_ens_tta, "Weighted Ensemble + TTA",
                                  results_path / "cm_weighted_ensemble_tta.png")
            all_results[f'weighted_ensemble_tta_{best_w_tta}'] = m_ens_tta
            all_results['best_ensemble_tta_weight'] = best_w_tta

    # Save all metrics
    with open(results_path / 'all_metrics.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll metrics saved to {results_path / 'all_metrics.json'}")
    return all_results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/projects/final_year_project")

    from src.data.dataset_registry import get_isic_train_image_dir

    ROOT       = Path("D:/projects/final_year_project")
    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_dirs = [get_isic_train_image_dir()]
    val_csv    = str(ROOT / "data/processed/isic_val.csv")
    results_dir = str(ROOT / "outputs/reports/phase1_eval")

    resnet_ckpt  = str(ROOT / "checkpoints/phase_1/resnet50/best_model.pth")
    effnet_ckpt  = str(ROOT / "checkpoints/phase_1/efficientnet_b3/best_model.pth")

    print("\n" + "="*70)
    print("PHASE 4 §4.5 — Evaluation: Individual + TTA + Ensemble")
    print("="*70)

    results = run_full_evaluation(
        resnet_ckpt=resnet_ckpt,
        effnet_ckpt=effnet_ckpt,
        val_csv=val_csv,
        image_dirs=image_dirs,
        results_dir=results_dir,
        device=device,
    )

    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)
    print(f"{'Model':<35} {'Accuracy':>10} {'Bal Acc':>10} {'F1 Macro':>10} {'AUC-ROC':>10}")
    print("-"*70)
    skip_keys = {'best_ensemble_weight', 'best_ensemble_tta_weight'}
    for name, m in results.items():
        if name in skip_keys or not isinstance(m, dict):
            continue
        acc = m.get('accuracy', 0)
        bal = m.get('balanced_accuracy', 0)
        f1  = m.get('f1_macro', 0)
        auc = m.get('auc_roc_macro') or 0
        print(f"  {name:<33} {acc:>10.4f} {bal:>10.4f} {f1:>10.4f} {auc:>10.4f}")
    print("="*70)
    print(f"\nConfusion matrices and metrics saved to: {results_dir}")
