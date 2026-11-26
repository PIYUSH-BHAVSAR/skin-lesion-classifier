"""
Evaluation Metrics - Implementation Plan §5
Computes comprehensive metrics: accuracy, balanced accuracy, precision, recall, F1, AUC-ROC, sensitivity, specificity, confusion matrix.

Features:
- Per-class and macro/micro averaging
- Threshold optimization
- Confusion matrix visualization
- Classification reports
- ROC curve computation
"""

import numpy as np
import torch
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging

logger = logging.getLogger(__name__)


class MetricsComputer:
    """Compute comprehensive evaluation metrics"""
    
    def __init__(self, num_classes: int = 9, class_names: Optional[List[str]] = None):
        """
        Args:
            num_classes: Number of classes
            class_names: List of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Metric storage
        self.predictions = []
        self.logits = []
        self.targets = []
        self.image_ids = []
    
    def reset(self):
        """Reset metric storage"""
        self.predictions = []
        self.logits = []
        self.targets = []
        self.image_ids = []
    
    def update(self, logits: torch.Tensor, targets: torch.Tensor, 
               image_ids: Optional[List[str]] = None):
        """
        Update metrics with batch results
        
        Args:
            logits: Model logits (batch_size, num_classes)
            targets: Ground truth labels (batch_size)
            image_ids: Optional image IDs for traceability
        """
        # Convert to numpy
        logits_np = logits.detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()
        
        # Get predictions
        predictions_np = np.argmax(logits_np, axis=1)
        
        # Store
        self.logits.extend(logits_np)
        self.predictions.extend(predictions_np)
        self.targets.extend(targets_np)
        
        if image_ids is not None:
            self.image_ids.extend(image_ids)
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute all metrics
        
        Returns:
            Dictionary with all computed metrics
        """
        if len(self.predictions) == 0:
            raise ValueError("No predictions stored. Call update() first.")
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        logits = np.array(self.logits)
        
        metrics = {}
        
        # Overall accuracy
        metrics['accuracy'] = float(accuracy_score(targets, predictions))
        metrics['balanced_accuracy'] = float(balanced_accuracy_score(targets, predictions))
        
        # Macro/micro averages
        metrics['precision_macro'] = float(precision_score(targets, predictions, average='macro', zero_division=0))
        metrics['precision_micro'] = float(precision_score(targets, predictions, average='micro', zero_division=0))
        metrics['recall_macro'] = float(recall_score(targets, predictions, average='macro', zero_division=0))
        metrics['recall_micro'] = float(recall_score(targets, predictions, average='micro', zero_division=0))
        metrics['f1_macro'] = float(f1_score(targets, predictions, average='macro', zero_division=0))
        metrics['f1_micro'] = float(f1_score(targets, predictions, average='micro', zero_division=0))
        
        # Per-class metrics
        precision_per_class = precision_score(targets, predictions, average=None, zero_division=0)
        recall_per_class = recall_score(targets, predictions, average=None, zero_division=0)
        f1_per_class = f1_score(targets, predictions, average=None, zero_division=0)
        
        metrics['per_class_metrics'] = {}
        for i, class_name in enumerate(self.class_names):
            if i < len(precision_per_class):
                metrics['per_class_metrics'][class_name] = {
                    'precision': float(precision_per_class[i]),
                    'recall': float(recall_per_class[i]),
                    'f1': float(f1_per_class[i]),
                    'support': int(np.sum(targets == i))
                }
        
        # AUC-ROC (one-vs-rest)
        try:
            targets_bin = label_binarize(targets, classes=range(self.num_classes))
            roc_auc_scores = []
            for i in range(self.num_classes):
                try:
                    score = roc_auc_score(targets_bin[:, i], logits[:, i])
                    roc_auc_scores.append(score)
                except:
                    roc_auc_scores.append(np.nan)
            
            metrics['auc_roc_macro'] = float(np.nanmean(roc_auc_scores))
            metrics['auc_roc_per_class'] = {
                self.class_names[i]: float(score) 
                for i, score in enumerate(roc_auc_scores)
            }
        except Exception as e:
            logger.warning(f"Could not compute AUC-ROC: {e}")
            metrics['auc_roc_macro'] = None
            metrics['auc_roc_per_class'] = {}
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions, labels=range(self.num_classes))
        metrics['confusion_matrix'] = cm.tolist()
        
        # Sensitivity and specificity per class
        metrics['per_class_sensitivity_specificity'] = {}
        for i in range(self.num_classes):
            TP = cm[i, i]
            FP = np.sum(cm[:, i]) - TP
            FN = np.sum(cm[i, :]) - TP
            TN = np.sum(cm) - TP - FP - FN
            
            sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
            specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
            
            metrics['per_class_sensitivity_specificity'][self.class_names[i]] = {
                'sensitivity': float(sensitivity),
                'specificity': float(specificity),
            }
        
        return metrics
    
    def get_classification_report(self) -> str:
        """Get sklearn classification report"""
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        return classification_report(
            targets, predictions,
            target_names=self.class_names,
            digits=4
        )
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix"""
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        return confusion_matrix(targets, predictions, labels=range(self.num_classes))
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None) -> None:
        """Plot confusion matrix"""
        cm = self.get_confusion_matrix()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix: {save_path}")
        
        plt.close()
    
    def plot_roc_curves(self, save_path: Optional[str] = None) -> None:
        """Plot ROC curves"""
        targets = np.array(self.targets)
        logits = np.array(self.logits)
        
        try:
            targets_bin = label_binarize(targets, classes=range(self.num_classes))
            
            fig, axes = plt.subplots(3, 3, figsize=(15, 15))
            axes = axes.flatten()
            
            for i in range(self.num_classes):
                fpr, tpr, _ = roc_curve(targets_bin[:, i], logits[:, i])
                roc_auc = auc(fpr, tpr)
                
                ax = axes[i]
                ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
                ax.plot([0, 1], [0, 1], 'k--', label='Random')
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title(f'ROC Curve: {self.class_names[i]}')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Saved ROC curves: {save_path}")
            
            plt.close()
        except Exception as e:
            logger.warning(f"Could not plot ROC curves: {e}")


class Evaluator:
    """Complete evaluation pipeline"""
    
    def __init__(self, 
                 model: torch.nn.Module,
                 test_loader,
                 device: torch.device = None,
                 class_names: Optional[List[str]] = None,
                 results_dir: str = 'results/'):
        """
        Args:
            model: PyTorch model
            test_loader: Test DataLoader
            device: torch.device
            class_names: List of class names
            results_dir: Directory to save results
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = class_names or [f"Class_{i}" for i in range(9)]
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_computer = MetricsComputer(
            num_classes=len(self.class_names),
            class_names=self.class_names
        )
    
    def evaluate(self) -> Dict[str, any]:
        """
        Evaluate model on test set
        
        Returns:
            Dictionary with all evaluation results
        """
        logger.info("Starting evaluation...")
        
        self.model.eval()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                image_ids = batch.get('image_id', [])
                
                # Forward pass
                logits = self.model(images)
                
                # Update metrics
                self.metrics_computer.update(logits, labels, image_ids)
                
                if (batch_idx + 1) % 10 == 0:
                    logger.info(f"Processed {(batch_idx + 1) * len(images)} samples")
        
        # Compute metrics
        metrics = self.metrics_computer.compute_metrics()
        
        # Print classification report
        logger.info("\nClassification Report:")
        logger.info(self.metrics_computer.get_classification_report())
        
        # Save metrics
        self._save_metrics(metrics)
        
        # Plot visualizations
        self._plot_visualizations()
        
        logger.info("Evaluation completed!")
        
        return metrics
    
    def _save_metrics(self, metrics: Dict):
        """Save metrics to JSON"""
        output_path = self.results_dir / 'metrics.json'
        
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Saved metrics: {output_path}")
        
        # Print summary
        print("\n" + "="*80)
        print("EVALUATION RESULTS")
        print("="*80)
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        print(f"F1 Score (macro): {metrics['f1_macro']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (macro): {metrics['recall_macro']:.4f}")
        if metrics.get('auc_roc_macro'):
            print(f"AUC-ROC (macro): {metrics['auc_roc_macro']:.4f}")
        print("="*80 + "\n")
    
    def _plot_visualizations(self):
        """Generate visualization plots"""
        cm_path = self.results_dir / 'confusion_matrix.png'
        roc_path = self.results_dir / 'roc_curves.png'
        
        self.metrics_computer.plot_confusion_matrix(save_path=str(cm_path))
        self.metrics_computer.plot_roc_curves(save_path=str(roc_path))


if __name__ == "__main__":
    """
    Real evaluation runner - loads best_model.pth and evaluates on test set.
    Run: python src/evaluation/metrics.py
    """
    import sys
    sys.path.insert(0, "d:/projects/final_year_project")

    from src.models.phase1_model import create_phase1_model
    from src.data.data_loader import DataLoaderFactory

    PROJECT_DIR = "d:/projects/final_year_project"
    CHECKPOINT   = f"{PROJECT_DIR}/checkpoints/phase_1/best_model.pth"
    CONFIG_DATA  = f"{PROJECT_DIR}/configs/data_config.yaml"
    TEST_CSV     = f"{PROJECT_DIR}/data/processed/test_split.csv"
    RESULTS_DIR  = f"{PROJECT_DIR}/results/phase_1/"

    CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC', 'UNK']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print("Loading model from checkpoint...")
    model = create_phase1_model(num_classes=9, pretrained=False, dropout=0.3)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    # Create test DataLoader
    print("Creating test DataLoader...")
    factory = DataLoaderFactory(CONFIG_DATA, PROJECT_DIR)
    test_loader = factory.create_dataloader(
        split_csv=TEST_CSV,
        batch_size=32,
        phase='test',
        image_size=224,
        num_workers=2
    )

    # Run evaluation
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        class_names=CLASS_NAMES,
        results_dir=RESULTS_DIR
    )

    evaluator.evaluate()
