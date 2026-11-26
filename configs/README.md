# Configuration Files Guide

This directory contains YAML configuration files that define parameters for the skin cancer detection pipeline, following the implementation plan §2-5.

## Files

### `data_config.yaml`
Defines all data-related configurations (§2):
- **Paths**: Raw data directories, processed output paths, cache directories
- **Preprocessing**: Image sizes for different phases (224×224, 300×300, 384×384)
- **Augmentation**: Geometric (rotation, flip, scale), color (brightness, contrast), advanced (blur, erasing)
- **Data Loading**: Batch sizes, number of workers, memory pinning
- **Class Weights**: Weighted by inverse class frequency (computed from ISIC 2019)
- **Stratification**: Train/val/test split ratios for ISIC 2019 and PAD-UFES-20

**Key Settings**:
```yaml
data_loading:
  batch_size: 32          # As per implementation plan
  num_workers: 2          # Balanced for 16GB RAM
  pin_memory: true        # Faster GPU transfer

augmentation:
  geometric:
    rotation: 20°
    horizontal_flip: true
  color:
    brightness: ±0.2
    contrast: ±0.2
```

### `training_config.yaml`
Defines training procedures and model architectures (§3-5):

#### Phase 1: Baseline Single-Modality (§3.1)
- **Model**: ResNet-50 (pretrained ImageNet)
- **Input**: 224×224 RGB images
- **Dataset**: ISIC 2019 training set (25,331 images)
- **Epochs**: 40
- **Batch Size**: 32
- **Optimizer**: AdamW with learning rate 0.001
- **Scheduler**: Cosine annealing with 5-epoch warmup
- **Loss**: Cross-entropy with class weights and label smoothing

**Key Settings**:
```yaml
phase_1:
  model:
    backbone: resnet50
    input_size: 224
  training:
    epochs: 40
    batch_size: 32
    learning_rate: 0.001
    scheduler: cosine_annealing
    mixed_precision: true
```

#### Phase 2: Multimodal with Clinical Features (§3.2)
- **Image Encoder**: EfficientNet-B3 (pretrained ImageNet)
- **Input**: 300×300 RGB images + clinical metadata
- **Dataset**: PAD-UFES-20 (2,298 images)
- **Clinical Features**: Age, sex, anatomical site, Fitzpatrick scale, lesion diameter, clinical symptoms (itch, grew, hurt, changed, bleed, elevation)
- **Epochs**: 60
- **Batch Size**: 32
- **Optimizer**: AdamW with learning rate 0.0005 (lower for transfer learning)
- **Transfer Learning**: Load Phase 1 ResNet-50 weights, freeze backbone for 5 epochs
- **Fusion Strategy**: Concatenation of image and clinical features

**Key Settings**:
```yaml
phase_2:
  image_encoder:
    backbone: efficientnet_b3
    input_size: 300
  clinical_encoder:
    features: [age, sex, anatom_site, fitspatrick, diameter_1, diameter_2, itch, grew, hurt, changed, bleed, elevation]
  transfer_learning:
    load_phase_1_checkpoint: true
    freeze_backbone_epochs: 5
```

#### Evaluation (§5)
- **Metrics**: Accuracy, balanced accuracy, precision, recall, F1, AUC-ROC, sensitivity, specificity, confusion matrix
- **Per-class Metrics**: Yes
- **Threshold Optimization**: Grid search over [0.3, 0.4, 0.5, 0.6, 0.7]

## How to Use

### Loading Configuration Files
```python
import yaml

# Load data config
with open('configs/data_config.yaml', 'r') as f:
    data_config = yaml.safe_load(f)

# Access parameters
batch_size = data_config['data_loading']['batch_size']
image_size = data_config['preprocessing']['image_size']['phase_1']
```

### Modifying Configurations
Edit the YAML files directly or override parameters programmatically:
```python
# Override learning rate for Phase 2
training_config['phase_2']['training']['learning_rate'] = 0.0001

# Override augmentation strength
data_config['augmentation']['geometric']['rotation'] = 30
```

### Phase-Specific Configurations
For different experimental phases, create phase-specific copies:
- `data_config_phase1.yaml` - For Phase 1 baseline
- `data_config_phase2.yaml` - For Phase 2 multimodal
- `training_config_ablation.yaml` - For ablation studies

## Key Design Decisions

1. **Batch Size = 32**: Optimal for 6GB RTX 3050 GPU (as per hardware verification)
2. **Mixed Precision Training**: Enabled by default to reduce memory usage and improve speed
3. **Learning Rate Scheduling**: Cosine annealing with warmup for stable convergence
4. **Class Weights**: Inverse frequency to handle class imbalance (NV is 0.35×, MEL is 4.2×)
5. **Image Augmentation**: Multi-level (geometric, color, advanced) to prevent overfitting
6. **Transfer Learning**: Phase 1 ResNet-50 weights → Phase 2 EfficientNet-B3
7. **Patient-Level Stratification**: PAD-UFES-20 split by patient_id to prevent information leakage

## Hardware-Specific Notes

Configured for **Lenovo LOQ with RTX 3050 (6GB VRAM), 16GB RAM, i5-12450HX**:

- **Batch Size 32**: Fits comfortably in 6GB VRAM with mixed precision
- **Mixed Precision**: Saves ~30-40% VRAM and speeds up training
- **num_workers=2**: Balanced for 16GB RAM (avoid excessive prefetching)
- **pin_memory=true**: Faster GPU transfer with available RAM

## Next Steps

1. **§2.4 Data Augmentation**: Run augmentation pipeline using `data_config.yaml`
2. **§3.1 Phase 1 Training**: Train ResNet-50 using `training_config.yaml` [phase_1]
3. **§3.2 Phase 2 Training**: Train EfficientNet-B3 + clinical fusion using `training_config.yaml` [phase_2]
4. **§5 Evaluation**: Compute metrics using evaluation settings

See `implementation_plan.md` for detailed timeline and deliverables.
