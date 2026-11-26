"""
Phase 1 Baseline Model - Implementation Plan §3.1
Single-modality ResNet-50 trained on ISIC 2019 images.

Architecture:
- Backbone: ResNet-50 (pretrained on ImageNet)
- Input: 224×224 RGB images
- Output: 9 classes (MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK)
- Head: Fully connected layer with dropout for regularization
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional, Dict


class Phase1Model(nn.Module):
    """ResNet-50 baseline model for Phase 1 (image-only)"""
    
    def __init__(self, 
                 num_classes: int = 9,
                 pretrained: bool = True,
                 dropout: float = 0.3,
                 freeze_backbone: bool = False):
        """
        Args:
            num_classes: Number of output classes (9 for ISIC 2019)
            pretrained: Load pretrained ImageNet weights
            dropout: Dropout rate in classification head
            freeze_backbone: Freeze backbone weights initially
        """
        super(Phase1Model, self).__init__()
        
        self.num_classes = num_classes
        
        # Load ResNet-50 backbone
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Get feature dimension from backbone
        in_features = self.backbone.fc.in_features  # 2048 for ResNet-50
        
        # Replace classification head
        self.backbone.fc = nn.Identity()  # Remove default head
        
        # Custom classification head with dropout
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
        
        # Initialize head weights
        self._init_head_weights()
        
        # Optionally freeze backbone
        if freeze_backbone:
            self.freeze_backbone()
    
    def _init_head_weights(self):
        """Initialize classification head weights"""
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def freeze_backbone(self):
        """Freeze all backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_backbone_layers(self, num_layers: int = 3):
        """
        Freeze first N layers of backbone
        
        Args:
            num_layers: Number of layers to freeze (1-4 for ResNet-50)
        """
        layers = [self.backbone.layer1, self.backbone.layer2, self.backbone.layer3, self.backbone.layer4]
        
        for i, layer in enumerate(layers):
            if i < num_layers:
                for param in layer.parameters():
                    param.requires_grad = False
            else:
                for param in layer.parameters():
                    param.requires_grad = True
    
    def get_backbone_params(self):
        """Get backbone parameters for optimization"""
        return self.backbone.parameters()
    
    def get_head_params(self):
        """Get head parameters for optimization"""
        return self.head.parameters()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Backbone
        features = self.backbone(x)  # (batch_size, 2048)
        
        # Classification head
        logits = self.head(features)  # (batch_size, num_classes)
        
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from backbone (for Phase 2 transfer learning)
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            Features of shape (batch_size, 2048)
        """
        return self.backbone(x)
    
    def get_model_info(self) -> Dict[str, any]:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model': 'Phase1Model (ResNet-50)',
            'num_classes': self.num_classes,
            'input_size': (3, 224, 224),
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'backbone_frozen': not self.backbone.layer1[0].conv1.weight.requires_grad,
        }


class Phase1ModelWithAuxOutput(nn.Module):
    """ResNet-50 with auxiliary outputs for intermediate supervision (optional)"""
    
    def __init__(self, 
                 num_classes: int = 9,
                 pretrained: bool = True,
                 dropout: float = 0.3,
                 aux_weight: float = 0.3):
        """
        Args:
            num_classes: Number of output classes
            pretrained: Load pretrained ImageNet weights
            dropout: Dropout rate
            aux_weight: Weight for auxiliary loss during training
        """
        super(Phase1ModelWithAuxOutput, self).__init__()
        
        self.num_classes = num_classes
        self.aux_weight = aux_weight
        
        # Load ResNet-50 backbone
        backbone = models.resnet50(pretrained=pretrained)
        
        # Split backbone: layer1-3 and layer4
        self.feature_extractor = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )
        
        self.final_layer = backbone.layer4
        
        # Main classification head
        self.main_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
        
        # Auxiliary classification head (from layer3)
        self.aux_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            return_aux: If True, return both main and auxiliary outputs
        
        Returns:
            If return_aux=False: Main logits (batch_size, num_classes)
            If return_aux=True: Tuple of (main_logits, aux_logits)
        """
        # Feature extraction
        x = self.feature_extractor(x)
        
        # Auxiliary output from intermediate layer
        if return_aux:
            aux_logits = self.aux_head(x)
        
        # Final layer
        x = self.final_layer(x)
        
        # Main output
        main_logits = self.main_head(x)
        
        if return_aux:
            return main_logits, aux_logits
        else:
            return main_logits


def create_phase1_model(num_classes: int = 9, 
                       pretrained: bool = True,
                       dropout: float = 0.3,
                       aux_output: bool = False) -> nn.Module:
    """
    Factory function to create Phase 1 model
    
    Args:
        num_classes: Number of output classes
        pretrained: Load pretrained ImageNet weights
        dropout: Dropout rate
        aux_output: Use auxiliary output variant
    
    Returns:
        PyTorch model
    """
    if aux_output:
        return Phase1ModelWithAuxOutput(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        )
    else:
        return Phase1Model(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        )


if __name__ == "__main__":
    # Test the model
    print("Creating Phase 1 model...")
    model = Phase1Model(num_classes=9, pretrained=True, dropout=0.3)
    
    # Print model info
    info = model.get_model_info()
    print("\nModel Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    x = torch.randn(4, 3, 224, 224)  # Batch of 4 images
    
    # CPU forward pass
    print("  Forward pass (CPU)...")
    output = model(x)
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    # GPU forward pass (if available)
    if torch.cuda.is_available():
        print("\n  Forward pass (GPU)...")
        model = model.cuda()
        x = x.cuda()
        output = model(x)
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    # Test with auxiliary output
    print("\nTesting auxiliary output variant...")
    model_aux = Phase1ModelWithAuxOutput(num_classes=9, pretrained=True)
    x = torch.randn(4, 3, 224, 224)
    main_logits, aux_logits = model_aux(x, return_aux=True)
    print(f"  Main logits shape: {main_logits.shape}")
    print(f"  Aux logits shape: {aux_logits.shape}")
    
    print("\n✓ Model test successful!")
