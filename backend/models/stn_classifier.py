"""
Spatial Transformer Network (STN) Classifier
Attention-based model focusing on important regions for violence detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from typing import Tuple

class SpatialTransformer(nn.Module):
    """
    Spatial Transformer Network module.
    
    Learns to identify and focus on important regions in frames
    for violence detection. This attention mechanism helps the model
    focus on relevant areas (e.g., people, actions) rather than
    background noise.
    """
    
    def __init__(self, input_channels: int = 3):
        """
        Initialize Spatial Transformer.
        
        Args:
            input_channels: Number of input channels (RGB: 3)
        """
        super(SpatialTransformer, self).__init__()
        
        # Localization network
        # Maps input to transformation parameters (theta)
        self.localization = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(128, 256, kernel_size=3),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
        )
        
        # Regressor for transformation parameters
        # Outputs 6 parameters for affine transformation
        self.fc_loc = nn.Sequential(
            nn.Linear(256 * 28 * 28, 256),  # Adjust based on input size
            nn.ReLU(True),
            nn.Linear(256, 6)
        )
        
        # Initialize weights/bias for identity transformation
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply spatial transformation.
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
        
        Returns:
            Tuple of (transformed_x, theta)
            - transformed_x: Transformed input
            - theta: Transformation parameters
        """
        # Localization network
        xs = self.localization(x)
        xs = xs.view(xs.size(0), -1)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)
        
        # Apply transformation
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        transformed_x = F.grid_sample(x, grid, align_corners=False)
        
        return transformed_x, theta


class STNClassifier(nn.Module):
    """
    Spatial Transformer Network Classifier.
    
    Combines STN attention mechanism with ResNet50 feature extraction
    and classification. The STN learns to focus on important regions,
    improving violence detection accuracy.
    """
    
    def __init__(self, input_channels: int = 3, feature_dim: int = 2048,
                 num_classes: int = 2, dropout_rate: float = 0.5,
                 use_resnet_features: bool = True):
        """
        Initialize STN classifier.
        
        Args:
            input_channels: Number of input channels (RGB: 3)
            feature_dim: Feature dimension from ResNet50
            num_classes: Number of output classes
            dropout_rate: Dropout probability
            use_resnet_features: Whether to use ResNet50 features
        """
        super(STNClassifier, self).__init__()
        
        self.use_resnet_features = use_resnet_features
        
        # Spatial Transformer Network
        self.stn = SpatialTransformer(input_channels)
        
        # Feature extractor (ResNet50)
        if use_resnet_features:
            import torchvision.models as models
            resnet = models.resnet50(pretrained=True)
            self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
            feature_dim = 2048
        else:
            # Alternative CNN feature extractor
            self.feature_extractor = nn.Sequential(
                nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            feature_dim = 256
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through STN classifier.
        
        Args:
            x: Input frames (batch_size, channels, height, width)
               or (batch_size, height, width, channels) - will be converted
        
        Returns:
            Tuple of (logits, theta)
            - logits: Classification logits (batch_size, num_classes)
            - theta: Transformation parameters (batch_size, 2, 3)
        """
        # Handle different input formats
        if x.dim() == 4:
            if x.shape[-1] == 3 or x.shape[-1] == 1:
                x = x.permute(0, 3, 1, 2)
        
        # Normalize if needed
        if x.max() <= 1.0:
            x = x * 255.0
        x = x / 255.0
        
        # Apply spatial transformation
        transformed_x, theta = self.stn(x)
        
        # Extract features
        features = self.feature_extractor(transformed_x)
        features = features.view(features.size(0), -1)
        
        # Classify
        logits = self.classifier(features)
        
        return logits, theta
    
    def predict(self, x: torch.Tensor) -> tuple:
        """
        Make prediction with confidence scores.
        
        Args:
            x: Input frames (batch_size, channels, height, width)
        
        Returns:
            Tuple of (predictions, probabilities, confidence, theta)
        """
        self.eval()
        with torch.no_grad():
            logits, theta = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            confidence, predictions = torch.max(probabilities, dim=1)
        
        return predictions, probabilities, confidence, theta
    
    def get_violence_probability(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability of violence class.
        
        Args:
            x: Input frames (batch_size, channels, height, width)
        
        Returns:
            Violence probability (batch_size,)
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            violence_prob = probabilities[:, 1]
        
        return violence_prob

