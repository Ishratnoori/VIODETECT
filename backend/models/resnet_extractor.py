"""
ResNet50 Feature Extractor
Pretrained ResNet50 model for extracting features from video frames.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import numpy as np
from typing import Union

class ResNet50FeatureExtractor(nn.Module):
    """
    ResNet50-based feature extractor for violence detection.
    
    Uses pretrained ResNet50 (ImageNet) and extracts features from
    the last fully connected layer before classification.
    Feature dimension: 2048
    """
    
    def __init__(self, pretrained: bool = True, feature_dim: int = 2048):
        """
        Initialize ResNet50 feature extractor.
        
        Args:
            pretrained: Whether to use pretrained ImageNet weights
            feature_dim: Output feature dimension (ResNet50: 2048)
        """
        super(ResNet50FeatureExtractor, self).__init__()
        
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove the final classification layer
        # Keep layers up to avgpool (before fc layer)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Freeze early layers (optional - can fine-tune)
        # for param in list(self.features.parameters())[:-10]:
        #     param.requires_grad = False
        
        self.feature_dim = feature_dim
        
        # ImageNet normalization
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input frames.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
               or (batch_size, height, width, channels) - will be converted
        
        Returns:
            Feature tensor of shape (batch_size, feature_dim)
        """
        # Handle different input formats
        if x.dim() == 4:
            # If input is (B, H, W, C), convert to (B, C, H, W)
            if x.shape[-1] == 3 or x.shape[-1] == 1:
                x = x.permute(0, 3, 1, 2)
        
        # Normalize if values are in [0, 1] range
        if x.max() <= 1.0:
            x = x * 255.0
        
        # Normalize using ImageNet statistics
        x = x / 255.0
        x = self.normalize(x)
        
        # Extract features
        features = self.features(x)
        
        # Flatten: (batch_size, 2048, 1, 1) -> (batch_size, 2048)
        features = features.view(features.size(0), -1)
        
        return features
    
    def extract_features_batch(self, frames: np.ndarray) -> np.ndarray:
        """
        Extract features from a batch of frames (numpy arrays).
        
        Args:
            frames: Array of frames (N, H, W, C) in RGB format, values [0, 1]
        
        Returns:
            Feature array (N, feature_dim)
        """
        self.eval()
        
        # Convert to tensor
        if isinstance(frames, np.ndarray):
            frames_tensor = torch.FloatTensor(frames)
        else:
            frames_tensor = frames
        
        # Move to device if model is on GPU
        device = next(self.parameters()).device
        frames_tensor = frames_tensor.to(device)
        
        with torch.no_grad():
            features = self.forward(frames_tensor)
        
        return features.cpu().numpy()
    
    def load_pretrained(self, model_path: str):
        """
        Load pretrained weights from file.
        
        Args:
            model_path: Path to saved model weights
        """
        checkpoint = torch.load(model_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.load_state_dict(checkpoint)
        print(f"Loaded pretrained ResNet50 from {model_path}")

