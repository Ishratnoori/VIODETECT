"""
Fully Connected Network (FCN) Classifier
Baseline frame-level classifier for violence detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class FCNClassifier(nn.Module):
    """
    Fully Connected Network for frame-level violence classification.
    
    Architecture:
    - Input: ResNet50 features (2048 dim)
    - Hidden layers with dropout
    - Binary classification output (violent vs non-violent)
    
    This serves as a baseline model for comparison with
    temporal models (LSTM) and attention models (STN).
    """
    
    def __init__(self, input_dim: int = 2048, hidden_dims: list = [512, 256, 128],
                 num_classes: int = 2, dropout_rate: float = 0.5):
        """
        Initialize FCN classifier.
        
        Args:
            input_dim: Input feature dimension (ResNet50: 2048)
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of output classes (2 for binary)
            dropout_rate: Dropout probability for regularization
        """
        super(FCNClassifier, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Logits (batch_size, num_classes)
        """
        return self.classifier(x)
    
    def predict(self, x: torch.Tensor) -> tuple:
        """
        Make prediction with confidence scores.
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Tuple of (predictions, probabilities, confidence)
            - predictions: Class indices
            - probabilities: Class probabilities
            - confidence: Maximum probability (confidence score)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            confidence, predictions = torch.max(probabilities, dim=1)
        
        return predictions, probabilities, confidence
    
    def get_violence_probability(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability of violence class (class 1).
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Violence probability (batch_size,)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            violence_prob = probabilities[:, 1]  # Class 1 = violent
        
        return violence_prob

