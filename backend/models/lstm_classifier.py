"""
LSTM Classifier
Temporal sequence model for violence detection using LSTM networks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

class LSTMClassifier(nn.Module):
    """
    LSTM-based classifier for temporal violence detection.
    
    Architecture:
    - Input: Sequence of ResNet50 features (sequence_length, batch_size, feature_dim)
    - Bidirectional LSTM layers
    - Attention mechanism (optional)
    - Fully connected classifier
    
    This model captures temporal dependencies in video sequences,
    making it more effective than frame-level FCN for violence detection.
    """
    
    def __init__(self, input_dim: int = 2048, hidden_dim: int = 256,
                 num_layers: int = 2, num_classes: int = 2,
                 dropout_rate: float = 0.5, bidirectional: bool = True,
                 use_attention: bool = True):
        """
        Initialize LSTM classifier.
        
        Args:
            input_dim: Input feature dimension (ResNet50: 2048)
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            num_classes: Number of output classes
            dropout_rate: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            use_attention: Whether to use attention mechanism
        """
        super(LSTMClassifier, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention mechanism
        if use_attention:
            lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
            self.attention = nn.Sequential(
                nn.Linear(lstm_output_dim, lstm_output_dim // 2),
                nn.Tanh(),
                nn.Linear(lstm_output_dim // 2, 1)
            )
        
        # Classifier
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through LSTM network.
        
        Args:
            x: Input sequence (batch_size, sequence_length, input_dim)
        
        Returns:
            Logits (batch_size, num_classes)
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        # lstm_out: (batch_size, sequence_length, hidden_dim * num_directions)
        
        if self.use_attention:
            # Apply attention mechanism
            attention_weights = self.attention(lstm_out)  # (batch_size, seq_len, 1)
            attention_weights = F.softmax(attention_weights, dim=1)
            
            # Weighted sum of LSTM outputs
            attended_output = torch.sum(attention_weights * lstm_out, dim=1)
            # (batch_size, hidden_dim * num_directions)
        else:
            # Use last hidden state
            if self.bidirectional:
                # Concatenate forward and backward hidden states
                forward_hidden = hidden[-2]
                backward_hidden = hidden[-1]
                attended_output = torch.cat([forward_hidden, backward_hidden], dim=1)
            else:
                attended_output = hidden[-1]
        
        # Classification
        logits = self.classifier(attended_output)
        return logits
    
    def predict(self, x: torch.Tensor) -> tuple:
        """
        Make prediction with confidence scores.
        
        Args:
            x: Input sequence (batch_size, sequence_length, input_dim)
        
        Returns:
            Tuple of (predictions, probabilities, confidence)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            confidence, predictions = torch.max(probabilities, dim=1)
        
        return predictions, probabilities, confidence
    
    def get_violence_probability(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability of violence class.
        
        Args:
            x: Input sequence (batch_size, sequence_length, input_dim)
        
        Returns:
            Violence probability (batch_size,)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            violence_prob = probabilities[:, 1]
        
        return violence_prob

