"""
Model Manager
Handles model loading, inference, and ensemble predictions.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from models.resnet_extractor import ResNet50FeatureExtractor
from models.fcn_classifier import FCNClassifier
from models.lstm_classifier import LSTMClassifier
from models.stn_classifier import STNClassifier
from config import Config

logger = logging.getLogger(__name__)

class ModelManager:
    """
    Manages all models for violence detection.
    Handles loading, inference, and ensemble predictions.
    """
    
    def __init__(self, device: str = None):
        """
        Initialize model manager.
        
        Args:
            device: 'cuda' or 'cpu'
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Model Manager initialized on device: {self.device}")
        
        # Initialize models
        self.feature_extractor = None
        self.fcn_model = None
        self.lstm_model = None
        self.stn_model = None
        
        self.models_loaded = False
    
    def load_models(self, model_dir: Path = None):
        """
        Load all trained models.
        
        Args:
            model_dir: Directory containing model files
        """
        model_dir = model_dir or Config.MODEL_DIR
        
        try:
            # Load feature extractor
            self.feature_extractor = ResNet50FeatureExtractor(pretrained=True).to(self.device)
            resnet_path = model_dir / 'resnet50_features.pth'
            if resnet_path.exists():
                self.feature_extractor.load_pretrained(str(resnet_path))
            self.feature_extractor.eval()
            
            # Load FCN model
            fcn_path = model_dir / 'fcn_model.pth'
            if fcn_path.exists():
                self.fcn_model = FCNClassifier().to(self.device)
                checkpoint = torch.load(fcn_path, map_location=self.device)
                self.fcn_model.load_state_dict(checkpoint['model_state_dict'])
                self.fcn_model.eval()
                logger.info("FCN model loaded")
            
            # Load LSTM model
            lstm_path = model_dir / 'lstm_model.pth'
            if lstm_path.exists():
                self.lstm_model = LSTMClassifier().to(self.device)
                checkpoint = torch.load(lstm_path, map_location=self.device)
                self.lstm_model.load_state_dict(checkpoint['model_state_dict'])
                self.lstm_model.eval()
                logger.info("LSTM model loaded")
            
            # Load STN model
            stn_path = model_dir / 'stn_model.pth'
            if stn_path.exists():
                self.stn_model = STNClassifier().to(self.device)
                checkpoint = torch.load(stn_path, map_location=self.device)
                self.stn_model.load_state_dict(checkpoint['model_state_dict'])
                self.stn_model.eval()
                logger.info("STN model loaded")
            
            self.models_loaded = True
            logger.info("All models loaded successfully")
        
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            self.models_loaded = False
    
    def predict_fcn(self, frames: np.ndarray) -> Tuple[float, float]:
        """
        Predict using FCN model.
        
        Args:
            frames: Array of frames (N, H, W, C)
        
        Returns:
            Tuple of (violence_probability, confidence)
        """
        if self.fcn_model is None or self.feature_extractor is None:
            return 0.0, 0.0
        
        with torch.no_grad():
            # Extract features
            frames_tensor = torch.FloatTensor(frames).to(self.device)
            features = self.feature_extractor(frames_tensor)
            
            # Average features across frames
            features_mean = features.mean(dim=0, keepdim=True)
            
            # Predict
            violence_prob = self.fcn_model.get_violence_probability(features_mean)
            confidence = violence_prob.item()
        
        return confidence, confidence
    
    def predict_lstm(self, frames: np.ndarray) -> Tuple[float, float]:
        """
        Predict using LSTM model.
        
        Args:
            frames: Array of frames (sequence_length, H, W, C)
        
        Returns:
            Tuple of (violence_probability, confidence)
        """
        if self.lstm_model is None or self.feature_extractor is None:
            return 0.0, 0.0
        
        with torch.no_grad():
            # Extract features
            frames_tensor = torch.FloatTensor(frames).to(self.device)
            features = self.feature_extractor(frames_tensor)
            
            # Reshape for LSTM: (1, sequence_length, feature_dim)
            features = features.unsqueeze(0)
            
            # Predict
            violence_prob = self.lstm_model.get_violence_probability(features)
            confidence = violence_prob.item()
        
        return confidence, confidence
    
    def predict_stn(self, frames: np.ndarray) -> Tuple[float, float]:
        """
        Predict using STN model.
        
        Args:
            frames: Array of frames (N, H, W, C)
        
        Returns:
            Tuple of (violence_probability, confidence)
        """
        if self.stn_model is None:
            return 0.0, 0.0
        
        with torch.no_grad():
            # Use first frame for STN (or average)
            frame = frames[0] if len(frames) > 0 else frames
            frame_tensor = torch.FloatTensor(frame).unsqueeze(0).to(self.device)
            
            # Predict
            violence_prob = self.stn_model.get_violence_probability(frame_tensor)
            confidence = violence_prob.item()
        
        return confidence, confidence
    
    def predict_ensemble(self, frames: np.ndarray, 
                       weights: Dict[str, float] = None) -> Dict:
        """
        Ensemble prediction combining all models.
        
        Args:
            frames: Array of frames
            weights: Dictionary with model weights (default: equal weights)
        
        Returns:
            Dictionary with predictions and confidence
        """
        if weights is None:
            weights = {'fcn': 0.33, 'lstm': 0.34, 'stn': 0.33}
        
        predictions = {}
        total_weight = 0.0
        weighted_sum = 0.0
        
        # FCN prediction
        if self.fcn_model:
            fcn_prob, _ = self.predict_fcn(frames)
            predictions['fcn'] = fcn_prob
            weighted_sum += fcn_prob * weights.get('fcn', 0.33)
            total_weight += weights.get('fcn', 0.33)
        
        # LSTM prediction
        if self.lstm_model:
            lstm_prob, _ = self.predict_lstm(frames)
            predictions['lstm'] = lstm_prob
            weighted_sum += lstm_prob * weights.get('lstm', 0.34)
            total_weight += weights.get('lstm', 0.34)
        
        # STN prediction
        if self.stn_model:
            stn_prob, _ = self.predict_stn(frames)
            predictions['stn'] = stn_prob
            weighted_sum += stn_prob * weights.get('stn', 0.33)
            total_weight += weights.get('stn', 0.33)
        
        # Ensemble prediction
        if total_weight > 0:
            ensemble_prob = weighted_sum / total_weight
        else:
            ensemble_prob = 0.0
        
        return {
            'violence_probability': ensemble_prob,
            'violence_detected': ensemble_prob >= Config.VIOLENCE_THRESHOLD,
            'confidence': ensemble_prob,
            'individual_predictions': predictions,
            'model_used': 'ensemble'
        }

