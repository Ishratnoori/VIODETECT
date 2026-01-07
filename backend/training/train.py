"""
Training Script for Violence Detection Models
Supports training FCN, LSTM, and STN models with early stopping and evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet_extractor import ResNet50FeatureExtractor
from models.fcn_classifier import FCNClassifier
from models.lstm_classifier import LSTMClassifier
from models.stn_classifier import STNClassifier
from training.data_loader import create_dataloaders
from config import Config

class EarlyStopping:
    """
    Early stopping utility to prevent overfitting.
    Stops training when validation loss stops improving.
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
        
        Returns:
            True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class ModelTrainer:
    """
    Trainer class for violence detection models.
    Handles training, validation, and model saving.
    """
    
    def __init__(self, model_type: str = 'fcn', device: str = None):
        """
        Initialize trainer.
        
        Args:
            model_type: 'fcn', 'lstm', or 'stn'
            device: 'cuda' or 'cpu'
        """
        self.model_type = model_type.lower()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize models
        self.feature_extractor = ResNet50FeatureExtractor(pretrained=True).to(self.device)
        self.model = self._create_model().to(self.device)
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            list(self.model.parameters()) + list(self.feature_extractor.parameters()),
            lr=Config.LEARNING_RATE
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def _create_model(self):
        """Create model based on model_type."""
        if self.model_type == 'fcn':
            return FCNClassifier(
                input_dim=Config.RESNET_FEATURE_DIM,
                dropout_rate=Config.DROPOUT_RATE
            )
        elif self.model_type == 'lstm':
            return LSTMClassifier(
                input_dim=Config.RESNET_FEATURE_DIM,
                dropout_rate=Config.DROPOUT_RATE
            )
        elif self.model_type == 'stn':
            return STNClassifier(
                dropout_rate=Config.DROPOUT_RATE
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        self.feature_extractor.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for batch in pbar:
            frames = batch['frames'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.model_type == 'stn':
                # STN processes frames directly
                logits, _ = self.model(frames)
            else:
                # Extract features first
                batch_size, seq_len = frames.shape[:2]
                frames_flat = frames.view(-1, *frames.shape[2:])
                features = self.feature_extractor(frames_flat)
                
                if self.model_type == 'lstm':
                    # Reshape for LSTM: (batch_size, seq_len, feature_dim)
                    features = features.view(batch_size, seq_len, -1)
                    logits = self.model(features)
                else:  # FCN
                    # Use mean of features across sequence
                    features = features.view(batch_size, seq_len, -1)
                    features = features.mean(dim=1)
                    logits = self.model(features)
            
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate model.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        self.feature_extractor.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                frames = batch['frames'].to(self.device)
                labels = batch['label'].to(self.device)
                
                if self.model_type == 'stn':
                    logits, _ = self.model(frames)
                else:
                    batch_size, seq_len = frames.shape[:2]
                    frames_flat = frames.view(-1, *frames.shape[2:])
                    features = self.feature_extractor(frames_flat)
                    
                    if self.model_type == 'lstm':
                        features = features.view(batch_size, seq_len, -1)
                        logits = self.model(features)
                    else:  # FCN
                        features = features.view(batch_size, seq_len, -1)
                        features = features.mean(dim=1)
                        logits = self.model(features)
                
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              epochs: int = 50, save_dir: str = None):
        """
        Main training loop.
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            epochs: Number of epochs
            save_dir: Directory to save models
        """
        save_dir = Path(save_dir) if save_dir else Config.MODEL_DIR
        save_dir.mkdir(parents=True, exist_ok=True)
        
        early_stopping = EarlyStopping(patience=Config.EARLY_STOPPING_PATIENCE)
        
        best_val_acc = 0.0
        
        print(f"\nStarting training for {self.model_type.upper()} model...")
        print(f"Epochs: {epochs}, Device: {self.device}\n")
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model(save_dir, epoch, best_val_acc)
                print(f"✓ Saved best model (Val Acc: {best_val_acc:.2f}%)")
            
            # Early stopping
            if early_stopping(val_loss):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")
        
        # Save training history
        history_path = save_dir / f'{self.model_type}_training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {history_path}")
    
    def save_model(self, save_dir: Path, epoch: int, val_acc: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }
        
        model_path = save_dir / f'{self.model_type}_model.pth'
        torch.save(checkpoint, model_path)


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train violence detection model')
    parser.add_argument('--model', type=str, choices=['fcn', 'lstm', 'stn'],
                       default='fcn', help='Model type to train')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Dataset directory')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Create dataloaders
    print("Loading dataset...")
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_split=Config.VALIDATION_SPLIT
    )
    
    # Create trainer
    trainer = ModelTrainer(model_type=args.model, device=args.device)
    
    # Train
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs
    )


if __name__ == '__main__':
    main()

