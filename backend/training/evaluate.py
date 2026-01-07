"""
Evaluation Script
Computes detailed metrics: accuracy, precision, recall, F1-score, confusion matrix.
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet_extractor import ResNet50FeatureExtractor
from models.fcn_classifier import FCNClassifier
from models.lstm_classifier import LSTMClassifier
from models.stn_classifier import STNClassifier
from training.data_loader import ViolenceDataset, create_dataloaders
from config import Config

class ModelEvaluator:
    """Evaluator for computing detailed performance metrics."""
    
    def __init__(self, model_type: str, model_path: str, device: str = None):
        """
        Initialize evaluator.
        
        Args:
            model_type: 'fcn', 'lstm', or 'stn'
            model_path: Path to saved model
            device: 'cuda' or 'cpu'
        """
        self.model_type = model_type.lower()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load models
        self.feature_extractor = ResNet50FeatureExtractor(pretrained=False).to(self.device)
        
        if self.model_type == 'fcn':
            self.model = FCNClassifier().to(self.device)
        elif self.model_type == 'lstm':
            self.model = LSTMClassifier().to(self.device)
        elif self.model_type == 'stn':
            self.model = STNClassifier().to(self.device)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        
        self.model.eval()
        self.feature_extractor.eval()
    
    def evaluate(self, test_loader):
        """
        Evaluate model on test set.
        
        Returns:
            Dictionary with metrics
        """
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in test_loader:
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
                
                probabilities = torch.softmax(logits, dim=1)
                _, predictions = torch.max(logits, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities[:, 1].cpu().numpy())
        
        # Compute metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='binary')
        recall = recall_score(all_labels, all_predictions, average='binary')
        f1 = f1_score(all_labels, all_predictions, average='binary')
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist()
        }
        
        return metrics, all_probabilities
    
    def plot_confusion_matrix(self, cm, save_path: str = None):
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Non-Violent', 'Violent'],
                   yticklabels=['Non-Violent', 'Violent'])
        plt.title(f'{self.model_type.upper()} Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path)
        plt.close()


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate violence detection model')
    parser.add_argument('--model', type=str, choices=['fcn', 'lstm', 'stn'],
                       required=True, help='Model type')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to saved model')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Test dataset directory')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    
    args = parser.parse_args()
    
    # Create test dataloader
    from torch.utils.data import DataLoader
    test_dataset = ViolenceDataset(args.data_dir, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Evaluate
    evaluator = ModelEvaluator(args.model, args.model_path)
    metrics, probabilities = evaluator.evaluate(test_loader)
    
    # Print results
    print("\n" + "="*50)
    print(f"Evaluation Results for {args.model.upper()} Model")
    print("="*50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    
    # Plot confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    evaluator.plot_confusion_matrix(cm, f'{args.model}_confusion_matrix.png')
    print(f"\nConfusion matrix saved to {args.model}_confusion_matrix.png")


if __name__ == '__main__':
    main()

