"""
Data Loader for Training
Handles dataset loading and preprocessing for UCF-Crime dataset.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import cv2
from utils.video_processor import VideoProcessor

class ViolenceDataset(Dataset):
    """
    Dataset class for violence detection.
    
    Expected directory structure:
    data/raw/
        ├── violent/
        │   ├── video1.mp4
        │   └── video2.mp4
        └── non_violent/
            ├── video1.mp4
            └── video2.mp4
    """
    
    def __init__(self, data_dir: str, sequence_length: int = 16,
                 frame_width: int = 224, frame_height: int = 224,
                 mode: str = 'train', transform=None):
        """
        Initialize dataset.
        
        Args:
            data_dir: Root directory containing violent/ and non_violent/ folders
            sequence_length: Number of frames per sequence (for LSTM)
            frame_width: Frame width
            frame_height: Frame height
            mode: 'train', 'val', or 'test'
            transform: Optional data augmentation transforms
        """
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.mode = mode
        self.transform = transform
        
        self.video_processor = VideoProcessor(
            frame_width=frame_width,
            frame_height=frame_height,
            extraction_interval=1
        )
        
        # Load video paths and labels
        self.video_paths, self.labels = self._load_dataset()
        
        print(f"Loaded {len(self.video_paths)} videos for {mode} mode")
        print(f"Violent: {sum(self.labels)}, Non-violent: {len(self.labels) - sum(self.labels)}")
    
    def _load_dataset(self) -> Tuple[List[str], List[int]]:
        """Load video paths and labels."""
        video_paths = []
        labels = []
        
        # Violent videos (label = 1)
        violent_dir = self.data_dir / 'violent'
        if violent_dir.exists():
            for video_file in violent_dir.glob('*.mp4'):
                video_paths.append(str(video_file))
                labels.append(1)
        
        # Non-violent videos (label = 0)
        non_violent_dir = self.data_dir / 'non_violent'
        if non_violent_dir.exists():
            for video_file in non_violent_dir.glob('*.mp4'):
                video_paths.append(str(video_file))
                labels.append(0)
        
        return video_paths, labels
    
    def __len__(self) -> int:
        return len(self.video_paths)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a sample from the dataset.
        
        Returns:
            Dictionary with 'frames', 'features', 'label', 'video_path'
        """
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        # Extract frame sequence
        frames = self.video_processor.extract_frame_sequence(
            video_path, 
            sequence_length=self.sequence_length
        )
        
        # Preprocess frames
        processed_frames = []
        for frame in frames:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_normalized = frame_rgb.astype(np.float32) / 255.0
            processed_frames.append(frame_normalized)
        
        frames_array = np.array(processed_frames)
        
        # Apply transforms if provided
        if self.transform:
            frames_array = self.transform(frames_array)
        
        return {
            'frames': torch.FloatTensor(frames_array),
            'label': torch.LongTensor([label])[0],
            'video_path': video_path
        }


def create_dataloaders(data_dir: str, batch_size: int = 8,
                       sequence_length: int = 16, val_split: float = 0.2,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.
    
    Args:
        data_dir: Root directory containing dataset
        batch_size: Batch size
        sequence_length: Frames per sequence
        val_split: Validation split ratio
        num_workers: Number of worker processes
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create full dataset
    full_dataset = ViolenceDataset(data_dir, sequence_length=sequence_length)
    
    # Split dataset
    dataset_size = len(full_dataset)
    val_size = int(val_split * dataset_size)
    train_size = dataset_size - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

