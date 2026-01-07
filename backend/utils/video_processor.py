"""
Video Processing Utilities
Handles video loading, frame extraction, and preprocessing.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class VideoProcessor:
    """
    Video processing class for frame extraction and preprocessing.
    
    This class handles:
    - Video file loading
    - Frame extraction at specified intervals
    - Frame preprocessing (resize, normalize)
    - Batch processing for efficient inference
    """
    
    def __init__(self, frame_width: int = 224, frame_height: int = 224, 
                 extraction_interval: int = 1):
        """
        Initialize video processor.
        
        Args:
            frame_width: Target frame width
            frame_height: Target frame height
            extraction_interval: Extract every Nth frame
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.extraction_interval = extraction_interval
    
    def load_video(self, video_path: str) -> Optional[cv2.VideoCapture]:
        """
        Load video file.
        
        Args:
            video_path: Path to video file
        
        Returns:
            VideoCapture object or None if failed
        """
        if not Path(video_path).exists():
            logger.error(f"Video file not found: {video_path}")
            return None
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return None
        
        return cap
    
    def extract_frames(self, video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
        """
        Extract frames from video at specified intervals.
        
        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract (None for all)
        
        Returns:
            List of extracted frames (numpy arrays)
        """
        cap = self.load_video(video_path)
        if cap is None:
            return []
        
        frames = []
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract frame at specified interval
            if frame_count % self.extraction_interval == 0:
                # Resize frame
                frame_resized = cv2.resize(frame, (self.frame_width, self.frame_height))
                frames.append(frame_resized)
                extracted_count += 1
                
                if max_frames and extracted_count >= max_frames:
                    break
            
            frame_count += 1
        
        cap.release()
        logger.info(f"Extracted {len(frames)} frames from {video_path}")
        return frames
    
    def extract_frame_sequence(self, video_path: str, sequence_length: int = 16) -> List[np.ndarray]:
        """
        Extract a sequence of frames for temporal models (LSTM).
        
        Args:
            video_path: Path to video file
            sequence_length: Number of frames in sequence
        
        Returns:
            List of frame sequences
        """
        frames = self.extract_frames(video_path, max_frames=sequence_length)
        
        # Pad or truncate to exact sequence length
        if len(frames) < sequence_length:
            # Pad with last frame
            last_frame = frames[-1] if frames else np.zeros((self.frame_height, self.frame_width, 3))
            frames.extend([last_frame] * (sequence_length - len(frames)))
        elif len(frames) > sequence_length:
            # Take evenly spaced frames
            indices = np.linspace(0, len(frames) - 1, sequence_length, dtype=int)
            frames = [frames[i] for i in indices]
        
        return frames[:sequence_length]
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess a single frame for model input.
        
        Args:
            frame: Input frame (BGR format from OpenCV)
        
        Returns:
            Preprocessed frame (RGB, normalized, ready for model)
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        frame_normalized = frame_rgb.astype(np.float32) / 255.0
        
        # Resize if needed
        if frame_normalized.shape[:2] != (self.frame_height, self.frame_width):
            frame_normalized = cv2.resize(frame_normalized, (self.frame_width, self.frame_height))
        
        return frame_normalized
    
    def preprocess_batch(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Preprocess a batch of frames.
        
        Args:
            frames: List of frames
        
        Returns:
            Batch array of shape (batch_size, height, width, channels)
        """
        processed_frames = [self.preprocess_frame(frame) for frame in frames]
        return np.array(processed_frames)
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get video metadata.
        
        Args:
            video_path: Path to video file
        
        Returns:
            Dictionary with video information
        """
        cap = self.load_video(video_path)
        if cap is None:
            return {}
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0
        }
        
        cap.release()
        return info

