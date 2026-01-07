"""
Preprocessing Utilities
Additional preprocessing functions for noise reduction and data augmentation.
"""

import numpy as np
import cv2
from typing import List, Tuple

def normalize_frames(frames: np.ndarray, mean: Tuple[float, float, float] = None, 
                     std: Tuple[float, float, float] = None) -> np.ndarray:
    """
    Normalize frames using ImageNet statistics or custom mean/std.
    
    Args:
        frames: Array of frames (N, H, W, C)
        mean: Mean values for each channel (default: ImageNet)
        std: Standard deviation for each channel (default: ImageNet)
    
    Returns:
        Normalized frames
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]  # ImageNet mean
    if std is None:
        std = [0.229, 0.224, 0.225]   # ImageNet std
    
    frames_normalized = frames.copy().astype(np.float32)
    
    for i in range(3):
        frames_normalized[:, :, :, i] = (frames_normalized[:, :, :, i] - mean[i]) / std[i]
    
    return frames_normalized

def apply_gaussian_blur(frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply Gaussian blur for noise reduction.
    
    Args:
        frame: Input frame
        kernel_size: Size of Gaussian kernel
    
    Returns:
        Blurred frame
    """
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)

def apply_histogram_equalization(frame: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization for contrast enhancement.
    
    Args:
        frame: Input frame (grayscale or color)
    
    Returns:
        Enhanced frame
    """
    if len(frame.shape) == 2:
        # Grayscale
        return cv2.equalizeHist(frame)
    else:
        # Color image - apply to Y channel of YUV
        yuv = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)

def augment_frame(frame: np.ndarray, flip_horizontal: bool = False, 
                  flip_vertical: bool = False, rotate: int = 0) -> np.ndarray:
    """
    Apply data augmentation to a frame.
    
    Args:
        frame: Input frame
        flip_horizontal: Whether to flip horizontally
        flip_vertical: Whether to flip vertically
        rotate: Rotation angle in degrees (0, 90, 180, 270)
    
    Returns:
        Augmented frame
    """
    augmented = frame.copy()
    
    if flip_horizontal:
        augmented = cv2.flip(augmented, 1)
    
    if flip_vertical:
        augmented = cv2.flip(augmented, 0)
    
    if rotate != 0:
        center = (augmented.shape[1] // 2, augmented.shape[0] // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, rotate, 1.0)
        augmented = cv2.warpAffine(augmented, rotation_matrix, 
                                   (augmented.shape[1], augmented.shape[0]))
    
    return augmented

def create_frame_pairs(frames: List[np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create consecutive frame pairs for optical flow or temporal difference.
    
    Args:
        frames: List of frames
    
    Returns:
        List of frame pairs
    """
    pairs = []
    for i in range(len(frames) - 1):
        pairs.append((frames[i], frames[i + 1]))
    return pairs

def compute_optical_flow(frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
    """
    Compute optical flow between two frames.
    
    Args:
        frame1: First frame
        frame2: Second frame
    
    Returns:
        Optical flow array
    """
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)
    
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return flow

