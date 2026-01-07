"""
Configuration settings for VioDetect backend.
Centralized configuration for easy deployment and environment management.
"""

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.parent

# Flask Configuration
class Config:
    """Base configuration class."""
    
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'vio-detect-secret-key-change-in-production'
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    # API settings
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max file size
    UPLOAD_FOLDER = BASE_DIR / 'data' / 'uploads'
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
    
    # Model paths
    MODEL_DIR = BASE_DIR / 'models'
    RESNET_MODEL_PATH = MODEL_DIR / 'resnet50_features.pth'
    FCN_MODEL_PATH = MODEL_DIR / 'fcn_model.pth'
    LSTM_MODEL_PATH = MODEL_DIR / 'lstm_model.pth'
    STN_MODEL_PATH = MODEL_DIR / 'stn_model.pth'
    
    # Video processing settings
    FRAME_EXTRACTION_INTERVAL = 1  # Extract every Nth frame
    FRAME_WIDTH = 224
    FRAME_HEIGHT = 224
    FRAMES_PER_SEQUENCE = 16  # For LSTM
    BATCH_SIZE = 8
    
    # Detection thresholds
    VIOLENCE_THRESHOLD = 0.7  # Confidence threshold for violence detection
    ALERT_COOLDOWN = 5  # Seconds between alerts
    
    # Feature extraction
    RESNET_FEATURE_DIM = 2048  # ResNet50 feature dimension
    
    # Classification
    NUM_CLASSES = 2  # Violent vs Non-violent
    
    # Real-time processing
    PROCESSING_FPS = 1  # Process N frames per second
    BUFFER_SIZE = 32  # Frame buffer size
    
    # CORS settings
    CORS_ORIGINS = ['http://localhost:3000', 'http://127.0.0.1:3000']
    
    # SocketIO settings
    SOCKETIO_ASYNC_MODE = 'threading'
    
    # Training settings
    LEARNING_RATE = 0.001
    EPOCHS = 50
    EARLY_STOPPING_PATIENCE = 10
    VALIDATION_SPLIT = 0.2
    DROPOUT_RATE = 0.5
    
    # Dataset paths
    DATASET_DIR = BASE_DIR / 'data' / 'raw'
    PROCESSED_DATA_DIR = BASE_DIR / 'data' / 'processed'
    FRAMES_DIR = BASE_DIR / 'data' / 'frames'
    
    @staticmethod
    def init_app(app):
        """Initialize application with configuration."""
        # Create necessary directories
        Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        Config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
        Config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        Config.FRAMES_DIR.mkdir(parents=True, exist_ok=True)


class DevelopmentConfig(Config):
    """Development configuration."""
    DEBUG = True


class ProductionConfig(Config):
    """Production configuration."""
    DEBUG = False
    SECRET_KEY = os.environ.get('SECRET_KEY') or Config.SECRET_KEY


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}

