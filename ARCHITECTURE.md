# VioDetect System Architecture

## Overview
VioDetect is a real-time violence detection system that combines multiple deep learning models to accurately identify violent activities in video streams.

## System Components

### 1. Backend (Flask)
- **Framework**: Flask with Flask-SocketIO for real-time communication
- **Main Components**:
  - `app.py`: Main Flask application with SocketIO integration
  - `config.py`: Centralized configuration management
  - `api/`: REST API endpoints for detection and alerts
  - `models/`: Deep learning model definitions
  - `utils/`: Video processing and utility functions
  - `training/`: Training scripts and data loaders

### 2. Frontend (React)
- **Framework**: React 18 with Socket.IO client
- **Components**:
  - `VideoViewer`: Live camera feed with real-time detection
  - `AlertPanel`: Display and manage violence alerts
  - `StatusBar`: System status indicators
  - `UploadVideo`: Video upload and batch processing

### 3. Deep Learning Models

#### ResNet50 Feature Extractor
- **Purpose**: Extract high-level features from video frames
- **Input**: RGB frames (224x224)
- **Output**: 2048-dimensional feature vectors
- **Pretrained**: ImageNet weights

#### FCN (Fully Connected Network)
- **Purpose**: Baseline frame-level classifier
- **Architecture**: 
  - Input: ResNet50 features (2048 dim)
  - Hidden layers: [512, 256, 128]
  - Output: Binary classification (violent/non-violent)
- **Use Case**: Fast inference, baseline comparison

#### LSTM Classifier
- **Purpose**: Temporal sequence modeling
- **Architecture**:
  - Input: Sequence of ResNet50 features (16 frames)
  - Bidirectional LSTM (256 hidden units, 2 layers)
  - Attention mechanism
  - Output: Binary classification
- **Use Case**: Captures temporal dependencies in video

#### STN (Spatial Transformer Network)
- **Purpose**: Attention on important regions
- **Architecture**:
  - Spatial transformer for region focus
  - ResNet50 feature extraction
  - Fully connected classifier
- **Use Case**: Focuses on relevant areas, reduces background noise

### 4. Ensemble Strategy
- Combines predictions from FCN, LSTM, and STN
- Weighted voting (default: equal weights)
- Final confidence score and binary decision

## Data Flow

### Video Upload Flow
```
User uploads video → Flask API → Video Processor
→ Frame Extraction → Preprocessing → Feature Extraction (ResNet50)
→ Model Inference (FCN/LSTM/STN) → Ensemble Prediction
→ Alert Generation (if violence detected) → Response to Frontend
```

### Live Feed Flow
```
Camera Feed → Frame Capture (1 FPS) → Base64 Encoding
→ Flask API → Decode & Preprocess → Feature Extraction
→ Model Inference → Real-time Alert (SocketIO) → Frontend Display
```

## Training Pipeline

1. **Data Preparation**
   - Load UCF-Crime dataset
   - Split into train/validation sets
   - Frame extraction and preprocessing

2. **Model Training**
   - Train FCN, LSTM, and STN separately
   - Early stopping to prevent overfitting
   - Validation monitoring

3. **Evaluation**
   - Test set evaluation
   - Metrics: Accuracy, Precision, Recall, F1-Score
   - Confusion matrix generation

## API Endpoints

### Detection
- `POST /api/detection/upload`: Upload video for processing
- `POST /api/detection/detect`: Process video file
- `POST /api/detection/live`: Process live frame
- `GET /api/detection/status`: Get system status

### Alerts
- `GET /api/alerts/history`: Get alert history
- `POST /api/alerts/create`: Create new alert
- `POST /api/alerts/<id>/acknowledge`: Acknowledge alert
- `GET /api/alerts/stats`: Get alert statistics

## Real-time Communication

- **SocketIO Events**:
  - `violence_alert`: Emitted when violence is detected
  - `connect`: Client connection
  - `disconnect`: Client disconnection

## Performance Optimizations

1. **Frame Processing**: Extract frames at intervals (default: every frame)
2. **Batch Processing**: Process multiple frames together
3. **Model Caching**: Load models once, reuse for inference
4. **Alert Cooldown**: Prevent alert spam (default: 5 seconds)
5. **GPU Acceleration**: Automatic CUDA detection

## Deployment Considerations

### Local Development
- Flask dev server on port 5000
- React dev server on port 3000
- Models loaded from local filesystem

### Production
- Use production WSGI server (Gunicorn)
- Serve React build files via Flask or Nginx
- Model storage on cloud (S3, etc.)
- Database for alert history (PostgreSQL/MongoDB)
- Redis for caching and SocketIO scaling

## Security Considerations

1. **File Upload**: Validate file types and sizes
2. **API Authentication**: Add JWT tokens for production
3. **CORS**: Configure allowed origins
4. **Input Validation**: Sanitize all inputs
5. **Rate Limiting**: Prevent API abuse

## Future Enhancements

1. Multi-camera support
2. Cloud deployment (AWS/GCP)
3. Mobile app integration
4. Advanced analytics dashboard
5. Model fine-tuning interface
6. Export detection reports

