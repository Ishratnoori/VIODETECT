# VioDetect: Smart Security Monitoring System

A real-time web-based violence detection system using Deep Learning for monitoring CCTV feeds and uploaded videos.

## 🏗️ System Architecture

### Overview
VioDetect uses a multi-model approach combining:
- **ResNet50**: Feature extraction from video frames
- **FCN (Fully Connected Network)**: Frame-level baseline classification
- **LSTM**: Temporal sequence modeling for video understanding
- **STN (Spatial Transformer Network)**: Attention mechanism for important regions

### Architecture Flow
```
Video Input → Frame Extraction → Preprocessing → ResNet50 Features
                                                      ↓
                                    ┌────────────────┼────────────────┐
                                    ↓                ↓                ↓
                                  FCN             LSTM              STN
                                    └────────────────┼────────────────┘
                                                     ↓
                                            Ensemble Classification
                                                     ↓
                                            Alert System → Dashboard
```

## 📁 Project Structure

```
VIODETECT/
├── backend/                 # Flask backend application
│   ├── app.py              # Main Flask application
│   ├── config.py           # Configuration settings
│   ├── models/             # Deep learning model definitions
│   │   ├── resnet_extractor.py
│   │   ├── fcn_classifier.py
│   │   ├── lstm_classifier.py
│   │   └── stn_classifier.py
│   ├── utils/              # Utility functions
│   │   ├── video_processor.py
│   │   ├── preprocessing.py
│   │   └── alerts.py
│   ├── api/                # API routes
│   │   ├── __init__.py
│   │   ├── detection.py
│   │   └── alerts.py
│   └── training/           # Training scripts
│       ├── train.py
│       ├── evaluate.py
│       └── data_loader.py
├── frontend/               # React frontend application
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   └── App.js
│   └── package.json
├── models/                 # Saved model weights
│   ├── resnet50_features.pth
│   ├── fcn_model.pth
│   ├── lstm_model.pth
│   └── stn_model.pth
├── data/                   # Dataset storage
│   ├── raw/
│   ├── processed/
│   └── frames/
├── requirements.txt        # Python dependencies
└── README.md

```

## 🚀 Quick Start

### Backend Setup
```bash
cd backend
pip install -r ../requirements.txt
python app.py
```

### Frontend Setup
```bash
cd frontend
npm install
npm start
```

## 🔬 Model Details

### ResNet50 Feature Extractor
- Pretrained on ImageNet
- Extracts 2048-dimensional features per frame
- Fine-tuned on violence detection task

### Classification Models
1. **FCN**: Baseline frame-level classifier
2. **LSTM**: Processes temporal sequences (16 frames)
3. **STN**: Spatial attention for region-of-interest

### Ensemble Strategy
Final prediction combines all three models with weighted voting.

## 📊 Performance Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 🔔 Alert System
Real-time alerts triggered when:
- Violence confidence > threshold (default: 0.7)
- Consecutive violent frames detected
- Alert sent to frontend via WebSocket

## 📝 License
Academic/Research Project

