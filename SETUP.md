# VioDetect Setup Guide

## Prerequisites

- Python 3.8 or higher
- Node.js 16+ and npm
- CUDA-capable GPU (optional, for faster training/inference)
- UCF-Crime dataset (for training)

## Backend Setup

### 1. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
cd backend
pip install -r ../requirements.txt
```

### 3. Configure Environment

Create a `.env` file in the backend directory (optional):

```env
FLASK_ENV=development
SECRET_KEY=your-secret-key-here
FLASK_DEBUG=True
```

### 4. Prepare Dataset Structure

Organize your dataset as follows:

```
data/
  raw/
    violent/
      video1.mp4
      video2.mp4
      ...
    non_violent/
      video1.mp4
      video2.mp4
      ...
```

### 5. Train Models (Optional)

If you have the dataset, train the models:

```bash
# Train FCN model
python training/train.py --model fcn --data_dir ../data/raw --epochs 50 --batch_size 8

# Train LSTM model
python training/train.py --model lstm --data_dir ../data/raw --epochs 50 --batch_size 8

# Train STN model
python training/train.py --model stn --data_dir ../data/raw --epochs 50 --batch_size 8
```

### 6. Evaluate Models

```bash
python training/evaluate.py --model fcn --model_path ../models/fcn_model.pth --data_dir ../data/raw
```

### 7. Run Backend Server

```bash
# From backend directory
python app.py

# Or from project root
cd backend
python app.py
```

The backend will run on `http://localhost:5000`

## Frontend Setup

### 1. Install Dependencies

```bash
cd frontend
npm install
```

### 2. Configure API URL (Optional)

Create a `.env` file in the frontend directory:

```env
REACT_APP_API_URL=http://localhost:5000
REACT_APP_SOCKET_URL=http://localhost:5000
```

### 3. Run Frontend

```bash
npm start
```

The frontend will run on `http://localhost:3000`

## Quick Start (Without Training)

If you don't have trained models yet:

1. The system will still run but won't perform actual detection
2. Models will use pretrained ResNet50 weights for feature extraction
3. Classification layers will need training for accurate results

## Testing the System

### 1. Test Backend API

```bash
# Health check
curl http://localhost:5000/health

# System status
curl http://localhost:5000/api/detection/status
```

### 2. Test Frontend

1. Open `http://localhost:3000`
2. Click "Start Camera" to begin live monitoring
3. Upload a video file for batch processing
4. Check alerts panel for detection results

## Troubleshooting

### Models Not Loading

- Ensure model files exist in `models/` directory
- Check file paths in `config.py`
- Verify PyTorch installation: `python -c "import torch; print(torch.__version__)"`

### Camera Access Issues

- Grant browser permissions for camera access
- Use HTTPS in production (required for camera access)
- Check browser console for errors

### CORS Errors

- Verify `CORS_ORIGINS` in `config.py` includes frontend URL
- Check Flask-CORS is installed correctly

### CUDA/GPU Issues

- Install CUDA toolkit if using GPU
- Verify GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`
- System will fall back to CPU if GPU unavailable

## Production Deployment

### Backend

1. Use Gunicorn or uWSGI
2. Set `FLASK_ENV=production`
3. Configure proper SECRET_KEY
4. Use production database for alerts
5. Set up reverse proxy (Nginx)

### Frontend

1. Build production bundle: `npm run build`
2. Serve via Nginx or Flask static files
3. Configure environment variables
4. Enable HTTPS

## Next Steps

1. Train models on your dataset
2. Fine-tune hyperparameters
3. Deploy to cloud (AWS/GCP)
4. Add authentication and security
5. Scale for multiple cameras

