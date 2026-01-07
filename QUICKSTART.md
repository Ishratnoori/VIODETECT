# VioDetect Quick Start Guide

## 🚀 Getting Started in 5 Minutes

### Step 1: Backend Setup

```bash
# Navigate to backend
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r ../requirements.txt

# Run backend server
python app.py
```

Backend will start on `http://localhost:5000`

### Step 2: Frontend Setup (New Terminal)

```bash
# Navigate to frontend
cd frontend

# Install dependencies
npm install

# Start React app
npm start
```

Frontend will start on `http://localhost:3000`

### Step 3: Test the System

1. Open `http://localhost:3000` in your browser
2. Click "Start Camera" to begin live monitoring
3. Or upload a video file for detection

## 📋 What's Included

✅ **Complete Flask Backend**
- REST API endpoints
- Real-time SocketIO communication
- Video processing pipeline
- Model inference system

✅ **React Frontend**
- Live camera feed
- Video upload
- Alert notifications
- Status monitoring

✅ **Deep Learning Models**
- ResNet50 feature extractor
- FCN classifier
- LSTM classifier
- STN classifier

✅ **Training Scripts**
- Data loading utilities
- Training with early stopping
- Evaluation metrics

## 🎯 Key Features

1. **Real-time Detection**: Process live camera feeds
2. **Video Upload**: Batch process uploaded videos
3. **Multi-Model Ensemble**: Combines FCN, LSTM, and STN
4. **Alert System**: Real-time notifications via SocketIO
5. **Performance Metrics**: Accuracy, Precision, Recall, F1-Score

## 📚 Next Steps

1. **Train Models**: See `SETUP.md` for training instructions
2. **Customize**: Modify thresholds in `backend/config.py`
3. **Deploy**: Follow production guidelines in `SETUP.md`
4. **Extend**: Add more features as needed

## 🐛 Troubleshooting

**Models not loading?**
- Models need to be trained first (see `SETUP.md`)
- System will run but won't detect violence without trained models

**Camera not working?**
- Grant browser permissions
- Use HTTPS in production
- Check browser console for errors

**Import errors?**
- Ensure all dependencies are installed
- Check Python/Node versions
- Verify virtual environment is activated

## 📖 Documentation

- `README.md` - Project overview
- `ARCHITECTURE.md` - System architecture details
- `SETUP.md` - Detailed setup and deployment guide

## 💡 Tips

- Start with video upload before training models
- Use GPU for faster training (CUDA required)
- Monitor system status via `/api/detection/status`
- Check alert history via `/api/alerts/history`

---

**Ready to detect violence? Start the servers and begin monitoring!** 🎉

