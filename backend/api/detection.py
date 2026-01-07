"""
Detection API Endpoints
Handles video upload, live feed processing, and violence detection requests.
"""

from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
import os
import base64
import time
from datetime import datetime
import numpy as np
import cv2

detection_bp = Blueprint('detection', __name__, url_prefix='/api/detection')

def get_video_processor():
    """Get video processor instance."""
    from utils.video_processor import VideoProcessor
    return VideoProcessor(
        frame_width=current_app.config.get('FRAME_WIDTH', 224),
        frame_height=current_app.config.get('FRAME_HEIGHT', 224),
        extraction_interval=current_app.config.get('FRAME_EXTRACTION_INTERVAL', 1)
    )

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in current_app.config['ALLOWED_EXTENSIONS']

@detection_bp.route('/upload', methods=['POST'])
def upload_video():
    """
    Upload video file for violence detection.
    
    Returns:
        JSON response with detection results
    """
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process video
        try:
            start_time = time.time()
            video_processor = get_video_processor()
            frames = video_processor.extract_frames(filepath, max_frames=16)
            
            if len(frames) == 0:
                return jsonify({'error': 'Could not extract frames from video'}), 400
            
            # Preprocess frames
            processed_frames = video_processor.preprocess_batch(frames)
            
            # Get model manager
            model_manager = current_app.model_manager
            
            if not model_manager.models_loaded:
                return jsonify({'error': 'Models not loaded'}), 503
            
            # Predict
            result = model_manager.predict_ensemble(processed_frames)
            processing_time = time.time() - start_time
            
            # Create alert if violence detected
            if result['violence_detected']:
                alert_manager = current_app.alert_manager
                alert_manager.create_alert(
                    feed_id='uploaded_video',
                    confidence=result['confidence'],
                    location=filename
                )
            
            return jsonify({
                'status': 'success',
                'message': 'Video processed successfully',
                'filepath': filepath,
                'detection_results': result,
                'processing_time': processing_time
            }), 200
        
        except Exception as e:
            return jsonify({'error': f'Processing failed: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@detection_bp.route('/detect', methods=['POST'])
def detect_violence():
    """
    Process video and detect violence.
    
    Request body:
        - video_path: Path to video file
        - use_lstm: Boolean to use LSTM model
        - use_stn: Boolean to use STN model
    
    Returns:
        JSON response with detection results and confidence scores
    """
    data = request.get_json()
    
    if not data or 'video_path' not in data:
        return jsonify({'error': 'video_path is required'}), 400
    
    video_path = data['video_path']
    
    if not os.path.exists(video_path):
        return jsonify({'error': 'Video file not found'}), 404
    
    try:
        start_time = time.time()
        video_processor = get_video_processor()
        
        # Extract frames
        frames = video_processor.extract_frames(video_path, max_frames=16)
        if len(frames) == 0:
            return jsonify({'error': 'Could not extract frames'}), 400
        
        # Preprocess
        processed_frames = video_processor.preprocess_batch(frames)
        
        # Get model manager
        model_manager = current_app.model_manager
        
        if not model_manager.models_loaded:
            return jsonify({'error': 'Models not loaded'}), 503
        
        # Predict
        result = model_manager.predict_ensemble(processed_frames)
        processing_time = time.time() - start_time
        
        result['processing_time'] = processing_time
        
        return jsonify({
            'status': 'success',
            'video_path': video_path,
            **result
        }), 200
    
    except Exception as e:
        return jsonify({'error': f'Detection failed: {str(e)}'}), 500

@detection_bp.route('/live', methods=['POST'])
def process_live_feed():
    """
    Process live CCTV feed frames.
    
    Request body:
        - frame: Base64 encoded image frame
        - feed_id: Unique identifier for the feed
    
    Returns:
        JSON response with real-time detection results
    """
    data = request.get_json()
    
    if not data or 'frame' not in data:
        return jsonify({'error': 'frame data is required'}), 400
    
    try:
        frame_data = data['frame']
        feed_id = data.get('feed_id', 'default')
        
        # Decode base64 frame
        if frame_data.startswith('data:image'):
            frame_data = frame_data.split(',')[1]
        
        frame_bytes = base64.b64decode(frame_data)
        frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Invalid frame data'}), 400
        
        # Resize and preprocess
        frame_resized = cv2.resize(frame, (224, 224))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        frame_normalized = frame_rgb.astype(np.float32) / 255.0
        frame_batch = np.expand_dims(frame_normalized, axis=0)
        
        # Get model manager
        model_manager = current_app.model_manager
        
        if not model_manager.models_loaded:
            return jsonify({'error': 'Models not loaded'}), 503
        
        # Predict (using single frame, repeat for sequence if needed)
        frames_repeated = np.repeat(frame_batch, 16, axis=0)
        result = model_manager.predict_ensemble(frames_repeated)
        
        # Create alert if violence detected
        if result['violence_detected']:
            alert_manager = current_app.alert_manager
            alert_manager.create_alert(
                feed_id=feed_id,
                confidence=result['confidence']
            )
        
        return jsonify({
            'status': 'success',
            'feed_id': feed_id,
            'violence_detected': result['violence_detected'],
            'confidence': result['confidence'],
            'timestamp': datetime.now().isoformat()
        }), 200
    
    except Exception as e:
        return jsonify({'error': f'Frame processing failed: {str(e)}'}), 500

@detection_bp.route('/status', methods=['GET'])
def detection_status():
    """
    Get current detection system status.
    
    Returns:
        JSON response with system status and model information
    """
    model_manager = current_app.model_manager
    
    return jsonify({
        'status': 'operational',
        'models_loaded': model_manager.models_loaded if model_manager else False,
        'models_available': {
            'fcn': model_manager.fcn_model is not None if model_manager else False,
            'lstm': model_manager.lstm_model is not None if model_manager else False,
            'stn': model_manager.stn_model is not None if model_manager else False
        },
        'processing_queue': 0,
        'active_feeds': 0
    }), 200

