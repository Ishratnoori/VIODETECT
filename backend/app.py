"""
VioDetect Flask Application
Main entry point for the backend server.
Handles video processing, model inference, and real-time alerts.
"""

from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO
import os
from config import config

# Initialize Flask app
app = Flask(__name__)

# Load configuration
config_name = os.environ.get('FLASK_ENV', 'development')
app.config.from_object(config[config_name])
config[config_name].init_app(app)

# Initialize extensions
CORS(app, origins=app.config['CORS_ORIGINS'])
socketio = SocketIO(app, cors_allowed_origins=app.config['CORS_ORIGINS'], 
                    async_mode=app.config['SOCKETIO_ASYNC_MODE'])

# Initialize model manager and alert manager
from models.model_manager import ModelManager
from utils.alerts import AlertManager

model_manager = ModelManager()
alert_manager = AlertManager(
    threshold=app.config['VIOLENCE_THRESHOLD'],
    cooldown_seconds=app.config['ALERT_COOLDOWN']
)
alert_manager.set_socketio(socketio)

# Load models on startup
try:
    model_manager.load_models()
    app.config['MODELS_LOADED'] = model_manager.models_loaded
except Exception as e:
    print(f"Warning: Could not load models: {e}")
    app.config['MODELS_LOADED'] = False

# Import API routes
from api.detection import detection_bp
from api.alerts import alerts_bp

# Register blueprints
app.register_blueprint(detection_bp)
app.register_blueprint(alerts_bp)

# Make managers available to blueprints
app.model_manager = model_manager
app.alert_manager = alert_manager
app.socketio = socketio

@app.route('/')
def index():
    """Health check endpoint."""
    return {
        'status': 'success',
        'message': 'VioDetect API is running',
        'version': '1.0.0'
    }

@app.route('/health')
def health():
    """Detailed health check."""
    return {
        'status': 'healthy',
        'models_loaded': app.config.get('MODELS_LOADED', False),
        'processing': False
    }

# SocketIO event handlers
@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    print('Client connected')
    socketio.emit('status', {'message': 'Connected to VioDetect server'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection."""
    print('Client disconnected')

if __name__ == '__main__':
    # Run the Flask-SocketIO server
    socketio.run(
        app,
        host='0.0.0.0',
        port=5000,
        debug=app.config['DEBUG'],
        allow_unsafe_werkzeug=True
    )

