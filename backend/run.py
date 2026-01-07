"""
Convenience script to run the Flask application.
"""

from app import app, socketio

if __name__ == '__main__':
    print("=" * 50)
    print("VioDetect Backend Server")
    print("=" * 50)
    print(f"Server starting on http://localhost:5000")
    print(f"Models loaded: {app.config.get('MODELS_LOADED', False)}")
    print("=" * 50)
    
    socketio.run(
        app,
        host='0.0.0.0',
        port=5000,
        debug=app.config['DEBUG'],
        allow_unsafe_werkzeug=True
    )

