"""
Alerts API Endpoints
Handles violence detection alerts and notifications.
"""

from flask import Blueprint, request, jsonify, current_app
from flask_socketio import emit
from datetime import datetime
import json

alerts_bp = Blueprint('alerts', __name__, url_prefix='/api/alerts')

@alerts_bp.route('/history', methods=['GET'])
def get_alert_history():
    """
    Get alert history.
    
    Query parameters:
        - limit: Number of alerts to return (default: 50)
        - feed_id: Filter by feed ID
    
    Returns:
        JSON response with alert history
    """
    limit = request.args.get('limit', 50, type=int)
    feed_id = request.args.get('feed_id', None)
    
    alert_manager = current_app.alert_manager
    alerts_history = alert_manager.alert_history
    
    filtered_alerts = alerts_history
    if feed_id:
        filtered_alerts = [a for a in alerts_history if a.get('feed_id') == feed_id]
    
    return jsonify({
        'status': 'success',
        'alerts': filtered_alerts[-limit:],
        'total': len(filtered_alerts)
    }), 200

@alerts_bp.route('/create', methods=['POST'])
def create_alert():
    """
    Create a new alert (typically called internally by detection system).
    
    Request body:
        - feed_id: Feed identifier
        - confidence: Detection confidence score
        - location: Optional location information
        - frame_data: Optional frame snapshot
    
    Returns:
        JSON response confirming alert creation
    """
    data = request.get_json()
    
    alert = {
        'id': len(alerts_history) + 1,
        'feed_id': data.get('feed_id', 'unknown'),
        'confidence': data.get('confidence', 0.0),
        'location': data.get('location', None),
        'timestamp': datetime.now().isoformat(),
        'acknowledged': False,
        'frame_data': data.get('frame_data', None)
    }
    
    alerts_history.append(alert)
    
    # Emit real-time alert via SocketIO
    # socketio.emit('violence_alert', alert)
    
    return jsonify({
        'status': 'success',
        'alert': alert
    }), 201

@alerts_bp.route('/<int:alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    """
    Acknowledge an alert.
    
    Returns:
        JSON response confirming acknowledgment
    """
    alert_manager = current_app.alert_manager
    
    if alert_manager.acknowledge_alert(alert_id):
        alert = next((a for a in alert_manager.alert_history if a['id'] == alert_id), None)
        return jsonify({
            'status': 'success',
            'alert': alert
        }), 200
    else:
        return jsonify({'error': 'Alert not found'}), 404

@alerts_bp.route('/stats', methods=['GET'])
def get_alert_stats():
    """
    Get alert statistics.
    
    Returns:
        JSON response with alert statistics
    """
    alert_manager = current_app.alert_manager
    alerts_history = alert_manager.alert_history
    
    total_alerts = len(alerts_history)
    unacknowledged = sum(1 for a in alerts_history if not a.get('acknowledged', False))
    
    return jsonify({
        'status': 'success',
        'total_alerts': total_alerts,
        'unacknowledged': unacknowledged,
        'acknowledged': total_alerts - unacknowledged
    }), 200

