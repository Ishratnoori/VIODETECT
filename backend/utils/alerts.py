"""
Alert Management Utilities
Handles alert generation, filtering, and notification logic.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
from flask_socketio import SocketIO
import logging

logger = logging.getLogger(__name__)

class AlertManager:
    """
    Manages violence detection alerts with cooldown and filtering.
    
    Features:
    - Cooldown period to prevent alert spam
    - Confidence threshold filtering
    - Alert history tracking
    - Real-time notifications via SocketIO
    """
    
    def __init__(self, threshold: float = 0.7, cooldown_seconds: int = 5):
        """
        Initialize alert manager.
        
        Args:
            threshold: Confidence threshold for alerts
            cooldown_seconds: Minimum seconds between alerts
        """
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time: Dict[str, datetime] = {}
        self.alert_history: List[Dict] = []
        self.socketio: Optional[SocketIO] = None
    
    def set_socketio(self, socketio: SocketIO):
        """Set SocketIO instance for real-time notifications."""
        self.socketio = socketio
    
    def should_alert(self, feed_id: str, confidence: float) -> bool:
        """
        Check if an alert should be triggered.
        
        Args:
            feed_id: Feed identifier
            confidence: Detection confidence score
        
        Returns:
            True if alert should be triggered
        """
        # Check confidence threshold
        if confidence < self.threshold:
            return False
        
        # Check cooldown period
        if feed_id in self.last_alert_time:
            time_since_last = datetime.now() - self.last_alert_time[feed_id]
            if time_since_last.total_seconds() < self.cooldown_seconds:
                return False
        
        return True
    
    def create_alert(self, feed_id: str, confidence: float, 
                    location: Optional[str] = None, 
                    frame_data: Optional[str] = None) -> Optional[Dict]:
        """
        Create and send an alert if conditions are met.
        
        Args:
            feed_id: Feed identifier
            confidence: Detection confidence
            location: Optional location information
            frame_data: Optional frame snapshot (base64)
        
        Returns:
            Alert dictionary if created, None otherwise
        """
        if not self.should_alert(feed_id, confidence):
            return None
        
        alert = {
            'id': len(self.alert_history) + 1,
            'feed_id': feed_id,
            'confidence': confidence,
            'location': location,
            'timestamp': datetime.now().isoformat(),
            'acknowledged': False,
            'frame_data': frame_data
        }
        
        self.alert_history.append(alert)
        self.last_alert_time[feed_id] = datetime.now()
        
        # Emit real-time alert
        if self.socketio:
            self.socketio.emit('violence_alert', alert)
            logger.info(f"Alert emitted for feed {feed_id} with confidence {confidence:.2f}")
        
        return alert
    
    def get_recent_alerts(self, minutes: int = 60) -> List[Dict]:
        """
        Get alerts from the last N minutes.
        
        Args:
            minutes: Number of minutes to look back
        
        Returns:
            List of recent alerts
        """
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        return [
            alert for alert in self.alert_history
            if datetime.fromisoformat(alert['timestamp']) >= cutoff_time
        ]
    
    def acknowledge_alert(self, alert_id: int) -> bool:
        """
        Acknowledge an alert.
        
        Args:
            alert_id: Alert ID
        
        Returns:
            True if acknowledged, False if not found
        """
        alert = next((a for a in self.alert_history if a['id'] == alert_id), None)
        if alert:
            alert['acknowledged'] = True
            alert['acknowledged_at'] = datetime.now().isoformat()
            return True
        return False

