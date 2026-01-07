import React from 'react';
import './AlertPanel.css';

const AlertPanel = ({ alerts }) => {
  const formatTime = (timestamp) => {
    const date = new Date(timestamp);
    return date.toLocaleTimeString();
  };

  return (
    <div className="alert-panel">
      <div className="alert-panel-header">
        <h2>🚨 Alerts</h2>
        <span className="alert-count">{alerts.length}</span>
      </div>

      <div className="alert-list">
        {alerts.length === 0 ? (
          <div className="no-alerts">
            <p>No alerts yet</p>
            <span className="emoji">✅</span>
          </div>
        ) : (
          alerts.slice(0, 10).map((alert) => (
            <div
              key={alert.id}
              className={`alert-item ${alert.acknowledged ? 'acknowledged' : ''}`}
            >
              <div className="alert-header">
                <span className="alert-icon">⚠️</span>
                <span className="alert-time">{formatTime(alert.timestamp)}</span>
              </div>
              <div className="alert-body">
                <p className="alert-feed">Feed: {alert.feed_id}</p>
                <p className="alert-confidence">
                  Confidence: {(alert.confidence * 100).toFixed(1)}%
                </p>
                {alert.location && (
                  <p className="alert-location">Location: {alert.location}</p>
                )}
              </div>
              {alert.acknowledged && (
                <div className="acknowledged-badge">✓ Acknowledged</div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
};

export default AlertPanel;

