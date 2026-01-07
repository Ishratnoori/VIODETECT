import React from 'react';
import './StatusBar.css';

const StatusBar = ({ status, violenceDetected, confidence }) => {
  return (
    <div className="status-bar">
      <div className="status-item">
        <span className="status-label">System Status:</span>
        <span className={`status-value ${status.status === 'connected' ? 'online' : 'offline'}`}>
          {status.status === 'connected' ? '🟢 Online' : '🔴 Offline'}
        </span>
      </div>

      <div className="status-item">
        <span className="status-label">Models:</span>
        <span className={`status-value ${status.models_loaded ? 'loaded' : 'not-loaded'}`}>
          {status.models_loaded ? '✓ Loaded' : '✗ Not Loaded'}
        </span>
      </div>

      {violenceDetected && (
        <div className="status-item alert-active">
          <span className="status-label">⚠️ Alert:</span>
          <span className="status-value alert">
            Violence Detected ({(confidence * 100).toFixed(1)}%)
          </span>
        </div>
      )}
    </div>
  );
};

export default StatusBar;

