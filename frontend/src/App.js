import React, { useState, useEffect } from 'react';
import './App.css';
import VideoViewer from './components/VideoViewer';
import AlertPanel from './components/AlertPanel';
import StatusBar from './components/StatusBar';
import UploadVideo from './components/UploadVideo';
import { socket } from './services/socket';

function App() {
  const [alerts, setAlerts] = useState([]);
  const [systemStatus, setSystemStatus] = useState({
    models_loaded: false,
    status: 'unknown'
  });
  const [violenceDetected, setViolenceDetected] = useState(false);
  const [confidence, setConfidence] = useState(0);

  useEffect(() => {
    // Connect to SocketIO
    socket.on('connect', () => {
      console.log('Connected to server');
      setSystemStatus(prev => ({ ...prev, status: 'connected' }));
    });

    socket.on('disconnect', () => {
      console.log('Disconnected from server');
      setSystemStatus(prev => ({ ...prev, status: 'disconnected' }));
    });

    // Listen for violence alerts
    socket.on('violence_alert', (alert) => {
      console.log('Violence alert received:', alert);
      setAlerts(prev => [alert, ...prev]);
      setViolenceDetected(true);
      setConfidence(alert.confidence);
      
      // Auto-hide alert after 10 seconds
      setTimeout(() => {
        setViolenceDetected(false);
      }, 10000);
    });

    // Check system status
    fetchSystemStatus();

    return () => {
      socket.off('connect');
      socket.off('disconnect');
      socket.off('violence_alert');
    };
  }, []);

  const fetchSystemStatus = async () => {
    try {
      const response = await fetch('/api/detection/status');
      const data = await response.json();
      setSystemStatus({
        models_loaded: data.models_loaded,
        status: data.status,
        models_available: data.models_available
      });
    } catch (error) {
      console.error('Error fetching status:', error);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>VioDetect</h1>
        <p>Smart Security Monitoring System</p>
      </header>

      <StatusBar 
        status={systemStatus}
        violenceDetected={violenceDetected}
        confidence={confidence}
      />

      <div className="main-container">
        <div className="left-panel">
          <VideoViewer 
            violenceDetected={violenceDetected}
            confidence={confidence}
          />
          <UploadVideo />
        </div>

        <div className="right-panel">
          <AlertPanel alerts={alerts} />
        </div>
      </div>
    </div>
  );
}

export default App;

