import React, { useRef, useEffect, useState } from 'react';
import './VideoViewer.css';
import { detectLiveFrame } from '../services/api';

const VideoViewer = ({ violenceDetected, confidence }) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [stream, setStream] = useState(null);
  const [processing, setProcessing] = useState(false);

  useEffect(() => {
    return () => {
      // Cleanup stream on unmount
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
      }
    };
  }, [stream]);

  const startCamera = async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      
      setStream(mediaStream);
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
        setIsStreaming(true);
        startProcessing();
      }
    } catch (error) {
      console.error('Error accessing camera:', error);
      alert('Could not access camera. Please check permissions.');
    }
  };

  const stopCamera = () => {
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
    setIsStreaming(false);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  };

  const startProcessing = () => {
    const processFrame = async () => {
      if (!isStreaming || !videoRef.current || processing) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video.readyState === video.HAVE_ENOUGH_DATA && canvas) {
        setProcessing(true);
        
        // Draw frame to canvas
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        // Convert to base64
        const frameData = canvas.toDataURL('image/jpeg', 0.8);

        try {
          // Send frame for detection
          await detectLiveFrame(frameData, 'camera_feed');
        } catch (error) {
          console.error('Error processing frame:', error);
        }

        setProcessing(false);
      }

      // Process at ~1 FPS
      setTimeout(processFrame, 1000);
    };

    processFrame();
  };

  useEffect(() => {
    if (isStreaming && !processing) {
      startProcessing();
    }
  }, [isStreaming]);

  return (
    <div className="video-viewer">
      <div className="video-container">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          className="video-element"
          style={{
            border: violenceDetected ? '5px solid #ff4444' : '5px solid #4caf50',
            boxShadow: violenceDetected 
              ? '0 0 20px rgba(255, 68, 68, 0.5)' 
              : '0 0 20px rgba(76, 175, 80, 0.3)'
          }}
        />
        <canvas ref={canvasRef} width="640" height="480" style={{ display: 'none' }} />
        
        {violenceDetected && (
          <div className="violence-overlay">
            <div className="alert-banner">
              <h2>⚠️ VIOLENCE DETECTED</h2>
              <p>Confidence: {(confidence * 100).toFixed(1)}%</p>
            </div>
          </div>
        )}

        {!isStreaming && (
          <div className="video-placeholder">
            <p>Click "Start Camera" to begin monitoring</p>
          </div>
        )}
      </div>

      <div className="video-controls">
        {!isStreaming ? (
          <button onClick={startCamera} className="btn btn-primary">
            📹 Start Camera
          </button>
        ) : (
          <button onClick={stopCamera} className="btn btn-danger">
            ⏹ Stop Camera
          </button>
        )}
        
        <div className="status-indicator">
          <span className={`status-dot ${isStreaming ? 'active' : 'inactive'}`}></span>
          <span>{isStreaming ? 'Monitoring' : 'Stopped'}</span>
        </div>
      </div>
    </div>
  );
};

export default VideoViewer;

