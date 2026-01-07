import React, { useState } from 'react';
import './UploadVideo.css';
import { uploadVideo } from '../services/api';

const UploadVideo = () => {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    setFile(e.target.files[0]);
    setResult(null);
    setError(null);
  };

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a video file');
      return;
    }

    setUploading(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('video', file);

      const response = await uploadVideo(formData);
      setResult(response.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="upload-video">
      <h3>📤 Upload Video for Detection</h3>
      
      <div className="upload-controls">
        <input
          type="file"
          accept="video/*"
          onChange={handleFileChange}
          className="file-input"
          id="video-upload"
        />
        <label htmlFor="video-upload" className="file-label">
          {file ? file.name : 'Choose Video File'}
        </label>
        
        <button
          onClick={handleUpload}
          disabled={!file || uploading}
          className="btn-upload"
        >
          {uploading ? 'Processing...' : 'Upload & Detect'}
        </button>
      </div>

      {error && (
        <div className="error-message">
          ❌ {error}
        </div>
      )}

      {result && (
        <div className={`result-message ${result.detection_results?.violence_detected ? 'violence' : 'safe'}`}>
          {result.detection_results?.violence_detected ? (
            <>
              <h4>⚠️ Violence Detected!</h4>
              <p>Confidence: {(result.detection_results.confidence * 100).toFixed(1)}%</p>
            </>
          ) : (
            <>
              <h4>✅ No Violence Detected</h4>
              <p>Confidence: {(result.detection_results?.confidence * 100).toFixed(1)}%</p>
            </>
          )}
          {result.processing_time && (
            <p className="processing-time">
              Processing time: {result.processing_time.toFixed(2)}s
            </p>
          )}
        </div>
      )}
    </div>
  );
};

export default UploadVideo;

