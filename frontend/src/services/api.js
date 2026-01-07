import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const uploadVideo = async (formData) => {
  return api.post('/api/detection/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
};

export const detectVideo = async (videoPath, options = {}) => {
  return api.post('/api/detection/detect', {
    video_path: videoPath,
    ...options,
  });
};

export const detectLiveFrame = async (frameData, feedId = 'default') => {
  return api.post('/api/detection/live', {
    frame: frameData,
    feed_id: feedId,
  });
};

export const getSystemStatus = async () => {
  return api.get('/api/detection/status');
};

export const getAlertHistory = async (limit = 50, feedId = null) => {
  const params = { limit };
  if (feedId) params.feed_id = feedId;
  return api.get('/api/alerts/history', { params });
};

export const acknowledgeAlert = async (alertId) => {
  return api.post(`/api/alerts/${alertId}/acknowledge`);
};

export const getAlertStats = async () => {
  return api.get('/api/alerts/stats');
};

export default api;

