import axios from 'axios';

export const api = axios.create({
  baseURL: window.APP_CONFIG?.BACKEND_API_URL || 'http://localhost:4000',
  timeout: 5000,
  headers: {
    'Content-Type': 'application/json'
  }
});

export const getMaps = async () => {
  const response = await api.get('/api/maps');
  return response.data.maps;
};

// Every kind of item that can drop: [{ kind, type, name, description }]
export const getItems = async () => {
  const response = await api.get('/api/items');
  return response.data.items;
};

// Without itemKinds, item drops are of every kind
export const createGame = async ({ playerName, roomName, mapType, roundsToWin, itemDrops, itemKinds }) => {
  const response = await api.post('/api/createGame', {
    playerName,
    roomName,
    mapType,
    roundsToWin,
    itemDrops,
    itemKinds
  });
  return response.data;
};

export const joinGame = async ({ playerName, roomCode, roomPassword, isSpectator }) => {
  const response = await api.post('/api/joinGame', {
    playerName,
    roomCode,
    roomPassword,
    isSpectator: isSpectator || false
  });
  return response.data;
};

export const getTrainingSessions = async () => {
  const response = await api.get('/api/training/sessions');
  return response.data.sessions;
};