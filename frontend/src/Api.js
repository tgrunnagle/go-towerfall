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

// Without itemKinds, item drops are of every kind. itemDropIntervalSec is the wait for the
// next item, from the start or from when the last one was taken. mapRotation gives every round
// but the first a new map, and needs roundsToWin, as teams, which makes two teams play, does
export const createGame = async ({ playerName, roomName, mapType, roundsToWin, mapRotation, suddenDeath, teams, itemDrops, itemKinds, itemDropIntervalSec }) => {
  const response = await api.post('/api/createGame', {
    playerName,
    roomName,
    mapType,
    roundsToWin,
    mapRotation,
    suddenDeath,
    teams,
    itemDrops,
    itemKinds,
    itemDropIntervalSec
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