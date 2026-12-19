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
// but the first a new map, and needs roundsToWin, as teams, which makes two teams play, does.
// disabledFeatures names the optional features that are off, and is left out when every one is on
export const createGame = async ({ playerName, roomName, mapType, roundsToWin, mapRotation, suddenDeath, teams, itemDrops, itemKinds, itemDropIntervalSec, disabledFeatures }) => {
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
    itemDropIntervalSec,
    disabledFeatures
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

// Adding a bot may take the backend 12 s, longer than the client's usual timeout
export const ADD_BOT_TIMEOUT_MS = 15000;

const botsPath = (roomId) => `/api/rooms/${encodeURIComponent(roomId)}/bots`;
const withToken = (playerToken) => ({ headers: { 'X-Player-Token': playerToken } });

// The bots of a room, in the order they were added: [{ botId, playerName }]. Any player or
// spectator of the room may ask
export const listBots = async (roomId, playerToken) => {
  const response = await api.get(botsPath(roomId), withToken(playerToken));
  if (!Array.isArray(response.data.bots)) throw new Error('The list of bots is missing');
  return response.data.bots;
};

// Only the game master may add and remove bots. botType is 'rule_based' or
// 'neural_network', which needs modelId
export const addBot = async (roomId, playerToken, { botType, modelId, playerName }) => {
  const response = await api.post(botsPath(roomId), { botType, modelId, playerName },
    { ...withToken(playerToken), timeout: ADD_BOT_TIMEOUT_MS });
  return response.data;
};

export const removeBot = async (roomId, playerToken, botId) => {
  const response = await api.delete(`${botsPath(roomId)}/${encodeURIComponent(botId)}`, withToken(playerToken));
  return response.data;
};

const roomPath = (roomId, action) => `/api/rooms/${encodeURIComponent(roomId)}/${action}`;

// Only the game master may change the room's settings: the whole settings, as a full update
// carries them, and mapType to choose a new map. During the rounds of a match the change waits for
// the next round, except the room's name, which changes at once
export const changeSettings = async (roomId, playerToken, settings) => {
  const response = await api.put(roomPath(roomId, 'settings'), settings, withToken(playerToken));
  return response.data;
};

// The game master pauses a match room at the end of a match, to change the settings before the
// next one, and resumes it
export const pauseMatch = async (roomId, playerToken) => {
  const response = await api.post(roomPath(roomId, 'pause'), {}, withToken(playerToken));
  return response.data;
};

export const resumeMatch = async (roomId, playerToken) => {
  const response = await api.post(roomPath(roomId, 'resume'), {}, withToken(playerToken));
  return response.data;
};

// Only the game master may move a player, bot or person, to team 1 or 2 of a match room with
// teams, and only between rounds
export const setPlayerTeam = async (roomId, playerToken, playerId, team) => {
  const response = await api.put(`${roomPath(roomId, 'players')}/${encodeURIComponent(playerId)}/team`, { team }, withToken(playerToken));
  return response.data;
};

// The models that neural network bots can play: [{ modelId, generation }]
export const getBotModels = async () => {
  const response = await api.get('/api/botModels');
  return response.data.models;
};
