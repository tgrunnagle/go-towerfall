import React, { useRef, useEffect, useState } from 'react';

// The room state of no room, as the game client's NO_ROOM_STATE in frontend/public/GameModule.js,
// which the page cannot import: no settings, none that wait, no match
export const NO_ROOM_STATE = Object.freeze({ settings: null, pendingSettings: null, phase: null });

const GameWrapper = ({
  roomId,
  playerId,
  playerToken,
  isSpectator,
  canSwitchRole,
  canvasSizeX,
  canvasSizeY,
  setPlayerName,
  setRoomName,
  setRoomCode,
  setRoomPassword,
  setGameMaster,
  setIsSpectator,
  setTeams,
  setRoomState,
  onPauseKey,
  onExitGame,
}) => {
  const canvasRef = useRef(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState(null);
  const [muted, setMuted] = useState(() => Boolean(window.gameInstance?.isMuted()));

  // Initialize the game
  useEffect(() => {
    if (!canvasRef.current) return;

    if (!roomId || !playerId || !playerToken || !canvasSizeX || !canvasSizeY) {
      setError('Missing required parameters');
      return;
    }

    if (!window.gameInstance) {
      setError('Game instance not found');
      return;
    }

    window.gameInstance.initGame(
      canvasRef.current,
      roomId,
      playerId,
      playerToken,
      canvasSizeX,
      canvasSizeY,
      {
        onConnectionChange: (isConnected) => {
          setConnected(isConnected);
        },
        onGameInfoChange: (info) => {
          setRoomName && setRoomName(info.roomName);
          setRoomCode && setRoomCode(info.roomCode);
          setRoomPassword && setRoomPassword(info.roomPassword);
          setPlayerName && setPlayerName(info.playerName);
        },
        onGameMasterChange: (gameMaster) => {
          setGameMaster && setGameMaster(gameMaster);
        },
        onSpectatorChange: (spectates) => {
          setIsSpectator && setIsSpectator(spectates);
        },
        onTeamsChange: (teams) => {
          setTeams && setTeams(teams);
        },
        onRoomStateChange: (roomState) => {
          setRoomState && setRoomState(roomState);
        },
        onPauseKey: (action) => {
          onPauseKey && onPauseKey(action);
        },
        onMutedChange: (isMuted) => {
          setMuted(isMuted);
        },
        onError: (errorMessage) => {
          setError(errorMessage);
        }
      }
    );

    // Clean up on unmount
    return () => { };
  }, [
    canvasSizeX,
    canvasSizeY,
    roomId,
    playerId,
    playerToken,
    canvasRef,
    setConnected,
    setPlayerName,
    setRoomName,
    setRoomCode,
    setRoomPassword,
    setGameMaster,
    setIsSpectator,
    setTeams,
    setRoomState,
    onPauseKey,
    setMuted,
    setError
  ]);

  // Handle exit game
  const handleExitGame = () => {
    if (window.gameInstance) {
      window.gameInstance.exitGame();
    }

    setRoomName && setRoomName(null);
    setRoomCode && setRoomCode(null);
    setRoomPassword && setRoomPassword(null);
    setPlayerName && setPlayerName(null);
    setGameMaster && setGameMaster(null);
    setIsSpectator && setIsSpectator(null);
    setTeams && setTeams(null);
    setRoomState && setRoomState(NO_ROOM_STATE);
    if (onExitGame) {
      onExitGame();
    }
  };

  // A clicked button keeps the focus, and Space, the dash, would press it again
  const handleSwitchRole = (event) => {
    event.currentTarget.blur();
    window.gameInstance?.switchRole();
  };

  return (
    <div className="game-wrapper">
      {error && (
        <div className="error-message">
          Error: {error}
        </div>
      )}

      {!connected && (
        <div className="connection-status">
          Connecting to server...
        </div>
      )}

      <canvas
        ref={canvasRef}
        className="game-canvas"
        style={{ '--canvas-aspect': canvasSizeX / canvasSizeY }}
      />

      <div className="game-controls">
        <button onClick={() => window.gameInstance?.toggleMuted()} className="mute-button">
          {muted ? 'Unmute (M)' : 'Mute (M)'}
        </button>
        {canSwitchRole && (
          <button onClick={handleSwitchRole} className="role-button">
            {isSpectator ? 'Play' : 'Spectate'}
          </button>
        )}
        <button onClick={handleExitGame} className="exit-button">
          Exit Game
        </button>
      </div>
    </div>
  );
};

export default GameWrapper;
