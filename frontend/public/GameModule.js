import GameStateManager from './GameStateManager.js';
import { Constants } from './Constants.js';
import { shouldSendAim } from './Aim.js';
import { findPad, readPad } from './Gamepad.js';
import { ITEM_VOTE_KEYS } from './ItemVote.js';
import { TEAM_SWITCH_KEY } from './TeamSwitch.js';
import { PAUSE_KEY, pauseKeyAction } from './Pause.js';
import { isRoundStart } from './MatchScore.js';
import { sprites } from './Sprites.js';
import { drawItemIcon } from './ItemIcon.js';
import { drawMapPreview } from './MapPreview.js';

const defaultOptions = () => {
  return {
    serverUrl: (window.APP_CONFIG?.BACKEND_WS_URL || 'ws://localhost:4000') + '/ws',
    onConnectionChange: null,
    onGameInfoChange: null,
    onGameMasterChange: null,
    onSpectatorChange: null,
    onTeamsChange: null,
    onRoomStateChange: null,
    onPauseKey: null,
    onMutedChange: null,
    onError: null,
  };
}

// How long after a connection dropped the client tries to get it back
const RECONNECT_DELAY_MS = 2000;

// The room state of no room: no settings, none that wait, no match
const NO_ROOM_STATE = Object.freeze({ settings: null, pendingSettings: null, phase: null });

// The players of a match with teams, as [{ playerId, name, team, nextTeam }] in join order,
// where nextTeam is the other team for one that goes there at the next round, or null in a room
// without teams: free play, and a match whose scores have no team
const teamsOf = (match) => {
  const scores = (match?.scores ?? []).filter(({ team }) => team);
  return scores.length > 0 ? scores.map(({ playerId, name, team, nextTeam }) => ({ playerId, name, team, ...(nextTeam && { nextTeam }) })) : null;
};

// What can hold a key down. The server holds one state per key, whichever device it is from
const KEYBOARD = 'keyboard';
const PAD = 'pad';

// The server's name for the key of a keyboard event, or null if the game does not use it
const gameKey = (e) => {
  const key = e.key === ' ' ? 'SPACE' : e.key.toUpperCase();
  return ['W', 'A', 'S', 'D', 'SPACE'].includes(key) ? key : null;
}

// Whether a key press goes to a field that takes text, where it is typed rather than played
const isTextField = (target) => Boolean(target?.closest?.('input:not([type="checkbox"]), textarea'));

// Whether a click is in a window over the page, such as the window of settings, whose buttons may
// lie over the room: it is the window's, not a shot or a catch
const isInDialog = (target) => Boolean(target?.closest?.('dialog'));

class Game {
  constructor(options = {}) {
    this.gameInitialized = false;

    // Options and callbacks
    this.options = {
      ...defaultOptions(),
      ...options
    };

    // Canvas and rendering
    this.canvas = null;
    this.ctx = null;
    // Size of the game world in game pixels. CSS decides how large it is shown.
    this.canvasSizeX = 0;
    this.canvasSizeY = 0;

    // Game state
    this.playerInfo = null;
    this.roomInfo = null;
    // Who may manage the room's bots, as { id, name, isYou }, or null when the room has none
    this.gameMaster = null;
    // Whether this person spectates, from the newest full update, or null before the first one
    this.isSpectator = null;
    // The players of a match room with teams, from the scores of the newest full update, as
    // [{ playerId, name, team, nextTeam? }] in join order, or null in a room without teams
    this.teams = null;
    // The room's settings from the newest full update, those that wait for the next round and the
    // phase of its match, as { settings, pendingSettings, phase }, each null without one, as in a
    // training room, while nothing waits and in free play
    this.roomState = NO_ROOM_STATE;
    // The held keys, in the order they were pressed: key -> Set of the devices that hold it
    this.keysPressed = new Map();
    // What the controller did in the last frame (see readPad in Gamepad.js), null while it is not read
    this.padState = null;
    this.lastAimSentMs = null;
    this.lastSentAim = null;
    // Last mouse position in the window as {clientX, clientY}, null until the
    // mouse moves. Converted to game coordinates each frame, since the canvas
    // can be resized or moved under a still mouse.
    this.mousePosition = null;
    this.gameStateManager = new GameStateManager();

    // Animation
    this.animationFrame = null;
    this.isRunning = false;

    // WebSocket
    this.wsConnected = false;
    this.socket = null;
    this.reconnectTimeout = null;

    // Bind methods
    this.initGame = this.initGame.bind(this);
    this.cleanupGame = this.cleanupGame.bind(this);
    this.connect = this.connect.bind(this);
    this.exitGame = this.exitGame.bind(this);
    this.sendMessage = this.sendMessage.bind(this);
    this.handleMessage = this.handleMessage.bind(this);
    this.handleRejoinGameResponse = this.handleRejoinGameResponse.bind(this);
    this.handleGameStateUpdate = this.handleGameStateUpdate.bind(this);
    this.handleSpectatorsUpdate = this.handleSpectatorsUpdate.bind(this);
    this.handleExitGameResponse = this.handleExitGameResponse.bind(this);
    this.handleErrorMessage = this.handleErrorMessage.bind(this);
    this.rejoinGame = this.rejoinGame.bind(this);
    this.handleKeyDown = this.handleKeyDown.bind(this);
    this.handleKeyUp = this.handleKeyUp.bind(this);
    this.handleBlur = this.handleBlur.bind(this);
    this.handleCanvasMouseMove = this.handleCanvasMouseMove.bind(this);
    this.handleCanvasMouseDown = this.handleCanvasMouseDown.bind(this);
    this.handleCanvasMouseUp = this.handleCanvasMouseUp.bind(this);
    this.animate = this.animate.bind(this);
    this.unlockSounds = this.unlockSounds.bind(this);

    // Browsers allow sound from the first click or key on the page, in the lobby
    // too. Never removed: a browser can suspend the sound again.
    document.addEventListener('mousedown', this.unlockSounds);
    window.addEventListener('keydown', this.unlockSounds);
  }

  // Initialize the game with a canvas element and connect to its room. For the game
  // that is already open, only the canvas and the callbacks change.
  initGame(
    canvasElement,
    roomId,
    playerId,
    playerToken,
    canvasSizeX,
    canvasSizeY,
    callbacks = {}
  ) {
    // The browser's Back button leaves a game without exiting it
    if (this.gameInitialized && !this.isOpenGame(roomId, playerId)) this.exitGame();

    // Update canvas reference
    this.canvas = canvasElement;
    this.ctx = this.canvas.getContext('2d');

    // Set up canvas
    this.canvasSizeX = canvasSizeX;
    this.canvasSizeY = canvasSizeY;
    this.gameStateManager.setCanvasSize(canvasSizeX, canvasSizeY);

    // Prevent context menu on right click
    this.canvas.addEventListener('contextmenu', e => e.preventDefault());

    // Update callbacks
    if (callbacks.onConnectionChange) {
      this.options.onConnectionChange = callbacks.onConnectionChange;
      this.options.onConnectionChange(this.wsConnected);
    }
    if (callbacks.onGameInfoChange) this.options.onGameInfoChange = callbacks.onGameInfoChange;
    if (callbacks.onGameMasterChange) {
      this.options.onGameMasterChange = callbacks.onGameMasterChange;
      this.options.onGameMasterChange(this.gameMaster);
    }
    if (callbacks.onSpectatorChange) {
      this.options.onSpectatorChange = callbacks.onSpectatorChange;
      this.options.onSpectatorChange(this.isSpectator);
    }
    if (callbacks.onTeamsChange) {
      this.options.onTeamsChange = callbacks.onTeamsChange;
      this.options.onTeamsChange(this.teams);
    }
    if (callbacks.onRoomStateChange) {
      this.options.onRoomStateChange = callbacks.onRoomStateChange;
      this.options.onRoomStateChange(this.roomState);
    }
    if (callbacks.onPauseKey) this.options.onPauseKey = callbacks.onPauseKey;
    if (callbacks.onMutedChange) this.options.onMutedChange = callbacks.onMutedChange;
    if (callbacks.onError) this.options.onError = callbacks.onError;

    // Start animation loop if not already running
    if (!this.isRunning) {
      this.isRunning = true;
      this.animationFrame = requestAnimationFrame(this.animate);
    }

    if (this.gameInitialized) return this;

    this.gameInitialized = true;
    console.log("Initializing Game...");
    sprites.load();

    // Set up keyboard controls
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
    document.addEventListener('mousemove', this.handleCanvasMouseMove);
    document.addEventListener('mousedown', this.handleCanvasMouseDown);
    document.addEventListener('mouseup', this.handleCanvasMouseUp);

    this.playerInfo = { playerId, playerToken };
    this.roomInfo = { roomId };
    this.connect();

    return this; // For chaining
  }

  // Not a game that has given up on its connection, as after a refused rejoin
  isOpenGame(roomId, playerId) {
    return Boolean(this.socket || this.reconnectTimeout)
      && this.roomInfo?.roomId === roomId
      && this.playerInfo?.playerId === playerId;
  }

  // Clean up resources
  cleanupGame() {
    console.log("Cleaning up Game...")
    this.gameInitialized = false;
    this.closeConnection();

    // Remove event listeners
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
    document.removeEventListener('mousemove', this.handleCanvasMouseMove);
    document.removeEventListener('mousedown', this.handleCanvasMouseDown);
    document.removeEventListener('mouseup', this.handleCanvasMouseUp);

    // Reset canvas
    if (this.canvas) this.canvas.style.cursor = '';
    this.canvas = null;
    this.ctx = null;

    // Reset game state
    this.playerInfo = null;
    this.roomInfo = null;
    this.setGameMaster(null);
    this.setIsSpectator(null);
    this.setTeams(null);
    this.setRoomState(NO_ROOM_STATE);
    this.keysPressed.clear();
    this.padState = null;
    this.mousePosition = null;
    this.lastSentAim = null;
    this.gameStateManager.reset();

    // Reset animation. The next game can start before the requested frame, and requests its own.
    this.isRunning = false;
    cancelAnimationFrame(this.animationFrame);
    this.animationFrame = null;

    // Options
    this.options = defaultOptions();

    return this; // For chaining
  }

  // WebSocket connection management
  // Opens the connection of the game, whose URL names the room. Its events count only
  // while it is the current one, since a closed connection can still deliver some.
  connect() {
    if (this.socket) {
      return;
    }

    const ws = new WebSocket(`${this.options.serverUrl}?roomId=${encodeURIComponent(this.roomInfo.roomId)}`);
    this.socket = ws;
    const whileCurrent = (handler) => (event) => {
      if (this.socket === ws) handler(event);
    };

    ws.onopen = whileCurrent(() => {
      console.log('WebSocket Connected');
      this.wsConnected = true;
      if (this.options.onConnectionChange) {
        this.options.onConnectionChange(true);
      }
      this.rejoinGame();
    });

    ws.onclose = whileCurrent((event) => {
      console.log(`WebSocket Disconnected: Code ${event.code}, Reason: ${event.reason}`);
      this.socket = null;
      this.wsConnected = false;

      // Notify connection change
      if (this.options.onConnectionChange) {
        this.options.onConnectionChange(false);
      }

      // Only try to reconnect if this wasn't an intentional close or browser navigation
      // 1000: Normal closure, 1001: Going away (page navigation/refresh)
      if (event.code !== 1000 && event.code !== 1001) {
        console.log('Scheduling reconnect attempt...');

        this.reconnectTimeout = setTimeout(() => {
          this.reconnectTimeout = null;
          this.connect();
        }, RECONNECT_DELAY_MS);
      }
    });

    ws.onerror = whileCurrent((error) => {
      console.error('WebSocket Error:', error);
      if (this.options.onError) {
        this.options.onError('Connection error');
      }
    });

    ws.onmessage = whileCurrent(this.handleMessage);
  }

  // Closes the connection normally, if there is one, and ends the attempts to get it back
  closeConnection() {
    clearTimeout(this.reconnectTimeout);
    this.reconnectTimeout = null;
    this.wsConnected = false;
    const ws = this.socket;
    this.socket = null;
    ws?.close(1000);
  }

  exitGame() {
    // Send exit game message if we're in a game
    if (this.wsConnected && this.playerInfo && this.roomInfo) {
      this.sendMessage('ExitGame', {});
    }
    this.cleanupGame();
  }

  // Send a message to the server
  sendMessage(type, payload) {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      console.error('Cannot send message, socket not connected', this.socket, this.socket?.readyState);
      return false;
    }

    const message = {
      type,
      payload
    };

    try {
      this.socket.send(JSON.stringify(message));
      return true;
    } catch (error) {
      console.error('Error sending message:', error);
      return false;
    }
  }

  // Handle incoming WebSocket messages
  handleMessage(event) {
    try {
      const message = JSON.parse(event.data);
      switch (message.type) {
        case 'RejoinGameResponse':
          this.handleRejoinGameResponse(message.payload);
          break;
        case 'GameState':
          this.handleGameStateUpdate(message.payload);
          break;
        case 'Spectators':
          this.handleSpectatorsUpdate(message.payload);
          break;
        case 'ExitGameResponse':
          this.handleExitGameResponse(message.payload);
          break;
        case 'ErrorMessage':
          this.handleErrorMessage(message.payload);
          break;
        default:
          console.log('Unhandled message type:', message.type);
      }
    } catch (error) {
      console.error('Error parsing message:', error);
    }
  }

  handleRejoinGameResponse(payload) {
    if (!payload.success) {
      // Another attempt would be refused too. The page is not told of the close, or it would say it is connecting.
      this.closeConnection();
      if (this.options.onError) {
        this.options.onError(payload.error || 'Failed to rejoin game');
      }
      return;
    }

    console.log('Successfully rejoined game');

    // The updates that follow are numbered by this room, which may be another one
    this.gameStateManager.startUpdateOrder();

    // Update room info
    this.roomInfo = {
      ...(this.roomInfo || {}),
      roomName: payload.roomName,
      roomCode: payload.roomCode,
      roomPassword: payload.roomPassword
    };
    this.playerInfo = {
      ...(this.playerInfo || {}),
      playerName: payload.playerName,
      playerId: payload.playerId,
    };

    this.gameStateManager.setCurrentPlayerObjectId(payload.playerId);
    this.gameStateManager.blockLayer.setTheme(payload.mapTheme);

    // After a dropped connection, the error is over and the server holds no key
    if (this.options.onError) {
      this.options.onError(null);
    }
    this.resendMoveKeys();

    // Notify game info change
    if (this.options.onGameInfoChange) {
      this.options.onGameInfoChange({
        ...this.roomInfo,
        ...this.playerInfo,
      });
    }
  }

  handleGameStateUpdate(payload) {
    const previousMatch = this.gameStateManager.match;
    // Only a full update says who the game master is and holds every player, and one older than the
    // last full update applied may be out of date
    const isNewestFullUpdate = payload.fullUpdate && !(payload.seq < this.gameStateManager.fullUpdateSeq);
    this.gameStateManager.handleGameStateUpdate(payload);
    if (isNewestFullUpdate) {
      const id = payload.gameMasterId;
      this.setGameMaster(id ? { id, name: payload.gameMasterName ?? '', isYou: id === this.playerInfo?.playerId } : null);
      this.setIsSpectator(!(this.playerInfo?.playerId in (payload.objectStates ?? {})));
      this.setTeams(teamsOf(payload.match));
    }
    if (isRoundStart(previousMatch, this.gameStateManager.match)) this.resendMoveKeys();
    const { settings, pendingSettings, match } = this.gameStateManager;
    this.setRoomState({ settings, pendingSettings, phase: match?.phase ?? null });
  }

  // Sets the room's settings, those that wait and the phase of its match, and tells the page if
  // any changed
  setRoomState(roomState) {
    const same = roomState.phase === this.roomState.phase
      && JSON.stringify(roomState.settings) === JSON.stringify(this.roomState.settings)
      && JSON.stringify(roomState.pendingSettings) === JSON.stringify(this.roomState.pendingSettings);
    if (same) return;
    this.roomState = roomState;
    if (this.options.onRoomStateChange) this.options.onRoomStateChange(roomState);
  }

  // Sets the players of the teams, and tells the page if they changed
  setTeams(teams) {
    if (JSON.stringify(teams) === JSON.stringify(this.teams)) return;
    this.teams = teams;
    if (this.options.onTeamsChange) this.options.onTeamsChange(teams);
  }

  // Sets who the game master is, and tells the page if that changed
  setGameMaster(gameMaster) {
    this.gameStateManager.isGameMaster = Boolean(gameMaster?.isYou);
    const same = gameMaster === this.gameMaster || (gameMaster && this.gameMaster
      && gameMaster.id === this.gameMaster.id && gameMaster.name === this.gameMaster.name && gameMaster.isYou === this.gameMaster.isYou);
    if (same) return;
    this.gameMaster = gameMaster;
    if (this.options.onGameMasterChange) this.options.onGameMasterChange(gameMaster);
  }

  // Sets whether this person spectates, and tells the page if that changed
  setIsSpectator(isSpectator) {
    if (isSpectator === this.isSpectator) return;
    this.isSpectator = isSpectator;
    // The server has dropped the item vote of a player who spectates now
    if (isSpectator) this.gameStateManager.itemVote.choose(null);
    if (this.options.onSpectatorChange) this.options.onSpectatorChange(isSpectator);
  }

  // Asks the server to make a spectator of this player, or a player of this spectator. The next full
  // update shows the new role
  switchRole() {
    if (this.isSpectator === null) return;
    this.sendMessage('SetSpectator', { isSpectator: !this.isSpectator });
  }

  handleSpectatorsUpdate(payload) {
    this.gameStateManager.handleSpectatorsUpdate(payload);
  }

  handleExitGameResponse(payload) {
    console.log("Exit game response:", payload);
  }

  handleErrorMessage(payload) {
    console.error('Server error:', payload);

    if (this.options.onError) {
      this.options.onError(payload.message || 'Server error');
    }
  }

  // Joins the connection to the room as the player of the game
  rejoinGame() {
    this.sendMessage('RejoinGame', {
      roomId: this.roomInfo.roomId,
      playerId: this.playerInfo.playerId,
      playerToken: this.playerInfo.playerToken
    });
  }

  // Sound
  unlockSounds() {
    this.gameStateManager.sounds.unlock();
  }

  isMuted() {
    return this.gameStateManager.sounds.muted;
  }

  toggleMuted() {
    this.gameStateManager.sounds.setMuted(!this.isMuted());
    if (this.options.onMutedChange) {
      this.options.onMutedChange(this.isMuted());
    }
  }

  // Input handling
  // Whether a key press means to mute. Not a shortcut such as Cmd+M, nor typing
  // in the lobby, where these listeners stay after the browser's Back button.
  isMuteKey(e) {
    return e.key.toUpperCase() === 'M' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey
      && !e.target?.closest?.('input, select, textarea');
  }

  handleKeyDown(e) {
    if (this.isMuteKey(e)) this.toggleMuted();
    if (this.isItemVoteKey(e)) this.voteForItem(ITEM_VOTE_KEYS.indexOf(e.key), performance.now());
    if (this.isTeamSwitchKey(e)) this.switchTeam();
    if (this.isPauseKey(e)) this.pressPauseKey();

    const key = gameKey(e);
    // The browser's Back button leaves the game without a cleanup, and the keys
    // then belong to the lobby's text fields. The keys typed into a text field of
    // the game page, such as the room's name, are not the game's either
    if (!key || !this.canvas?.isConnected || isTextField(e.target)) return;

    // Space would scroll the page, also while it repeats
    if (key === 'SPACE') e.preventDefault();
    if (e.repeat) return;

    if (key === 'SPACE') {
      // With no key held the dash follows the aim, so the server needs the newest
      const now = performance.now();
      this.updateAim(now);
      this.sendDirection(now, { immediately: true });
    }
    this.pressKey(key, KEYBOARD);
  }

  // Whether a key press means to vote for a candidate of the item vote, as with isMuteKey
  isItemVoteKey(e) {
    return ITEM_VOTE_KEYS.includes(e.key) && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey
      && Boolean(this.canvas?.isConnected) && !e.target?.closest?.('input, select, textarea');
  }

  // Whether a key press means to switch teams, as with isMuteKey
  isTeamSwitchKey(e) {
    return e.key.toUpperCase() === TEAM_SWITCH_KEY && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey
      && Boolean(this.canvas?.isConnected) && !e.target?.closest?.('input, select, textarea');
  }

  // Whether a key press means to pause or resume, as with isMuteKey. A checkbox of the window of
  // settings does not take the key, so that O resumes from it too
  isPauseKey(e) {
    return e.key.toUpperCase() === PAUSE_KEY && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey
      && Boolean(this.canvas?.isConnected) && !e.target?.closest?.('input:not([type="checkbox"]), select, textarea');
  }

  // Tells the page to pause or resume, if the game master may now. O does nothing for anybody else
  pressPauseKey() {
    const action = pauseKeyAction(this.gameStateManager.match, this.gameStateManager.isGameMaster);
    if (action && this.options.onPauseKey) this.options.onPauseKey(action);
  }

  // Switches the current player to the other team, if it may, at once or during a round at the
  // next one: with T or the controller's View
  switchTeam() {
    if (this.gameStateManager.canSwitchTeam()) this.sendMessage('SwitchTeam', {});
  }

  // Votes for the candidate of the item vote at a place from 0, if the player can vote now
  voteForItem(index, timestamp) {
    const kind = this.gameStateManager.itemVoteKind(index, timestamp);
    if (!kind) return;
    this.sendMessage('ItemVote', { kind });
    this.gameStateManager.itemVote.choose(kind);
  }

  handleKeyUp(e) {
    const key = gameKey(e);
    // A key released when the window lost focus has had its key-up
    if (!this.keysPressed.get(key)?.has(KEYBOARD)) return;

    // Space would press a focused button
    if (key === 'SPACE') e.preventDefault();
    this.releaseKey(key, KEYBOARD);
  }

  // Without focus the window gets no key-ups, and the server would go on
  // steering by the keys it believes are held
  handleBlur() {
    this.releaseKeys(KEYBOARD);
    this.losePad();
  }

  // Presses a key for a device. The server has it already if another device holds it.
  pressKey(key, device) {
    const devices = this.keysPressed.get(key) ?? new Set();
    const isHeldByOther = [...devices].some(other => other !== device);
    this.keysPressed.set(key, devices.add(device));
    if (!isHeldByOther) this.sendMessage('Key', { key, isDown: true });
  }

  // Releases a key a device holds. It stays down while another device holds it.
  releaseKey(key, device) {
    const devices = this.keysPressed.get(key);
    if (!devices?.delete(device) || devices.size > 0) return;
    this.keysPressed.delete(key);
    this.sendMessage('Key', { key, isDown: false });
  }

  releaseKeys(device) {
    [...this.keysPressed.keys()].forEach(key => this.releaseKey(key, device));
  }

  // The server forgets the held keys when it places the players for a round, and when a
  // player rejoins. Only the keys to walk are pressed again, in the order they were
  // pressed: W, S and Space act when they are pressed, not while they are held.
  resendMoveKeys() {
    [...this.keysPressed.keys()]
      .filter(key => key === 'A' || key === 'D')
      .forEach(key => this.sendMessage('Key', { key, isDown: true }));
  }

  // Converts a mouse position in the window ({clientX, clientY}, such as a mouse
  // event) to game coordinates, which differ from page pixels because the canvas is scaled to fit the window
  toGameCoordinates(e) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left - this.canvas.clientLeft) * this.canvasSizeX / this.canvas.clientWidth,
      y: (e.clientY - rect.top - this.canvas.clientTop) * this.canvasSizeY / this.canvas.clientHeight,
    };
  }

  handleCanvasMouseMove(e) {
    // Browsers also send this event when the page moves under a still mouse
    const { clientX, clientY } = this.mousePosition ?? {};
    if (e.clientX !== clientX || e.clientY !== clientY) this.aimWithMouse(e);
  }

  aimWithMouse({ clientX, clientY }) {
    this.mousePosition = { clientX, clientY };
    this.gameStateManager.endPadAim();
  }

  handleCanvasMouseDown(e) {
    if (isInDialog(e.target)) return;
    this.aimWithMouse(e);

    // Only handle left (0) and right (2) clicks
    // https://developer.mozilla.org/en-US/docs/Web/API/MouseEvent/button
    if (e.button !== 0 && e.button !== 2) return;
    
    const point = this.toGameCoordinates(e);
    if (e.button === 0) this.startDraw(point);
    else this.catchOrCancel(point);
  }

  handleCanvasMouseUp(e) {
    // Only handle left (0) and right (2) clicks
    if (e.button !== 0 && e.button !== 2) return;
    if (isInDialog(e.target)) return;

    const point = this.toGameCoordinates(e);
    if (e.button === 0) this.releaseDraw(point);
    else this.sendClick(2, false, point);
  }

  // Starts to draw the bow. The server drops a point outside the room.
  startDraw(point) {
    this.sendClick(0, true, point);
  }

  // Shoots from the player towards the point
  releaseDraw(point) {
    this.sendClick(0, false, point);
  }

  // Cancels a drawn shot, or else catches arrows. The point does not matter.
  catchOrCancel(point) {
    this.sendClick(2, true, point);
  }

  sendClick(button, isDown, { x, y }) {
    this.sendMessage('Click', { x, y, isDown, button });
  }

  // Only for a player whose game is on the page, and not while another window has the focus
  isPadRead() {
    return Boolean(this.canvas?.isConnected) && this.gameStateManager.hasCurrentPlayer() && document.hasFocus();
  }

  // Reads the controller into padState, lets go of what a lost one held, and lets it aim.
  // Returns what it did in the last frame and does now as { before, now }, or null without
  // a controller and when the reading starts.
  updatePad() {
    const pad = this.isPadRead() ? findPad() : null;
    if (!pad || pad.index !== this.padState?.index) this.losePad();
    if (!pad) return null;

    const before = this.padState;
    // A dead player votes with the D-pad, which moves a living one
    const now = readPad(pad, before, { votes: this.gameStateManager.isCurrentPlayerDead() });
    this.padState = now;
    if (now.isButtonPressed) this.unlockSounds();
    if (now.isButtonPressed || now.aimAngle != null) this.gameStateManager.handlePadAim(now.aimAngle);
    return before && { before, now };
  }

  // Sends what changed on the controller, except the aim
  sendPadChanges({ before, now }, timestamp) {
    if (now.votePressed != null) this.voteForItem(now.votePressed, timestamp);
    if (now.isTeamSwitchPressed) this.switchTeam();
    before.keys.filter(key => !now.keys.includes(key)).forEach(key => this.releaseKey(key, PAD));
    now.keys.filter(key => !before.keys.includes(key)).forEach(key => this.pressKey(key, PAD));

    if (now.isCatchPressed) this.catchOrCancel(this.roomCentre());
    if (now.isDrawing && !before.isDrawing) this.startDraw(this.roomCentre());
    if (!now.isDrawing && before.isDrawing) {
      this.releaseDraw(this.gameStateManager.pointAlongAim(Constants.PAD_SHOT_DISTANCE_PX));
    }
  }

  // Lets go of everything the controller holds when it can no longer be read. A draw is
  // cancelled, since its release would shoot.
  losePad() {
    this.releaseKeys(PAD);
    if (this.padState?.isDrawing) this.catchOrCancel(this.roomCentre());
    this.padState = null;
  }

  // A point inside the room wherever the player is
  roomCentre() {
    return { x: this.canvasSizeX / 2, y: this.canvasSizeY / 2 };
  }

  // Points the current player at the mouse, or where the controller aims if that was used last
  updateAim(timestamp) {
    if (this.mousePosition && this.gameStateManager.aimAngle == null) {
      const { x, y } = this.toGameCoordinates(this.mousePosition);
      this.gameStateManager.handleMouseMove(x, y);
    }
    this.gameStateManager.updateAim(timestamp);
  }

  // Sends the player's aim when the server's differs, at a limited rate unless
  // it has to go out immediately
  sendDirection(timestamp, { immediately = false } = {}) {
    const aimState = this.gameStateManager.getAimState();
    const shouldSend = shouldSendAim(aimState, {
      socketOpen: this.socket?.readyState === WebSocket.OPEN,
      nowMs: timestamp,
      lastSentMs: immediately ? null : this.lastAimSentMs,
      // The server's last state may be older than the last aim sent
      lastSentAim: immediately ? this.lastSentAim : null,
    });
    if (!shouldSend) return;

    this.lastAimSentMs = timestamp;
    this.lastSentAim = aimState.aim;
    this.sendMessage('ClientState', { dir: aimState.aim });
  }

  // Rendering
  // Matches the canvas resolution to its displayed size, so that scaling it up
  // stays sharp, and scales drawing from game coordinates to that resolution
  updateCanvasScale() {
    const pixelRatio = window.devicePixelRatio || 1;
    const width = Math.round(this.canvas.clientWidth * pixelRatio);
    const height = Math.round(this.canvas.clientHeight * pixelRatio);
    // Setting the size clears the canvas, so only do it on a change
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;
    this.ctx.setTransform(width / this.canvasSizeX, 0, 0, height / this.canvasSizeY, 0, 0);
  }

  // Hides the system cursor over the canvas while the reticle stands in for it
  updateCursor() {
    const cursor = this.gameStateManager.isReticleShown() ? 'none' : '';
    if (this.canvas.style.cursor !== cursor) this.canvas.style.cursor = cursor;
  }

  animate(timestamp) {
    if (!this.isRunning) return;

    const padChanges = this.updatePad();
    this.updateAim(timestamp);
    // A dash may follow the aim, so the server needs the newest before it
    const isPadDash = padChanges?.now.keys.includes('SPACE') && !padChanges.before.keys.includes('SPACE');
    this.sendDirection(timestamp, { immediately: isPadDash });
    if (padChanges) this.sendPadChanges(padChanges, timestamp);
    this.updateCanvasScale();
    this.updateCursor();
    this.gameStateManager.render(this.ctx, timestamp);
    this.animationFrame = requestAnimationFrame(this.animate);
  }
}

// Create a singleton instance
const gameInstance = new Game();
console.log("Game instance created");
window.gameInstance = gameInstance;
// For the lobby, which is React's and cannot import from here
window.drawItemIcon = drawItemIcon;
window.drawMapPreview = drawMapPreview;

export default gameInstance;
