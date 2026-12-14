import { GameStateManager } from '../public/GameStateManager.js';

export const PLAYER_ID = 'player-1';

export const playerUpdate = (state) => ({
    objectStates: {
        [PLAYER_ID]: { id: PLAYER_ID, objectType: 'player', x: 100, y: 100, dx: 0, dy: 0, dead: false, dir: 3 * Math.PI / 2, ...state },
    },
});

export const managerWithPlayer = () => {
    const manager = new GameStateManager();
    manager.setCurrentPlayerObjectId(PLAYER_ID);
    manager.handleGameStateUpdate(playerUpdate());
    return manager;
};

// Imports the game client with fakes for the browser globals it uses, and
// returns it with a socket that records what it is sent. The module exports one
// shared game, so the state a test leaves in it is reset here.
export const loadGame = async () => {
    globalThis.window = new EventTarget();
    globalThis.document = new EventTarget();
    globalThis.requestAnimationFrame = () => 0;
    globalThis.WebSocket = class {
        static OPEN = 1;
        static CLOSED = 3;
        readyState = 1;
        sent = [];
        send(message) { this.sent.push(JSON.parse(message)); }
    };
    const { default: game } = await import('../public/GameModule.js');
    game.gameStateManager = managerWithPlayer();
    game.gameStateManager.render = () => {};
    game.updateCanvasScale = () => {};
    game.canvas = { style: {}, isConnected: true };
    game.isRunning = true;
    game.keysPressed.clear();
    game.lastAimSentMs = null;
    game.lastSentAim = null;
    game.mousePosition = null;
    game.socket.sent = [];
    game.socket.readyState = WebSocket.OPEN;
    return game;
};
