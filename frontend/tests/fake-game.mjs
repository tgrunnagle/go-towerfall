import assert from 'node:assert/strict';

import { wrapAngle } from '../public/Aim.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import { fakePad } from './fake-browser.mjs';

export const PLAYER_ID = 'player-1';

export const playerUpdate = (state) => ({
    objectStates: {
        [PLAYER_ID]: { id: PLAYER_ID, objectType: 'player', x: 100, y: 100, dx: 0, dy: 0, dead: false, dir: 3 * Math.PI / 2, ...state },
    },
});

// The candidates of the item vote of voteUpdate
export const VOTE_KINDS = ['bomb', 'shield', 'swap'];

// An update of a round in play, with an item vote that ends 10 s after it was read, now, and
// the current player dead or alive
export const voteUpdate = ({ seq, dead, itemVote = { kinds: VOTE_KINDS, endMs: 70_000 } }) => ({
    seq,
    simTimeMs: 60_000,
    ...playerUpdate({ dead }),
    match: { phase: 'playing', round: 1, roundsToWin: 3, winnerId: '', winnerName: '', scores: [], itemVote },
});

export const managerWithPlayer = () => {
    const manager = new GameStateManager();
    manager.setCurrentPlayerObjectId(PLAYER_ID);
    manager.handleGameStateUpdate(playerUpdate());
    return manager;
};

// Imports the game client with fakes for the browser globals it uses, and
// returns it with a socket that records what it is sent. A socket the game opens
// itself records in the same list. The module exports one shared game, so the state
// a test leaves in it is reset here.
export const loadGame = async () => {
    const sent = [];
    globalThis.window = new EventTarget();
    globalThis.document = Object.assign(new EventTarget(), { hasFocus: () => true });
    globalThis.requestAnimationFrame = () => 0;
    globalThis.cancelAnimationFrame = () => {};
    globalThis.WebSocket = class {
        static OPEN = 1;
        static CLOSED = 3;
        readyState = 1;
        sent = sent;
        send(message) { this.sent.push(JSON.parse(message)); }
        close() {}
    };
    const { default: game } = await import('../public/GameModule.js');
    game.gameStateManager = managerWithPlayer();
    game.gameStateManager.render = () => {};
    game.updateCanvasScale = () => {};
    game.canvas = { style: {}, isConnected: true };
    game.isRunning = true;
    game.keysPressed.clear();
    game.padState = null;
    game.lastAimSentMs = null;
    game.lastSentAim = null;
    game.mousePosition = null;
    game.socket = new WebSocket();
    return game;
};

// The game on an 800x600 canvas shown at its own size, listening to the window.
// press and release return whether the browser's own reaction was prevented.
export const loadGameWithInput = async (t) => {
    const game = await loadGame();
    const { sent } = game.socket;
    const page = { hasFocus: true };
    document.hasFocus = () => page.hasFocus;
    t.mock.method(console, 'log', () => {});
    sprites.requested = true; // nothing to load here
    // initGame connects, to a socket that is open at once and sends no events
    game.gameInitialized = false;
    game.socket = null;
    const canvas = Object.assign(new EventTarget(), {
        style: {}, isConnected: true, getContext: () => ({}),
        clientLeft: 0, clientTop: 0, clientWidth: 800, clientHeight: 600,
        getBoundingClientRect: () => ({ left: 0, top: 0 }),
    });
    game.initGame(canvas, 'room-1', 'player-1', 'token', 800, 600);
    t.after(() => {
        delete navigator.getGamepads;
        game.cleanupGame();
    });

    // A target, such as a text field, stands in for the window as the element the key went to
    const keyEvent = (type) => (key, { repeat = false, target, ...modifiers } = {}) => {
        const event = Object.assign(new Event(type, { cancelable: true }), { key, repeat, ...modifiers });
        if (target) Object.defineProperty(event, 'target', { value: target });
        window.dispatchEvent(event);
        return event.defaultPrevented;
    };
    return {
        game,
        canvas,
        press: keyEvent('keydown'),
        release: keyEvent('keyup'),
        blur: () => {
            page.hasFocus = false;
            window.dispatchEvent(new Event('blur'));
        },
        focus: () => { page.hasFocus = true; },
        // Draws a frame with this held on the controller (see fakePad), none without it
        padFrame: (held, timestamp = performance.now()) => {
            navigator.getGamepads = () => [held ? fakePad(held) : null];
            game.animate(timestamp);
        },
        sent: () => sent.splice(0),
    };
};

// Throws unless two angles in radians are the same direction
export const assertSameAngle = (actual, expected, message) => {
    assert.ok(Math.abs(wrapAngle(actual - expected)) < 1e-9, `${message}: ${actual} is not ${expected}`);
};

// The right stick pushed at an angle, as axes for fakePad
export const aimStick = (angle, length = 1) => ({ 2: length * Math.cos(angle), 3: length * Math.sin(angle) });

export const keyMessage = (key, isDown) => ({ type: 'Key', payload: { key, isDown } });
export const itemVoteMessage = (kind) => ({ type: 'ItemVote', payload: { kind } });
export const aimMessage = (dir) => ({ type: 'ClientState', payload: { dir } });
export const clickMessage = (button, isDown, { x, y }) => ({ type: 'Click', payload: { x, y, isDown, button } });

// What a controller sends to draw and to catch or cancel: the middle of the room of loadGameWithInput
const ROOM_CENTRE = { x: 400, y: 300 };
export const padDraw = clickMessage(0, true, ROOM_CENTRE);
export const padCatchOrCancel = clickMessage(2, true, ROOM_CENTRE);
