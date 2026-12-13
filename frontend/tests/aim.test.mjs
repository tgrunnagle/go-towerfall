import assert from 'node:assert/strict';
import { test } from 'node:test';

import { shouldSendAim } from '../public/Aim.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { GameObjectWithPosition } from '../public/game_objects/GameObject.js';

const assertClose = (actual, expected, tolerance = 1e-9) => {
    assert.ok(
        Math.abs(actual - expected) <= tolerance,
        `expected ${actual} to be within ${tolerance} of ${expected}`,
    );
};

// An object drawn at clientDir, enough frames after its last update that its
// direction moves at the interpolated rate (a tenth of the difference a frame)
const interpolatingObject = (clientDir, serverDir) => {
    const object = new GameObjectWithPosition({ x: 0, y: 0, dir: serverDir });
    object.setClientState(clientDir, 'dir');
    object.setClientState(10, 'rendersSinceUpdate');
    return object;
};

test('direction turns the short way across pi', () => {
    const step = (2 * Math.PI - 6.2) / 10; // about 0.0083

    assertClose(interpolatingObject(3.1, -3.1).interpDirection(), 3.1 + step);
    assertClose(interpolatingObject(-3.1, 3.1).interpDirection(), -3.1 - step);
    // No wrap needed
    assertClose(interpolatingObject(1, 2).interpDirection(), 1.1);
});

test('a missing direction keeps the last one', () => {
    const object = new GameObjectWithPosition({ x: 0, y: 0, dir: 1.25 });
    assertClose(object.interpDirection(), 1.25);

    object.setServerState({ x: 0, y: 0 });
    for (let frame = 0; frame < 20; frame++) {
        assertClose(object.interpDirection(), 1.25);
        object.clientState.rendersSinceUpdate++;
    }

    // Never had a direction: the default stays
    const landed = new GameObjectWithPosition({ x: 0, y: 0 });
    assertClose(landed.interpDirection(), 3 * Math.PI / 2);
});

test('a huge direction is wrapped in constant time', () => {
    for (const serverDir of [1e6, -1e6, Number.MAX_VALUE]) {
        const dir = interpolatingObject(0, serverDir).interpDirection();
        assert.ok(Number.isFinite(dir));
        assert.ok(Math.abs(dir) <= Math.PI / 10, `one step moved the angle by ${dir}`);
    }
});

const PLAYER_ID = 'player-1';

const playerUpdate = (state) => ({
    objectStates: {
        [PLAYER_ID]: { id: PLAYER_ID, objectType: 'player', x: 100, y: 100, dx: 0, dy: 0, dead: false, dir: 3 * Math.PI / 2, ...state },
    },
});

const managerWithPlayer = () => {
    const manager = new GameStateManager();
    manager.setCurrentPlayerObjectId(PLAYER_ID);
    manager.handleGameStateUpdate(playerUpdate());
    return manager;
};

const shownAim = (manager) => manager.gameObjects[PLAYER_ID].interpDirection();

test('aim follows the player when the pointer is still', () => {
    const manager = managerWithPlayer();
    manager.handleMouseMove(200, 100);
    manager.updateAim(performance.now());
    assertClose(shownAim(manager), 0);

    manager.handleGameStateUpdate(playerUpdate({ x: 200, y: 0 }));
    manager.updateAim(performance.now());
    assertClose(shownAim(manager), Math.PI / 2);
});

test('aim starts from where a moving player is drawn', () => {
    const manager = managerWithPlayer();
    manager.handleGameStateUpdate(playerUpdate({ dy: 400 }));
    manager.handleMouseMove(200, 100);

    // 250 ms after the update the player is drawn 100 px below its last position
    const { lastUpdateFromServer } = manager.gameObjects[PLAYER_ID].clientState;
    manager.updateAim(lastUpdateFromServer + 250);
    assertClose(shownAim(manager), -Math.PI / 4);
});

test('aim starts at a pointer that moved before the player appeared', () => {
    const manager = new GameStateManager();
    manager.setCurrentPlayerObjectId(PLAYER_ID);
    manager.handleMouseMove(200, 100);
    manager.updateAim(performance.now());

    manager.handleGameStateUpdate(playerUpdate());
    manager.updateAim(performance.now());
    assertClose(shownAim(manager), 0);
});

test('reset clears the pointer', () => {
    const manager = managerWithPlayer();
    manager.handleMouseMove(200, 100);
    manager.reset();

    manager.setCurrentPlayerObjectId(PLAYER_ID);
    manager.handleGameStateUpdate(playerUpdate());
    manager.updateAim(performance.now());
    assertClose(shownAim(manager), 3 * Math.PI / 2);

    manager.handleMouseMove(200, 100);
    manager.updateAim(performance.now());
    assertClose(shownAim(manager), 0);
});

// The centres of the circles drawReticle draws, as the plain shape
const reticleCentres = (manager) => {
    const centres = [];
    const noop = () => {};
    manager.drawReticle({
        save: noop, restore: noop, beginPath: noop, moveTo: noop, lineTo: noop, stroke: noop,
        arc: (x, y) => centres.push([x, y]),
    });
    return centres;
};

test('the reticle is drawn at the pointer, only for a player', () => {
    const manager = managerWithPlayer();
    assert.deepEqual(reticleCentres(manager), [], 'pointer has not moved');

    manager.handleMouseMove(200, 150);
    assert.deepEqual(reticleCentres(manager), [[200, 150]]);

    manager.setCurrentPlayerObjectId('spectator-1');
    assert.deepEqual(reticleCentres(manager), [], 'spectator');
});

test('aim sends are limited to one per 50 ms and end on the last aim', () => {
    const frameMs = 1000 / 60;
    const sent = [];
    let aim = 0;
    let serverAim = 3 * Math.PI / 2;
    let lastSentMs = null;
    const frame = (nowMs) => {
        if (shouldSendAim({ aim, serverAim, alive: true }, { socketOpen: true, nowMs, lastSentMs })) {
            lastSentMs = nowMs;
            serverAim = aim;
            sent.push({ nowMs, aim });
        }
    };

    for (let i = 0; i < 60; i++) {
        aim = i * 0.05;
        frame(i * frameMs);
    }
    assert.ok(sent.length > 10 && sent.length <= 20, `${sent.length} sends in 1 s`);

    for (let i = 60; i < 120; i++) frame(i * frameMs);
    assert.equal(sent.at(-1).aim, aim);
    assert.ok(sent.length <= 21, 'a still pointer sends its aim once');
    for (let i = 1; i < sent.length; i++) {
        assert.ok(sent[i].nowMs - sent[i - 1].nowMs >= 50);
    }
});

test('no send when the server aim matches', () => {
    const sends = (aim, serverAim) =>
        shouldSendAim({ aim, serverAim, alive: true }, { socketOpen: true, nowMs: 1000, lastSentMs: null });

    assert.equal(sends(1, 1), false);
    assert.equal(sends(1, 1.009), false);
    assert.equal(sends(3.139, -3.139), false);
    assert.equal(sends(-Math.PI / 2, 3 * Math.PI / 2), false);
    assert.equal(sends(1, 1.011), true);
    assert.equal(sends(3.1, -3.1), true);
});

// Imports the game client with fakes for the browser globals it uses, and
// returns it with a socket that records what it is sent. The module exports one
// shared game, so the state a test leaves in it is reset here.
const loadGame = async () => {
    globalThis.window = { addEventListener: () => {}, removeEventListener: () => {} };
    globalThis.document = { addEventListener: () => {}, removeEventListener: () => {} };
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
    game.canvas = { style: {} };
    game.isRunning = true;
    game.lastAimSentMs = null;
    game.mousePosition = null;
    game.socket.sent = [];
    game.socket.readyState = WebSocket.OPEN;
    return game;
};

test('no send without a live player, a pointer and an open socket', async (t) => {
    const game = await loadGame();
    const logs = ['log', 'warn', 'error'].map(method => t.mock.method(console, method, () => {}));
    const manager = game.gameStateManager;
    let nowMs = 0;
    const sentInAFrame = () => {
        game.socket.sent = [];
        game.animate(nowMs += 1000);
        return game.socket.sent;
    };

    // A rejoining player's aim on the server is not the client's default
    manager.handleGameStateUpdate(playerUpdate({ dir: 1 }));
    assert.deepEqual(sentInAFrame(), [], 'pointer has not moved');

    manager.handleMouseMove(200, 100);
    manager.handleGameStateUpdate(playerUpdate({ dead: true }));
    assert.deepEqual(sentInAFrame(), [], 'dead');
    manager.handleGameStateUpdate(playerUpdate());

    manager.setCurrentPlayerObjectId('spectator-1');
    assert.deepEqual(sentInAFrame(), [], 'spectator');
    manager.setCurrentPlayerObjectId(PLAYER_ID);

    game.socket.readyState = WebSocket.CLOSED;
    assert.deepEqual(sentInAFrame(), [], 'socket closed');
    game.socket.readyState = WebSocket.OPEN;

    logs.forEach(log => assert.equal(log.mock.callCount(), 0));

    // With all of them, the aim goes out, and again after a respawn resets it
    assert.deepEqual(sentInAFrame(), [{ type: 'ClientState', payload: { dir: 0 } }]);
    manager.handleGameStateUpdate(playerUpdate({ dir: 0 }));
    assert.deepEqual(sentInAFrame(), []);
    manager.handleGameStateUpdate(playerUpdate());
    assert.deepEqual(sentInAFrame(), [{ type: 'ClientState', payload: { dir: 0 } }]);
});

test('the game client waits 50 ms between sends', async () => {
    const game = await loadGame();
    game.gameStateManager.handleMouseMove(200, 100);

    // The server has not answered yet, so its aim stays different
    const startMs = 100_000;
    const sentCounts = [0, 20, 49, 50, 70, 100].map((offsetMs) => {
        game.animate(startMs + offsetMs);
        return game.socket.sent.length;
    });
    assert.deepEqual(sentCounts, [1, 1, 1, 2, 2, 3]);
});

test('aim stays on a still mouse when the canvas is resized, and cleanup forgets the mouse', async () => {
    const game = await loadGame();
    let nowMs = 0;
    const frame = () => {
        game.animate(nowMs += 1000);
        return shownAim(game.gameStateManager);
    };
    const canvasAt = (left, top, clientWidth, clientHeight) => ({
        style: {}, clientLeft: 0, clientTop: 0, clientWidth, clientHeight,
        getBoundingClientRect: () => ({ left, top }),
    });
    game.canvasSizeX = 800;
    game.canvasSizeY = 600;

    // The player is at (100, 100) in game coordinates
    game.canvas = canvasAt(0, 0, 800, 600);
    game.handleCanvasMouseMove({ clientX: 200, clientY: 100 });
    assertClose(frame(), 0);

    // At twice the size the mouse is over (100, 50), above the player
    game.canvas = canvasAt(0, 0, 1600, 1200);
    assertClose(frame(), -Math.PI / 2);

    // With the canvas moved right and up by 100 pixels it is over (50, 100), left of the player
    game.canvas = canvasAt(100, -100, 1600, 1200);
    assertClose(Math.abs(frame()), Math.PI);

    game.cleanupGame();
    const manager = managerWithPlayer();
    manager.render = () => {};
    game.gameStateManager = manager;
    game.isRunning = true;
    game.canvas = canvasAt(0, 0, 800, 600);
    assertClose(frame(), 3 * Math.PI / 2);
});

test('the system cursor is hidden over the canvas only while the reticle shows', async () => {
    const game = await loadGame();
    const { canvas, gameStateManager: manager } = game;
    let nowMs = 0;
    const cursorAfterFrame = () => {
        game.animate(nowMs += 1000);
        return canvas.style.cursor ?? '';
    };
    assert.equal(cursorAfterFrame(), '', 'pointer has not moved');

    manager.handleMouseMove(200, 100);
    assert.equal(cursorAfterFrame(), 'none');

    manager.setCurrentPlayerObjectId('spectator-1');
    assert.equal(cursorAfterFrame(), '', 'spectator');

    manager.setCurrentPlayerObjectId(PLAYER_ID);
    assert.equal(cursorAfterFrame(), 'none');
    game.cleanupGame();
    assert.equal(canvas.style.cursor, '', 'left the game');
});
