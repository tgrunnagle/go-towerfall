import assert from 'node:assert/strict';
import { test } from 'node:test';

import { sprites } from '../public/Sprites.js';
import { loadGame, playerUpdate } from './fake-game.mjs';

// The game on an 800x600 canvas shown at its own size, listening to the window.
// press and release return whether the browser's own reaction was prevented.
const loadGameWithInput = async (t) => {
    const game = await loadGame();
    t.mock.method(console, 'log', () => {});
    t.mock.method(game, 'subscribeToConnectionReadyStateOpen', () => {});
    sprites.requested = true; // nothing to load here
    game.gameInitialized = false;
    const canvas = Object.assign(new EventTarget(), {
        style: {}, isConnected: true, getContext: () => ({}),
        clientLeft: 0, clientTop: 0, clientWidth: 800, clientHeight: 600,
        getBoundingClientRect: () => ({ left: 0, top: 0 }),
    });
    game.initGame(canvas, 'room-1', 'player-1', 'token', 800, 600);
    t.after(() => game.cleanupGame());

    const keyEvent = (type) => (key, { repeat = false } = {}) => {
        const event = Object.assign(new Event(type, { cancelable: true }), { key, repeat });
        window.dispatchEvent(event);
        return event.defaultPrevented;
    };
    return {
        game,
        canvas,
        press: keyEvent('keydown'),
        release: keyEvent('keyup'),
        blur: () => window.dispatchEvent(new Event('blur')),
        sent: () => game.socket.sent.splice(0),
    };
};

const keyMessage = (key, isDown) => ({ type: 'Key', payload: { key, isDown } });
const aimMessage = (dir) => ({ type: 'ClientState', payload: { dir } });

test('space is sent as one press and one release', async (t) => {
    const { press, release, sent } = await loadGameWithInput(t);

    assert.equal(press(' '), true, 'does not scroll the page');
    assert.equal(press(' ', { repeat: true }), true, 'nor while it repeats');
    press(' ', { repeat: true });
    assert.deepEqual(sent(), [keyMessage('SPACE', true)]);

    assert.equal(release(' '), true, 'does not press a focused button');
    assert.deepEqual(sent(), [keyMessage('SPACE', false)]);
    release(' ');
    assert.deepEqual(sent(), []);
});

test('movement keys are sent in either case, and no other key is', async (t) => {
    const { press, release, sent } = await loadGameWithInput(t);

    assert.equal(press('d'), false);
    press('d', { repeat: true });
    release('D');
    press('Enter');
    release('Enter');
    assert.deepEqual(sent(), [keyMessage('D', true), keyMessage('D', false)]);
});

test('losing focus releases the held keys', async (t) => {
    const { press, release, blur, sent } = await loadGameWithInput(t);
    press('d');
    press('w');
    sent();

    blur();
    assert.deepEqual(sent(), [keyMessage('D', false), keyMessage('W', false)]);

    release('d');
    release('w');
    blur();
    assert.deepEqual(sent(), []);

    press('d');
    assert.deepEqual(sent(), [keyMessage('D', true)], 'a new press counts again');
});

test('keys belong to the page once the canvas is gone', async (t) => {
    const { canvas, press, sent } = await loadGameWithInput(t);
    canvas.isConnected = false;
    assert.equal(press(' '), false);
    press('d');
    assert.deepEqual(sent(), []);
});

test('a new round presses the held move keys again', async (t) => {
    const { game, press, release, sent } = await loadGameWithInput(t);
    let seq = 0;
    const receive = (phase, round, messageSeq = ++seq) => {
        const payload = { seq: messageSeq, objectStates: {}, match: { phase, round, roundsToWin: 3, winnerId: '', winnerName: '', scores: [] } };
        game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload }) });
        return sent();
    };
    const playing = (round) => receive('playing', round);

    receive('waiting', 0);
    press('d');
    press('w');
    press('s');
    press(' ');
    sent();
    assert.deepEqual(playing(1), [keyMessage('D', true)], 'W, S and Space would act at once');
    assert.deepEqual(playing(1), [], 'only as the round starts');
    assert.deepEqual(receive('round_over', 1), []);

    press('a');
    sent();
    assert.deepEqual(playing(2), [keyMessage('D', true), keyMessage('A', true)], 'the last pressed one last');
    release('d');
    press('d');
    sent();
    assert.deepEqual(playing(3), [keyMessage('A', true), keyMessage('D', true)], 'also if the end of the round was missed');
    assert.deepEqual(receive('playing', 2, seq - 1), [], 'a late message starts no round');

    release('a');
    release('d');
    sent();
    receive('match_over', 3);
    assert.deepEqual(playing(1), [], 'W, S and Space alone send nothing');

    game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload: { seq: ++seq, objectStates: {} } }) });
    assert.deepEqual(sent(), []);
});

test('space sends the newest aim first', async (t) => {
    let nowMs = 1000;
    t.mock.method(performance, 'now', () => nowMs);
    const { game, press, release, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    const moveMouse = (clientX, clientY) => game.handleCanvasMouseMove({ clientX, clientY });

    // The player is at (100, 100), and the server aims it straight up
    moveMouse(200, 100);
    game.animate(nowMs);
    assert.deepEqual(sent(), [aimMessage(0)]);

    // No frame between the move and the press
    nowMs += 10;
    moveMouse(100, 200);
    press(' ');
    assert.deepEqual(sent(), [aimMessage(Math.PI / 2), keyMessage('SPACE', true)]);
    release(' ');
    sent();

    // The press counts for the 50 ms between the other sends
    nowMs += 40;
    moveMouse(200, 100);
    game.animate(nowMs);
    assert.deepEqual(sent(), []);

    // The server's last state predates the last aim sent: it still shows straight up
    moveMouse(100, 0);
    press(' ');
    assert.deepEqual(sent(), [aimMessage(-Math.PI / 2), keyMessage('SPACE', true)]);
    release(' ');
    sent();

    manager.handleGameStateUpdate(playerUpdate({ dir: -Math.PI / 2 }));
    press(' ');
    assert.deepEqual(sent(), [keyMessage('SPACE', true)], 'the server has the aim already');
});
