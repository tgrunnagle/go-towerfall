import assert from 'node:assert/strict';
import { test } from 'node:test';

import { fakePad } from './fake-browser.mjs';
import {
    aimMessage, aimStick, assertSameAngle, clickMessage, keyMessage, loadGameWithInput, managerWithPlayer, padCatchOrCancel,
    padDraw, PLAYER_ID, playerUpdate,
} from './fake-game.mjs';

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

test('keys typed into a text field of the game page are not sent, and space is typed', async (t) => {
    const { press, release, sent } = await loadGameWithInput(t);
    // A text field matches the selector of fields that take text, a checkbox does not
    const textField = { closest: (selector) => (selector.includes('input:not([type="checkbox"])') ? {} : null) };
    const checkbox = { closest: () => null };

    assert.equal(press(' ', { target: textField }), false, 'the space is typed');
    press('d', { target: textField });
    release('d', { target: textField });
    release(' ', { target: textField });
    assert.deepEqual(sent(), []);

    press('d', { target: checkbox });
    assert.deepEqual(sent(), [keyMessage('D', true)], 'a checkbox does not take the key');
});

test('a new round presses the held move keys again', async (t) => {
    const { game, press, release, sent } = await loadGameWithInput(t);
    let seq = 0;
    const receive = (phase, round, messageSeq = ++seq) => {
        const payload = { seq: messageSeq, objectStates: {}, match: { phase, round, roundsToWin: 3, winnerId: '', winnerName: '', scores: [] } };
        game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload }) });
        return sent();
    };
    const countdown = (round) => receive('countdown', round);

    receive('waiting', 0);
    press('d');
    press('w');
    press('s');
    press(' ');
    sent();
    assert.deepEqual(countdown(1), [keyMessage('D', true)], 'W, S and Space act when pressed, not while held');
    assert.deepEqual(countdown(1), [], 'only as the countdown starts');
    assert.deepEqual(receive('playing', 1), [], 'not as the players can move');
    assert.deepEqual(receive('round_over', 1), []);

    press('a');
    sent();
    assert.deepEqual(countdown(2), [keyMessage('D', true), keyMessage('A', true)], 'the last pressed one last');
    release('d');
    press('d');
    sent();
    assert.deepEqual(countdown(3), [keyMessage('A', true), keyMessage('D', true)], 'also if the end of the round was missed');
    assert.deepEqual(receive('countdown', 2, seq - 1), [], 'a late message starts no round');

    release('a');
    release('d');
    sent();
    receive('match_over', 3);
    assert.deepEqual(countdown(1), [], 'W, S and Space alone send nothing');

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

const receive = (game, payload) => game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload }) });

test('a key held on both devices is released once', async (t) => {
    const { press, release, padFrame, sent } = await loadGameWithInput(t);
    const held = { axes: { 0: 1 } };
    padFrame({});

    press('d');
    padFrame(held);
    assert.deepEqual(sent(), [keyMessage('D', true)], 'pressed once');
    release('d');
    assert.deepEqual(sent(), []);
    padFrame({});
    assert.deepEqual(sent(), [keyMessage('D', false)]);

    padFrame(held);
    press('d');
    padFrame({});
    assert.deepEqual(sent(), [keyMessage('D', true)]);
    release('d');
    assert.deepEqual(sent(), [keyMessage('D', false)]);
});

test('a pad dash sends the direction or the newest aim first', async (t) => {
    const { padFrame, sent } = await loadGameWithInput(t);
    padFrame({}, 1000);

    padFrame({ axes: { 0: 1 }, buttons: { 2: 1 } }, 1010);
    assert.deepEqual(sent(), [keyMessage('D', true), keyMessage('SPACE', true)]);
    padFrame({}, 1020);
    sent();

    padFrame({ axes: { 1: -1 }, buttons: { 4: 1 } }, 1030);
    assert.deepEqual(sent(), [keyMessage('W', true), keyMessage('SPACE', true)], 'the stick up');
    padFrame({}, 1040);
    sent();

    padFrame({ axes: aimStick(0) }, 1100);
    assert.deepEqual(sent(), [aimMessage(0)]);
    // Sooner after that than the aim is sent without a dash
    padFrame({ axes: aimStick(Math.PI / 2) }, 1110);
    assert.deepEqual(sent(), []);
    padFrame({ axes: aimStick(Math.PI), buttons: { 2: 1 } }, 1120);
    assert.deepEqual(sent(), [aimMessage(Math.PI), keyMessage('SPACE', true)]);
    padFrame({ axes: aimStick(0), buttons: { 2: 1 } }, 1130);
    assert.deepEqual(sent(), [], 'only the press of a dash skips the wait');
});

test('the changes of one frame go out in order', async (t) => {
    const { padFrame, sent } = await loadGameWithInput(t);
    padFrame({}, 1000);
    padFrame({ axes: { 0: -1 } }, 1010);
    sent();

    padFrame({ axes: { 0: 1, 1: 1, ...aimStick(0) }, buttons: { 0: 1, 2: 1, 7: 1 } }, 1020);
    assert.deepEqual(sent(), [
        aimMessage(0), keyMessage('A', false), keyMessage('D', true), keyMessage('S', true),
        keyMessage('W', true), keyMessage('SPACE', true), padDraw,
    ]);
});

test('a new round presses the held pad direction again', async (t) => {
    const { game, press, padFrame, sent } = await loadGameWithInput(t);
    const enter = (seq, phase, round) => {
        receive(game, { seq, objectStates: {}, match: { phase, round, roundsToWin: 3, winnerId: '', winnerName: '', scores: [] } });
        return sent();
    };
    padFrame({});
    padFrame({ axes: { 0: 1, 1: 1 }, buttons: { 0: 1, 2: 1 } });
    sent();
    assert.deepEqual(enter(1, 'countdown', 1), [keyMessage('D', true)], 'S, W and SPACE act when pressed, not while held');
    assert.deepEqual(enter(2, 'playing', 1), [], 'only as the countdown starts');

    press('d');
    assert.deepEqual(enter(3, 'countdown', 2), [keyMessage('D', true)], 'once for both devices');
});

test('a pad without a player or canvas sends nothing', async (t) => {
    const { game, canvas, padFrame, sent } = await loadGameWithInput(t);
    const everything = { axes: { 0: 1, 1: 1, 2: 1 }, buttons: { 0: 1, 2: 1, 6: 1, 7: 1 } };
    const sentByPad = () => {
        [{}, everything, {}].forEach(held => padFrame(held));
        return sent();
    };
    sent();

    game.gameStateManager.setCurrentPlayerObjectId('spectator-1');
    assert.deepEqual(sentByPad(), [], 'spectator');
    game.gameStateManager.setCurrentPlayerObjectId(PLAYER_ID);
    canvas.isConnected = false;
    assert.deepEqual(sentByPad(), [], "after the browser's Back button");

    canvas.isConnected = true;
    assert.notDeepEqual(sentByPad(), [], 'in the game');
    padFrame({ axes: { 0: 1 } });
    sent();
    canvas.isConnected = false;
    padFrame({ axes: { 0: 1 } });
    assert.deepEqual(sent(), [keyMessage('D', false)], 'leaving the page stops a walk, as a key-up does');

    game.cleanupGame();
    assert.deepEqual(sentByPad(), [], 'lobby');
});

test('a pad held as a game ends does nothing in the next one', async (t) => {
    const { game, canvas, padFrame, sent } = await loadGameWithInput(t);
    const held = { axes: aimStick(1), buttons: { 7: 1 } };
    padFrame({});
    padFrame(held);
    game.cleanupGame();
    sent();

    game.initGame(canvas, 'room-2', PLAYER_ID, 'token', 800, 600);
    padFrame(held);
    assert.deepEqual(sent(), [], 'before the player exists');
    const { gameObjects } = managerWithPlayer();
    game.gameStateManager.gameObjects = gameObjects;
    game.gameStateManager.setCurrentPlayerObjectId(PLAYER_ID);
    padFrame(held);
    padFrame({}, performance.now() + 1000); // not held back by the limit on aim sends
    assert.deepEqual(sent(), [], 'no aim, click or key of the last game');
});

test('a pad shot leaves along the aim', async (t) => {
    const { game, padFrame, sent } = await loadGameWithInput(t);
    const angleBetween = (from, to) => Math.atan2(to.y - from.y, to.x - from.x);
    padFrame({});

    for (const [x, y] of [[100, 100], [0, 0], [799, 599], [-15, 610]]) {
        game.gameStateManager.handleGameStateUpdate(playerUpdate({ x, y }));
        for (const aim of [0, 1, Math.PI / 2, -2.5]) {
            padFrame({ axes: aimStick(aim), buttons: { 7: 1 } });
            const [drawn] = sent().filter(({ type }) => type === 'Click');
            assert.deepEqual(drawn, padDraw, 'inside the room');

            padFrame({ axes: aimStick(aim) });
            const [{ payload: target }] = sent().filter(({ type }) => type === 'Click');
            assert.equal(target.isDown, false);
            const serverOffsets = Array.from({ length: 16 }, (_, i) => [30 * Math.cos(i * Math.PI / 8), 30 * Math.sin(i * Math.PI / 8)]);
            // The server moved the player across the room, and the client still draws it on the old side
            const wrapOffsets = [[880, 0], [-880, 0], [0, 680], [0, -680]];
            for (const [dx, dy] of [...serverOffsets, ...wrapOffsets]) {
                const serverPosition = { x: x + dx, y: y + dy };
                const error = angleBetween(serverPosition, target) - aim;
                const degrees = Math.abs(Math.asin(Math.sin(error))) * 180 / Math.PI;
                assert.ok(Math.cos(error) > 0 && degrees < 1, `${degrees} degrees off`);
            }
        }
    }

    // The mouse took over the aim while the trigger was held
    game.gameStateManager.handleGameStateUpdate(playerUpdate());
    padFrame({ buttons: { 7: 1 } });
    sent();
    game.handleCanvasMouseMove({ clientX: 200, clientY: 100 });
    padFrame({});
    assert.deepEqual(sent().at(-1), clickMessage(0, false, { x: 100_100, y: 100 }));
});

test('the last device used aims', async (t) => {
    const { game, padFrame } = await loadGameWithInput(t);
    const moveMouse = (clientX, clientY) => game.handleCanvasMouseMove({ clientX, clientY });
    const assertAim = (expected, message) =>
        assertSameAngle(game.gameStateManager.gameObjects[PLAYER_ID].interpDirection(), expected, message);
    const tap = (held) => {
        padFrame(held);
        padFrame({});
    };

    // A player that rejoined, so the server does not aim it straight up
    game.gameStateManager.handleGameStateUpdate(playerUpdate({ dir: 2 }));
    padFrame({});
    tap({ buttons: { 0: 1 } });
    assertAim(2, 'a button before any aim keeps the aim the server has');

    moveMouse(200, 100);
    padFrame({});
    assertAim(0, 'mouse moved');
    tap({ axes: aimStick(1) });
    assertAim(1, 'right stick');
    moveMouse(200, 100);
    padFrame({});
    assertAim(1, 'an event without a movement');
    moveMouse(100, 200);
    padFrame({});
    assertAim(Math.PI / 2, 'mouse moved again');

    // The player leaves the mouse's line, so only the mouse would turn the aim
    for (const buttons of [{ 0: 1 }, { 3: 1 }, { 7: 1 }]) {
        moveMouse(100, 201);
        moveMouse(100, 200);
        padFrame({});
        tap({ buttons });
        game.gameStateManager.handleGameStateUpdate(playerUpdate({ x: 300 }));
        padFrame({});
        assertAim(Math.PI / 2, 'a button does not turn the aim');
        game.gameStateManager.handleGameStateUpdate(playerUpdate());
    }

    game.handleCanvasMouseDown({ clientX: 100, clientY: 0, button: 0 });
    padFrame({});
    assertAim(-Math.PI / 2, 'mouse button');
    tap({ axes: { 0: 1 } });
    moveMouse(0, 100);
    tap({ axes: { 0: 1 } });
    assertAim(Math.PI, 'walking with the pad leaves the aim to the mouse');
});

test('a pad aim keeps the send rules', async (t) => {
    const { game, padFrame, sent } = await loadGameWithInput(t);
    const startMs = 1000;
    padFrame({}, startMs - 100);
    const sentAt = [0, 20, 49, 50, 70, 100].filter((offsetMs, i) => {
        padFrame({ axes: aimStick(i * 0.1) }, startMs + offsetMs);
        return sent().length > 0;
    });
    assert.deepEqual(sentAt, [0, 50, 100]);

    game.gameStateManager.handleGameStateUpdate(playerUpdate({ dir: 0.5 }));
    padFrame({}, startMs + 200);
    assert.deepEqual(sent(), [], 'the server has it');
    game.gameStateManager.handleGameStateUpdate(playerUpdate({ dead: true }));
    padFrame({}, startMs + 300);
    assert.deepEqual(sent(), [], 'dead');
    game.gameStateManager.handleGameStateUpdate(playerUpdate());
    padFrame({}, startMs + 400);
    assert.deepEqual(sent(), [aimMessage(0.5)], 'a respawn resets it');
});

const walkAndDraw = { axes: { 0: 1, 1: 1 }, buttons: { 7: 1 } };
const lostWhileDrawing = [keyMessage('D', false), keyMessage('S', false), padCatchOrCancel];

test('a lost pad releases its keys and cancels the shot', async (t) => {
    const { padFrame, sent } = await loadGameWithInput(t);
    const losses = [
        null,
        { ...walkAndDraw, connected: false },
        { ...walkAndDraw, index: 1 }, // another pad is the first one now
    ];
    for (const loss of losses) {
        padFrame({});
        padFrame(walkAndDraw);
        assert.deepEqual(sent(), [keyMessage('D', true), keyMessage('S', true), padDraw]);
        padFrame(loss);
        assert.deepEqual(sent(), lostWhileDrawing);
        padFrame(loss);
        padFrame(null);
        assert.deepEqual(sent(), []);
    }

    padFrame({});
    padFrame({ axes: { 0: 1 } });
    sent();
    padFrame(null);
    assert.deepEqual(sent(), [keyMessage('D', false)], 'no click without a draw');
});

test('a pad is ignored without focus', async (t) => {
    const { blur, focus, padFrame, sent } = await loadGameWithInput(t);
    padFrame({});
    padFrame(walkAndDraw);
    sent();

    blur();
    assert.deepEqual(sent(), lostWhileDrawing);
    [walkAndDraw, {}, { axes: { 0: -1, 2: 1 }, buttons: { 0: 1, 6: 1 } }, {}].forEach(held => padFrame(held));
    assert.deepEqual(sent(), []);

    focus();
    padFrame({});
    padFrame({ buttons: { 0: 1 } });
    assert.deepEqual(sent(), [keyMessage('W', true)]);
});

test('a held control counts after its release', async (t) => {
    const { blur, focus, padFrame, sent } = await loadGameWithInput(t);
    const held = { axes: { 0: 1, ...aimStick(0) }, buttons: { 0: 1, 7: 1 } };
    const interruptions = {
        'the press that makes the browser report the pad': () => {},
        'focus lost': () => {
            blur();
            padFrame(held);
            focus();
        },
        'pad lost': () => padFrame(null),
    };
    for (const [name, interrupt] of Object.entries(interruptions)) {
        interrupt();
        sent();
        padFrame(held);
        padFrame(held);
        assert.deepEqual(sent(), [], name);
        padFrame({});
        assert.deepEqual(sent(), [], `${name}, released`);
        padFrame(held);
        assert.deepEqual(sent().filter(({ type }) => type !== 'ClientState'),
            [keyMessage('D', true), keyMessage('W', true), padDraw], `${name}, pressed again`);
    }
});

test('no usable pad changes nothing', async (t) => {
    const { game, press, release, padFrame, sent } = await loadGameWithInput(t);
    const withoutStandardMapping = (pressed) => fakePad({ mapping: '', buttons: { 0: pressed } });
    let frame = 0;
    const browsers = {
        'no Gamepad API': undefined,
        'reading throws': () => { throw new DOMException('not allowed', 'SecurityError'); },
        'no pad': () => [null, null, null, null],
        'no standard mapping': () => [withoutStandardMapping(frame % 2)],
    };
    for (const [name, getGamepads] of Object.entries(browsers)) {
        // The server has the aim of the last browser still
        game.gameStateManager.handleGameStateUpdate(playerUpdate());
        game.lastAimSentMs = null;
        navigator.getGamepads = getGamepads;
        const animate = () => game.animate(++frame * 1000);
        animate();
        animate();
        sent();

        game.handleCanvasMouseMove({ clientX: 100, clientY: 200 + frame });
        animate();
        press('d');
        game.handleCanvasMouseDown({ clientX: 200, clientY: 100, button: 0 });
        game.handleCanvasMouseUp({ clientX: 200, clientY: 100, button: 0 });
        game.handleCanvasMouseDown({ clientX: 200, clientY: 100, button: 2 });
        game.handleCanvasMouseUp({ clientX: 200, clientY: 100, button: 2 });
        release('d');
        assert.deepEqual(sent(), [
            aimMessage(Math.PI / 2), keyMessage('D', true),
            clickMessage(0, true, { x: 200, y: 100 }), clickMessage(0, false, { x: 200, y: 100 }),
            clickMessage(2, true, { x: 200, y: 100 }), clickMessage(2, false, { x: 200, y: 100 }), keyMessage('D', false),
        ], name);
    }

    // One without the standard mapping does not hide a usable one behind it
    const usable = (buttons) => () => [withoutStandardMapping(1), fakePad({ index: 1, buttons })];
    navigator.getGamepads = usable({});
    game.animate(100_000);
    sent();
    navigator.getGamepads = usable({ 0: 1 });
    game.animate(101_000);
    assert.deepEqual(sent().filter(({ type }) => type === 'Key'), [keyMessage('W', true)]);
    padFrame(null);
});

test('a pad press unlocks the sound', async (t) => {
    const { game, padFrame } = await loadGameWithInput(t);
    const unlock = t.mock.method(game.gameStateManager.sounds, 'unlock', () => {});
    padFrame({});
    padFrame({ axes: { 0: 1 } });
    assert.equal(unlock.mock.callCount(), 0, 'browsers do not count a stick');
    padFrame({ buttons: { 3: 1 } });
    padFrame({ buttons: { 3: 1 } });
    assert.equal(unlock.mock.callCount(), 1);
});

test('a click in a window over the page, as on the OK of the window of settings, is no shot or catch', async (t) => {
    const { game, sent } = await loadGameWithInput(t);
    sent();
    const inDialog = { closest: (selector) => (selector === 'dialog' ? {} : null) };
    for (const button of [0, 2]) {
        game.handleCanvasMouseDown({ clientX: 200, clientY: 100, button, target: inDialog });
        game.handleCanvasMouseUp({ clientX: 200, clientY: 100, button, target: inDialog });
    }
    assert.deepEqual(sent().filter(message => message.type === 'Click'), []);

    const onRoom = { closest: () => null };
    game.handleCanvasMouseDown({ clientX: 200, clientY: 100, button: 0, target: onRoom });
    game.handleCanvasMouseUp({ clientX: 200, clientY: 100, button: 0, target: onRoom });
    assert.equal(sent().filter(message => message.type === 'Click').length, 2);
});
