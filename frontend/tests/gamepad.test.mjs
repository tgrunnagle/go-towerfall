import assert from 'node:assert/strict';
import { test } from 'node:test';

import { readPad } from '../public/Gamepad.js';
import { fakePad } from './fake-browser.mjs';
import {
    aimStick, assertSameAngle, clickMessage, itemVoteMessage, keyMessage, loadGameWithInput, padCatchOrCancel, padDraw, PLAYER_ID,
    playerUpdate, VOTE_KINDS, voteUpdate,
} from './fake-game.mjs';

// Reads a pad that was at rest, frame by frame
const readFrames = (...frames) => {
    let previous = readPad(fakePad());
    return frames.map(held => (previous = readPad(fakePad(held), previous)));
};

const STRAIGHT_UP = 3 * Math.PI / 2;
// 100,000 px from the player at (100, 100)
const farPoint = (angle) => ({ x: 100 + 100_000 * Math.cos(angle), y: 100 + 100_000 * Math.sin(angle) });

const shoot = clickMessage(0, false, farPoint(STRAIGHT_UP));
const key = (name) => [keyMessage(name, true), keyMessage(name, false)];

const CONTROLS = [
    { name: 'left stick left', held: { axes: { 0: -1 } }, messages: key('A') },
    { name: 'left stick right', held: { axes: { 0: 1 } }, messages: key('D') },
    { name: 'left stick up', held: { axes: { 1: -1 } }, messages: key('W') },
    { name: 'left stick down', held: { axes: { 1: 1 } }, messages: key('S') },
    { name: 'D-pad left', held: { buttons: { 14: 1 } }, messages: key('A') },
    { name: 'D-pad right', held: { buttons: { 15: 1 } }, messages: key('D') },
    { name: 'D-pad up', held: { buttons: { 12: 1 } }, messages: key('W') },
    { name: 'D-pad down', held: { buttons: { 13: 1 } }, messages: key('S') },
    { name: 'A', held: { buttons: { 0: 1 } }, messages: key('W') },
    { name: 'X', held: { buttons: { 2: 1 } }, messages: key('SPACE') },
    { name: 'LB', held: { buttons: { 4: 1 } }, messages: key('SPACE') },
    { name: 'RT', held: { buttons: { 7: 1 } }, messages: [padDraw, shoot] },
    { name: 'LT', held: { buttons: { 6: 1 } }, messages: [padCatchOrCancel] },
    { name: 'B', held: { buttons: { 1: 1 } }, messages: [padCatchOrCancel] },
    { name: 'Y, which does nothing', held: { buttons: { 3: 1 } }, messages: [] },
    { name: 'RB, which does nothing', held: { buttons: { 5: 1 } }, messages: [] },
];

test('each control sends one press and one release', async (t) => {
    const { padFrame, sent } = await loadGameWithInput(t);
    padFrame({});
    for (const { name, held, messages: [press, ...release] } of CONTROLS) {
        padFrame(held);
        assert.deepEqual(sent(), press ? [press] : [], `${name} pressed`);
        for (let frame = 0; frame < 5; frame++) padFrame(held);
        assert.deepEqual(sent(), [], `${name} held`);
        padFrame({});
        assert.deepEqual(sent(), release, `${name} released`);
        padFrame({});
        assert.deepEqual(sent(), [], `${name} let go`);
    }
});

test('a wavering stick sends one press', async (t) => {
    const { padFrame, sent } = await loadGameWithInput(t);
    const wavering = [
        { name: 'walk', held: (level) => ({ axes: { 0: level } }), levels: [0.35, 0.26, 0.34, 0.25, 0.36], below: 0.24, press: keyMessage('D', true) },
        { name: 'jump', held: (level) => ({ axes: { 1: -level } }), levels: [0.6, 0.46, 0.59, 0.45, 0.61], below: 0.44, press: keyMessage('W', true) },
        { name: 'fall', held: (level) => ({ axes: { 1: level } }), levels: [0.6, 0.46, 0.59, 0.45, 0.61], below: 0.44, press: keyMessage('S', true) },
        { name: 'trigger', held: (level) => ({ buttons: { 7: level } }), levels: [0.35, 0.21, 0.34, 0.2, 0.36], below: 0.19, press: padDraw },
    ];
    padFrame({});
    for (const { name, held, levels, below, press } of wavering) {
        padFrame(held(levels[0] - 0.01));
        assert.deepEqual(sent(), [], `${name} under the first threshold`);
        levels.forEach(level => padFrame(held(level)));
        assert.deepEqual(sent(), [press], name);
        padFrame(held(below));
        assert.equal(sent().length, 1, `${name} released`);
    }
});

test('the right stick sets the aim, and letting go keeps it', async (t) => {
    const { game, padFrame } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    const stick = (angle, length) => ({ axes: aimStick(angle, length) });
    const assertAim = (expected, message) =>
        assertSameAngle(manager.gameObjects[PLAYER_ID].interpDirection(), expected, message);

    padFrame({});
    padFrame(stick(1, 0.29));
    assertAim(STRAIGHT_UP, 'inside the threshold');
    for (const angle of [0, 1, Math.PI / 2, 3, -2, -0.1]) {
        padFrame(stick(angle));
        assertAim(angle, 'pushed');
        padFrame(stick(angle + 1, 0.29));
        assertAim(angle, 'let go');
    }

    padFrame(stick(1, 0.31));
    manager.handleGameStateUpdate(playerUpdate({ x: 300, y: 250, dx: 200, dy: -100 }));
    const { lastUpdateFromServer } = manager.gameObjects[PLAYER_ID].clientState;
    padFrame({}, lastUpdateFromServer + 100);
    assertAim(1, 'while the player moves');
    // The player is drawn at (320, 240)
    const { x, y } = manager.pointer;
    assert.ok(Math.hypot(x - (320 + 120 * Math.cos(1)), y - (240 + 120 * Math.sin(1))) < 1e-6, `reticle at ${x}, ${y}`);
});

test('stick directions', () => {
    const keysAt = (x, y) => readFrames({ axes: { 0: x, 1: y } })[0].keys;
    const DIAGONAL = Math.SQRT1_2;

    assert.deepEqual(keysAt(1, 0), ['D']);
    assert.deepEqual(keysAt(-1, 0), ['A']);
    assert.deepEqual(keysAt(0, 1), ['S']);
    assert.deepEqual(keysAt(0, -1), ['W']);
    assert.deepEqual(keysAt(DIAGONAL, DIAGONAL), ['D', 'S']);
    assert.deepEqual(keysAt(-DIAGONAL, DIAGONAL), ['A', 'S']);
    assert.deepEqual(keysAt(DIAGONAL, -DIAGONAL), ['D', 'W']);
    assert.deepEqual(keysAt(-DIAGONAL, -DIAGONAL), ['A', 'W']);
    assert.deepEqual(keysAt(0.9, 0.5), ['D'], 'a walk with a slight tilt down');
    assert.deepEqual(keysAt(0.9, -0.5), ['D'], 'a walk with a slight tilt up');
});

test('keys pressed at once are ordered with the dash last', () => {
    const [{ keys }] = readFrames({ axes: { 0: 1, 1: 1 }, buttons: { 0: 1, 2: 1, 14: 1 } });
    assert.deepEqual(keys, ['A', 'D', 'S', 'W', 'SPACE']);
});

test('a key is held while one of its controls is', () => {
    const frames = readFrames(
        { buttons: { 2: 1 } }, { buttons: { 2: 1, 4: 1 } }, { buttons: { 4: 1 } }, {},
    );
    assert.deepEqual(frames.map(({ keys }) => keys), [['SPACE'], ['SPACE'], ['SPACE'], []]);
});

test('a control held when the reading starts counts after its release', () => {
    const rightTrigger = (value) => fakePad({ buttons: { 7: value } });
    let state = null;
    const isDrawing = (value) => (state = readPad(rightTrigger(value), state)).isDrawing;

    assert.equal(isDrawing(1), false);
    assert.equal(isDrawing(1), false);
    assert.equal(isDrawing(0.25), false, 'not released yet');
    assert.equal(isDrawing(1), false);
    assert.equal(isDrawing(0), false);
    assert.equal(isDrawing(1), true);
});

test('a pad with fewer buttons and axes reads as let go', () => {
    const { keys, isDrawing, aimAngle } = readPad({ index: 0, axes: [], buttons: [] });
    assert.deepEqual({ keys, isDrawing, aimAngle }, { keys: [], isDrawing: false, aimAngle: null });
});

test('the D-pad votes for the dead', async (t) => {
    const { game, padFrame, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    const press = (button) => {
        padFrame({ buttons: { [button]: 1 } });
        const messages = sent();
        padFrame({});
        return [...messages, ...sent()];
    };
    const LEFT = 14, UP = 12, RIGHT = 15, DOWN = 13;
    padFrame({});

    manager.handleGameStateUpdate(voteUpdate({ seq: 1, dead: true }));
    assert.deepEqual(press(LEFT), [itemVoteMessage(VOTE_KINDS[0])], 'left');
    assert.deepEqual(press(UP), [itemVoteMessage(VOTE_KINDS[1])], 'up');
    assert.deepEqual(press(RIGHT), [itemVoteMessage(VOTE_KINDS[2])], 'right');
    assert.deepEqual(press(DOWN), [keyMessage('S', true), keyMessage('S', false)], 'down, which votes for nothing');
    assert.equal(manager.itemVote.chosen, VOTE_KINDS[2]);

    // Held as the player dies, the button lets go of its key, and votes once pressed again
    manager.handleGameStateUpdate(voteUpdate({ seq: 2, dead: false }));
    padFrame({ buttons: { [LEFT]: 1 } });
    assert.deepEqual(sent(), [keyMessage('A', true)], 'left moves the living');
    manager.handleGameStateUpdate(voteUpdate({ seq: 3, dead: true }));
    padFrame({ buttons: { [LEFT]: 1 } });
    assert.deepEqual(sent(), [keyMessage('A', false)], 'left held as the player died');
    padFrame({});
    assert.deepEqual(press(LEFT), [itemVoteMessage(VOTE_KINDS[0])], 'left pressed again');

    // Alive again, the D-pad moves
    manager.handleGameStateUpdate(voteUpdate({ seq: 4, dead: false }));
    assert.deepEqual(press(LEFT), [keyMessage('A', true), keyMessage('A', false)], 'left');
    assert.deepEqual(press(UP), [keyMessage('W', true), keyMessage('W', false)], 'up');
    assert.deepEqual(press(RIGHT), [keyMessage('D', true), keyMessage('D', false)], 'right');

    // Dead without a vote, it neither moves nor votes
    manager.handleGameStateUpdate(voteUpdate({ seq: 5, dead: true, itemVote: null }));
    assert.deepEqual(press(LEFT), [], 'left without a vote');
});

test('View switches teams while the player may, as T does', async (t) => {
    const { game, padFrame, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    const VIEW = 8, MENU = 9;
    const press = (button) => {
        padFrame({ buttons: { [button]: 1 } });
        const messages = sent();
        padFrame({ buttons: { [button]: 1 } });
        padFrame({});
        return [...messages, ...sent()];
    };
    const teamMatch = (phase) => ({
        seq: phase === 'countdown' ? 1 : 2,
        ...playerUpdate({ team: 1 }),
        match: {
            phase, round: 1, roundsToWin: 3, winnerId: '', winnerName: '',
            scores: [
                { playerId: PLAYER_ID, name: 'Me', team: 1, wins: 0 }, { playerId: 'mate', name: 'Mate', team: 1, wins: 0 },
                { playerId: 'foe', name: 'Foe', team: 2, wins: 0 },
            ],
        },
    });
    padFrame({});

    manager.handleGameStateUpdate(teamMatch('countdown'));
    assert.deepEqual(press(VIEW), [{ type: 'SwitchTeam', payload: {} }], 'once per press, also when held');
    assert.deepEqual(press(MENU), [], 'Menu stays free');

    manager.handleGameStateUpdate(teamMatch('playing'));
    assert.deepEqual(press(VIEW), [{ type: 'SwitchTeam', payload: {} }], 'also while a round is played, for the next one');
});
