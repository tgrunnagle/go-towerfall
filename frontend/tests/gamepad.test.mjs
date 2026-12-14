import assert from 'node:assert/strict';
import { test } from 'node:test';

import { readPad } from '../public/Gamepad.js';
import { fakePad } from './fake-browser.mjs';

// Reads a pad that was at rest, frame by frame
const readFrames = (...frames) => {
    let previous = readPad(fakePad());
    return frames.map(held => (previous = readPad(fakePad(held), previous)));
};

test('stick directions', () => {
    const keysAt = (x, y) => readFrames({ axes: { 0: x, 1: y } })[0].keys;
    const DIAGONAL = Math.SQRT1_2;

    assert.deepEqual(keysAt(1, 0), ['D']);
    assert.deepEqual(keysAt(-1, 0), ['A']);
    assert.deepEqual(keysAt(0, 1), ['S']);
    assert.deepEqual(keysAt(0, -1), [], 'up');
    assert.deepEqual(keysAt(DIAGONAL, DIAGONAL), ['D', 'S']);
    assert.deepEqual(keysAt(-DIAGONAL, DIAGONAL), ['A', 'S']);
    assert.deepEqual(keysAt(0.9, 0.5), ['D'], 'a walk with a slight tilt');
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
