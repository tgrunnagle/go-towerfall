import assert from 'node:assert/strict';
import { test } from 'node:test';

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
