import assert from 'node:assert/strict';
import { test } from 'node:test';

import { GameObjectWithPosition } from '../public/game_objects/GameObject.js';

const assertPosition = ({ predictedX, predictedY }, [x, y]) => {
    assert.ok(Math.abs(predictedX - x) < 1e-9, `x: expected ${predictedX} to be ${x}`);
    assert.ok(Math.abs(predictedY - y) < 1e-9, `y: expected ${predictedY} to be ${y}`);
};

// An object drawn at (0, 0) whose last update, at updateMs, put it at (100, -50)
const updateMs = 1000;
const updatedObject = (rendersSinceUpdate, velocity) => {
    const object = new GameObjectWithPosition({ x: 0, y: 0 });
    object.setServerState({ x: 100, y: -50, ...velocity });
    object.setClientState(updateMs, 'lastUpdateFromServer');
    object.setClientState(rendersSinceUpdate, 'rendersSinceUpdate');
    return object;
};

test('the frames right after an update show the server position', () => {
    assertPosition(updatedObject(0).interpPosition(updateMs), [100, -50]);
    assertPosition(updatedObject(4).interpPosition(updateMs), [100, -50]);
});

test('later frames move a fifth of the way to the server position', () => {
    const object = updatedObject(5);
    assertPosition(object.interpPosition(updateMs), [20, -10]);
    assertPosition(object.interpPosition(updateMs), [36, -18]);

    for (let frame = 0; frame < 200; frame++) object.interpPosition(updateMs);
    assertPosition(object.interpPosition(updateMs), [100, -50]);
});

test('velocity moves the object between updates, by the time since the last one', (t) => {
    const object = updatedObject(0, { dx: 200, dy: -80 });
    assertPosition(object.interpPosition(updateMs), [100, -50]);
    assertPosition(object.interpPosition(updateMs + 250), [150, -70]);
    assertPosition(object.interpPosition(updateMs + 500), [200, -90]);

    // The next update starts the prediction over from its position
    object.setClientState(5, 'rendersSinceUpdate');
    t.mock.method(performance, 'now', () => updateMs + 750);
    object.setServerState({ x: 205, y: -95, dx: 200, dy: -80 });
    assertPosition(object.interpPosition(updateMs + 750), [205, -95]);
    assertPosition(object.interpPosition(updateMs + 1000), [255, -115]);
});
