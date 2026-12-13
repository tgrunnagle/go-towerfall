import assert from 'node:assert/strict';
import { test } from 'node:test';

import { GameStateManager } from '../public/GameStateManager.js';

const player = (id, state) => ({ id, objectType: 'player', x: 100, y: 100, dx: 0, dy: 0, dead: false, dir: 0, ...state });
const arrow = (id, state) => ({ id, objectType: 'arrow', x: 50, y: 50, dx: 0, dy: 0, dir: 0, ...state });
const bullet = (id, state) => ({ id, objectType: 'bullet', x: 50, y: 50, dx: 1, dy: 0, ...state });

const managerWith = (...states) => {
    const manager = new GameStateManager();
    manager.handleGameStateUpdate({
        fullUpdate: true,
        objectStates: Object.fromEntries(states.map(state => [state.id, state])),
    });
    return manager;
};

const heldIds = (manager) => Object.keys(manager.gameObjects).sort();

test('a full update removes the objects missing from it', () => {
    const manager = managerWith(player('p1'), player('p2'), arrow('a1'));
    const kept = manager.gameObjects.p1;

    manager.handleGameStateUpdate({
        fullUpdate: true,
        objectStates: { p1: player('p1', { x: 150 }), a2: arrow('a2') },
    });

    assert.deepEqual(heldIds(manager), ['a2', 'p1']);
    assert.equal(manager.gameObjects.p1, kept, 'an object in both is updated, not replaced');
    assert.equal(kept.serverState.x, 150);
});

test('a full update with no objects removes them all', () => {
    const manager = managerWith(player('p1'), arrow('a1'));
    manager.handleGameStateUpdate({ fullUpdate: true });
    assert.deepEqual(heldIds(manager), []);
});

test('a partial update keeps the objects missing from it', () => {
    const manager = managerWith(player('p1'), player('p2'), arrow('a1'));

    manager.handleGameStateUpdate({
        fullUpdate: false,
        objectStates: { p1: player('p1', { x: 150 }), a2: arrow('a2') },
    });
    assert.deepEqual(heldIds(manager), ['a1', 'a2', 'p1', 'p2']);
    assert.equal(manager.gameObjects.p1.serverState.x, 150);
    assert.equal(manager.gameObjects.p2.serverState.x, 100);

    manager.handleGameStateUpdate({ fullUpdate: false });
    assert.deepEqual(heldIds(manager), ['a1', 'a2', 'p1', 'p2'], 'no objects in the update');
});

test('a known object is animated on its events, and removed when destroyed', () => {
    const manager = managerWith(player('p1'), bullet('b1'), arrow('a1'));
    const { animations } = manager.animationManager;
    const animationsAfter = (type, data) => {
        manager.handleGameStateUpdate({ objectStates: {}, events: [{ type, data }] });
        return animations.size;
    };

    assert.equal(animationsAfter('object_created', { objectID: 'b1' }), 1);
    assert.equal(animationsAfter('player_died', { objectID: 'p1' }), 3, 'a kill adds the blink and the particles');
    assert.deepEqual(heldIds(manager), ['a1', 'b1', 'p1']);
    assert.equal(animationsAfter('object_destroyed', { objectID: 'a1', x: 50, y: 50 }), 4);
    assert.deepEqual(heldIds(manager), ['b1', 'p1']);
});

for (const type of ['object_created', 'object_destroyed', 'player_died']) {
    test(`${type} event for an unknown object is ignored, and later events still apply`, () => {
        const manager = managerWith(player('p1'), arrow('a1'));

        manager.handleGameStateUpdate({
            objectStates: {},
            events: [
                { type, data: { objectID: 'unknown', x: 10, y: 10 } },
                { type: 'object_destroyed', data: { objectID: 'a1', x: 50, y: 50 } },
            ],
            trainingInfo: { episode: 2 },
        });

        assert.deepEqual(heldIds(manager), ['p1']);
        assert.equal(manager.animationManager.animations.size, 1, 'only the known object is animated');
        assert.deepEqual(manager.trainingInfo, { episode: 2 }, 'the rest of the update applies');
    });
}
