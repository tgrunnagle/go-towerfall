import assert from 'node:assert/strict';
import { test } from 'node:test';

import { GameStateManager } from '../public/GameStateManager.js';
import { FakeCanvas } from './fake-browser.mjs';

const player = (id, state) => ({ id, objectType: 'player', x: 100, y: 100, dx: 0, dy: 0, dead: false, dir: 0, ...state });
const arrow = (id, state) => ({ id, objectType: 'arrow', x: 50, y: 50, dx: 0, dy: 0, dir: 0, ...state });
const item = (id, state) => ({ id, objectType: 'item', x: 50, y: 50, rad: 12, kind: 'bomb', ...state });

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

test('an empty spectator list clears the names shown', () => {
    const manager = new GameStateManager();
    const texts = () => {
        const { ctx } = new FakeCanvas();
        manager.drawSpectators(ctx);
        return ctx.drawn.map(({ args }) => args[0]);
    };
    manager.handleSpectatorsUpdate({ spectators: ['Ann', 'Bob'] });
    assert.deepEqual(texts(), ['Spectators:', 'Ann', 'Bob']);

    manager.handleSpectatorsUpdate({ spectators: [] });
    assert.deepEqual(texts(), []);
});

test('a spectator list older than the one shown changes nothing', () => {
    const manager = new GameStateManager();
    const namesAfter = (payload) => {
        manager.handleSpectatorsUpdate(payload);
        return manager.spectators;
    };
    assert.deepEqual(namesAfter({ spectators: ['Ann'], seq: 2 }), ['Ann']);
    assert.deepEqual(namesAfter({ spectators: ['Bob'], seq: 1 }), ['Ann']);
    assert.deepEqual(namesAfter({ spectators: [], seq: 3 }), []);
    assert.deepEqual(namesAfter({ spectators: ['Ann'], seq: 2 }), []);

    // The order is not that of the updates, and a new connection starts it over
    manager.handleGameStateUpdate({ seq: 50, fullUpdate: true, objectStates: {} });
    assert.deepEqual(namesAfter({ spectators: ['Ann'], seq: 4 }), ['Ann']);
    manager.startUpdateOrder();
    assert.deepEqual(namesAfter({ spectators: ['Bob'], seq: 1 }), ['Bob']);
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
    const manager = managerWith(player('p1'), item('i1'), arrow('a1'));
    // No object has an animation of its own when it is created
    manager.gameObjects.i1.onCreateAnimation = () => () => true;
    const { animations } = manager.animationManager;
    const animationsAfter = (type, data) => {
        manager.handleGameStateUpdate({ objectStates: {}, events: [{ type, data }] });
        return animations.size;
    };

    assert.equal(animationsAfter('object_created', { objectID: 'i1' }), 1);
    assert.equal(animationsAfter('player_died', { objectID: 'p1' }), 3, 'a kill adds the blink and the particles');
    assert.deepEqual(heldIds(manager), ['a1', 'i1', 'p1']);
    assert.equal(animationsAfter('object_destroyed', { objectID: 'a1', x: 50, y: 50 }), 4);
    assert.deepEqual(heldIds(manager), ['i1', 'p1']);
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

test('a full update animates an arrow it reports as destroyed, and then removes it', () => {
    const manager = managerWith(player('p1'), arrow('a1'), arrow('a2'));
    manager.handleGameStateUpdate({
        seq: 2, fullUpdate: true, objectStates: { p1: player('p1') },
        events: [{ type: 'object_destroyed', data: { objectID: 'a1', x: 50, y: 50 } }],
    });
    assert.equal(manager.animationManager.animations.size, 1);
    assert.deepEqual(heldIds(manager), ['p1']);
});

// Updates in the order they arrive. States tell them apart by x
const apply = (manager, ...updates) => updates.forEach(([seq, objectStates, rest]) =>
    manager.handleGameStateUpdate({ seq, objectStates, events: [], ...rest }));
const full = { fullUpdate: true };

test('an older update does not bring back an arrow', () => {
    const manager = managerWith();
    apply(manager,
        [1, { p1: player('p1', { x: 100 }), a1: arrow('a1') }, full],
        [3, { p1: player('p1', { x: 300 }) }, full],
        [2, { p1: player('p1', { x: 200 }), a1: arrow('a1', { x: 60 }) }],
    );
    assert.deepEqual(heldIds(manager), ['p1']);
    assert.equal(manager.gameObjects.p1.serverState.x, 300, 'nor move a player back');
});

test('an older update does not bring back an arrow a partial one removed', () => {
    const manager = managerWith();
    const destroyed = { events: [{ type: 'object_destroyed', data: { objectID: 'a1', x: 50, y: 50 } }] };
    apply(manager,
        [1, { p1: player('p1'), a1: arrow('a1') }, full],
        [4, { a1: null }, destroyed],
        [2, { a1: arrow('a1') }],
        [3, { p1: player('p1'), a1: arrow('a1') }, full],
    );
    assert.deepEqual(heldIds(manager), ['p1']);

    apply(manager, [5, { p1: player('p1') }, full]);
    assert.equal(manager.objectSeqs.size, 0, 'a full update is the last word on every object');
    apply(manager, [2, { a1: arrow('a1') }]);
    assert.deepEqual(heldIds(manager), ['p1']);
});

test('an older update still applies to other objects', () => {
    const manager = managerWith();
    apply(manager,
        [1, { p1: player('p1', { x: 100 }), p2: player('p2', { x: 100 }) }, full],
        [3, { p1: player('p1', { x: 300 }) }],
        [2, { p1: player('p1', { x: 200 }), p2: player('p2', { x: 200 }), a1: arrow('a1') }],
    );
    assert.deepEqual(heldIds(manager), ['a1', 'p1', 'p2']);
    assert.equal(manager.gameObjects.p1.serverState.x, 300);
    assert.equal(manager.gameObjects.p2.serverState.x, 200);
});

for (const [name, objectStates] of [['with objects', { p1: player('p1', { x: 200 }) }], ['with none', undefined]]) {
    test(`an older full update ${name} keeps what newer updates added`, () => {
        const manager = managerWith();
        apply(manager,
            [1, { p1: player('p1'), a1: arrow('a1') }, full],
            [3, { p1: player('p1', { x: 300 }), a2: arrow('a2') }],
            [2, objectStates, full],
        );
        assert.deepEqual(heldIds(manager), ['a2', 'p1']);
        assert.equal(manager.gameObjects.p1.serverState.x, 300);
    });
}

for (const [name, updates] of [
    ['one that a newer full update left out', [
        [5, { p1: player('p1') }, full],
        [3, { p1: player('p1'), a1: arrow('a1') }, full],
        [4, { a1: arrow('a1') }],
    ]],
    ['one that a newer partial update removed', [
        [1, { p1: player('p1'), a1: arrow('a1') }, full],
        [4, { a1: null }, { events: [{ type: 'object_destroyed', data: { objectID: 'a1', x: 50, y: 50 } }] }],
        [2, { p1: player('p1'), a1: arrow('a1') }, full],
        [3, { a1: arrow('a1') }],
    ]],
]) {
    test(`a late full update does not let a later one bring back an arrow: ${name}`, () => {
        const manager = managerWith();
        apply(manager, ...updates);
        assert.deepEqual(heldIds(manager), ['p1']);
    });
}

test('an older update still plays its events, and does not set the training info back', () => {
    const manager = managerWith();
    apply(manager,
        [1, { p1: player('p1') }, full],
        [3, { p1: player('p1') }, { trainingInfo: { episode: 2 } }],
        [2, { p1: player('p1', { dead: true }) }, {
            events: [{ type: 'player_died', data: { objectID: 'p1', x: 100, y: 100 } }],
            trainingInfo: { episode: 1 },
        }],
    );
    assert.equal(manager.animationManager.animations.size, 2, 'the blink and the particles');
    assert.equal(manager.gameObjects.p1.serverState.dead, false);
    assert.deepEqual(manager.trainingInfo, { episode: 2 });
});

test('an update without seq applies after any other', () => {
    const manager = managerWith();
    apply(manager,
        [5, { p1: player('p1', { x: 100 }) }, full],
        [undefined, { p1: player('p1', { x: 200 }), a1: arrow('a1') }, { trainingInfo: { episode: 2 } }],
    );
    assert.deepEqual(heldIds(manager), ['a1', 'p1']);
    assert.equal(manager.gameObjects.p1.serverState.x, 200);
    assert.deepEqual(manager.trainingInfo, { episode: 2 });
});

for (const start of ['startUpdateOrder', 'reset']) {
    test(`${start}() makes the updates of another room apply from its first`, () => {
        const manager = managerWith();
        apply(manager, [100, { p1: player('p1'), a1: arrow('a1') }, full]);
        manager[start]();
        apply(manager, [1, { p2: player('p2') }, full], [2, { p2: player('p2', { x: 200 }) }]);
        assert.deepEqual(heldIds(manager), ['p2']);
        assert.equal(manager.gameObjects.p2.serverState.x, 200);
    });
}

const block = (id, state) => ({ id, objectType: 'block', pts: [{ X: 0, Y: 0 }, { X: 20, Y: 0 }, { X: 20, Y: 20 }, { X: 0, Y: 20 }], ...state });

test('a full update sets the theme, and one that is not full leaves it', () => {
    const manager = new GameStateManager();
    manager.handleGameStateUpdate({ seq: 1, fullUpdate: true, mapTheme: 'meadow', objectStates: { b1: block('b1') } });
    assert.equal(manager.blockLayer.theme, 'meadow');

    manager.handleGameStateUpdate({ seq: 2, fullUpdate: true, mapTheme: 'castle', objectStates: { b2: block('b2') } });
    assert.equal(manager.blockLayer.theme, 'castle');

    manager.handleGameStateUpdate({ seq: 3, fullUpdate: false, objectStates: {} });
    assert.equal(manager.blockLayer.theme, 'castle');
});

test('an old full update keeps the theme', () => {
    const manager = new GameStateManager();
    // The full update of the new map arrives before the last one of the old map
    manager.handleGameStateUpdate({ seq: 5, fullUpdate: true, mapTheme: 'castle', objectStates: { b2: block('b2') } });
    manager.handleGameStateUpdate({ seq: 4, fullUpdate: true, mapTheme: 'meadow', objectStates: { b1: block('b1') } });

    assert.equal(manager.blockLayer.theme, 'castle');
    assert.deepEqual(heldIds(manager), ['b2'], 'the blocks of the old map do not come back');
});
