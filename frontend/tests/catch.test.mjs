import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const RING_RADIUS = 20 + Constants.CATCH_RING_OFFSET;
// Server times in ms: a press at PRESSED sets ccd to CCD
const PRESSED = 50_000;
const CCD = PRESSED + 750;

let manager, canvas, clock;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas();
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    update({ me: { cth: false, ccd: 0 }, other: { cth: false, ccd: 0 } }, { fullUpdate: true });
});

const X = { me: 100, other: 300 };
const update = (states, rest) => manager.handleGameStateUpdate({
    objectStates: statesById(...Object.entries(states).map(([id, state]) => playerState(id, { x: X[id], ...state }))),
    ...rest,
});
const at = (ms, states, rest) => {
    clock.now = 10_000 + ms;
    update(states, rest);
};
const draw = (ms) => {
    clock.now = 10_000 + ms;
    canvas.ctx.drawn = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn.filter(({ name }) => name === 'arc');
};
// How much of the ring a player shows: 0 to 1, or null for none. Over the faint
// full ring, the first arc, lies the arc itself
const ring = (ms, id) => {
    const arcs = draw(ms).filter(({ args }) => args[0] === X[id] && args[2] === RING_RADIUS);
    if (!arcs.length) return null;
    assert.equal(arcs.length, 2);
    const [, , , start, end] = arcs[1].args;
    return (end - start) / (2 * Math.PI);
};
const assertNear = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, `${actual}, not ${expected}`);

test('a catching player shows a ring', () => {
    assert.equal(ring(0, 'me'), null);
    const open = { cth: true, ccd: CCD };
    const missed = { cth: false, ccd: CCD };

    at(0, { me: open, other: open });
    assert.equal(ring(0, 'me'), 1);
    assert.equal(ring(100, 'other'), 1, 'every player shows it');
    assert.ok(RING_RADIUS < 20 + Constants.SHOT_INDICATOR_RING_OFFSET);

    at(150, { me: missed, other: missed });
    assert.equal(ring(150, 'me'), 1);
    assertNear(ring(450, 'me'), 0.5);
    assert.equal(ring(450, 'other'), null, 'only the current player sees its cooldown');
    at(500, { me: missed });
    assertNear(ring(600, 'me'), 0.25);
    assert.equal(ring(750, 'me'), null, 'gone when the cooldown ends');
});

test('a state without cth shows no ring', () => {
    at(0, { me: {} });
    assert.equal(ring(0, 'me'), null);
});

test('a player first seen catching shows a ring, and no cooldown after it', () => {
    manager.gameObjects = {};
    update({ me: { cth: true, ccd: CCD - 700 } }, { fullUpdate: true });
    assert.equal(ring(0, 'me'), 1);
    at(20, { me: { cth: true, ccd: CCD - 700 } });
    at(100, { me: { cth: false, ccd: CCD - 700 } });
    assert.equal(ring(100, 'me'), null);
});

for (const [name, ac] of [['a gained arrow', 3], ['full arrows', 4]]) {
    test(`the ring does not drain after a catch, with ${name}`, () => {
        at(0, { me: { cth: true, ccd: CCD, ac } });
        at(60, { me: { cth: true, ccd: PRESSED + 60, ac: 4 } });
        assert.equal(ring(60, 'me'), 1, 'the window stays open');
        at(150, { me: { cth: false, ccd: PRESSED + 60, ac: 4 } });
        assert.equal(ring(150, 'me'), null);
    });
}

test('a second catch in a window is no miss either', () => {
    at(0, { me: { cth: true, ccd: CCD } });
    at(60, { me: { cth: true, ccd: PRESSED + 60 } });
    at(80, { me: { cth: true, ccd: PRESSED + 80 } });
    at(150, { me: { cth: false, ccd: PRESSED + 80 } });
    assert.equal(ring(150, 'me'), null);
});

test('a new window whose gap the client did not see can be a miss', () => {
    at(0, { me: { cth: true, ccd: CCD } });
    at(60, { me: { cth: true, ccd: PRESSED + 60 } });
    at(160, { me: { cth: true, ccd: CCD + 160 } });
    at(310, { me: { cth: false, ccd: CCD + 160 } });
    assertNear(ring(610, 'me'), 0.5);
});

test('a window a shot ends early drains until the same cooldown end', () => {
    at(0, { me: { cth: true, ccd: CCD } });
    at(50, { me: { cth: false, ccd: CCD, sht: true } });
    assertNear(ring(400, 'me'), 0.5);
    assert.equal(ring(750, 'me'), null);
});

for (const [name, next] of [
    ['a death', { dead: true, ccd: PRESSED + 200 }],
    ['a room reset', { ccd: PRESSED + 200 }],
]) {
    test(`${name} ends the cooldown ring`, () => {
        at(0, { me: { cth: true, ccd: CCD } });
        at(150, { me: { cth: false, ccd: CCD } });
        at(200, { me: { cth: false, ...next } });
        at(220, { me: { cth: false, ccd: next.ccd } });
        assert.equal(ring(220, 'me'), null);
    });
}

test('a catch flashes', (t) => {
    const error = t.mock.method(console, 'error', () => {});
    for (const objectID of ['other', 'unknown']) {
        const flash = (ms) => draw(ms).find(({ args }) => args[0] === 330 && args[1] === 90);
        clock.now = 10_000;
        manager.handleGameStateUpdate({
            objectStates: {}, events: [{ type: 'arrow_caught', data: { objectID, x: 330, y: 90 } }],
        });
        const first = flash(0);
        const later = flash(200);
        assert.ok(first && later.args[2] > first.args[2], 'it grows');
        assert.equal(flash(250), undefined, 'and is gone after 0.25 s');
        assert.equal(manager.animationManager.animations.size, 0);
    }
    assert.equal(error.mock.callCount(), 0);
});
