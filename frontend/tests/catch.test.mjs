import assert from 'node:assert/strict';
import { after, beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { CATCH_CUES, FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

// Server times in ms: a press at PRESSED sets ccd to CCD
const PRESSED = 50_000;
const CCD = PRESSED + 750;
const FRAME_MS = Constants.CUE_FRAME_SEC * 1000;

let manager, canvas, clock;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas();
    sprites.images = { player: { sheet: 'player' }, items: { sheet: 'items' }, cues: { sheet: 'cues' } };
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    update({ me: { cth: false, ccd: 0 }, other: { cth: false, ccd: 0 } }, { fullUpdate: true });
});

after(() => { sprites.images = {}; });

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
    return canvas.ctx.drawn;
};
// The catch cue frame a player shows, centred on it, or null for none
const cue = (ms, id) => {
    const names = draw(ms)
        .filter(({ name, args }) => name === 'drawImage' && args[0]?.sheet === 'cues')
        .filter(({ args }) => Math.abs(args[5] + args[7] / 2 - X[id]) < 1e-9)
        .map(({ args }) => Object.keys(CATCH_CUES).flatMap(kind => CATCH_CUES[kind])
            .find(name => FRAMES[name].x === args[1] && FRAMES[name].y === args[2]))
        .filter(Boolean);
    assert.ok(names.length <= 1);
    return names[0] ?? null;
};

test('every player shows corners as a window opens, and while it is open, and no ring', () => {
    assert.equal(cue(0, 'me'), null);
    const open = { cth: true, ccd: CCD };
    at(0, { me: open, other: open });
    assert.equal(cue(0, 'me'), 'catchOpen0');
    assert.equal(cue(FRAME_MS, 'other'), 'catchOpen1', 'every player shows it');
    assert.equal(cue(140, 'me'), 'catchOpen1', 'the last frame stays while the window is open');
    assert.equal(draw(140).filter(({ name }) => name === 'arc').length, 0);
});

test('a miss spreads the corners, and dots show as the cooldown ends, for every player', () => {
    const open = { cth: true, ccd: CCD };
    const missed = { cth: false, ccd: CCD };
    at(0, { me: open, other: open });
    at(150, { me: missed, other: missed });
    for (const id of ['me', 'other']) {
        assert.equal(cue(150, id), 'catchMiss0');
        assert.equal(cue(150 + FRAME_MS, id), 'catchMiss1');
        assert.equal(cue(150 + 2 * FRAME_MS, id), null, 'nothing while it cools down');
        assert.equal(cue(749, id), null);
    }
    assert.equal(cue(750, 'me'), 'catchReady0');
    assert.equal(cue(750 + FRAME_MS, 'other'), 'catchReady1');
    assert.equal(cue(750 + 2 * FRAME_MS, 'me'), null);
    assert.equal(manager.gameObjects.me.catchIndicator, null);
});

test('a state without cth shows no cue', () => {
    at(0, { me: {} });
    assert.equal(cue(0, 'me'), null);
});

test('a player first seen catching shows no cue, and no miss after it', () => {
    manager.gameObjects = {};
    update({ me: { cth: true, ccd: CCD - 700 } }, { fullUpdate: true });
    assert.equal(cue(0, 'me'), null);
    at(20, { me: { cth: true, ccd: CCD - 700 } });
    at(100, { me: { cth: false, ccd: CCD - 700 } });
    assert.equal(cue(100, 'me'), null);
});

for (const [name, ac] of [['a gained arrow', 3], ['full arrows', 4]]) {
    test(`a catch is no miss, with ${name}`, () => {
        at(0, { me: { cth: true, ccd: CCD, ac } });
        at(60, { me: { cth: true, ccd: PRESSED + 60, ac: 4 } });
        assert.equal(cue(100, 'me'), 'catchOpen1', 'the window stays open');
        at(150, { me: { cth: false, ccd: PRESSED + 60, ac: 4 } });
        assert.equal(cue(150, 'me'), null);
        assert.equal(cue(750, 'me'), null);
    });
}

test('a second catch in a window is no miss either', () => {
    at(0, { me: { cth: true, ccd: CCD } });
    at(60, { me: { cth: true, ccd: PRESSED + 60 } });
    at(80, { me: { cth: true, ccd: PRESSED + 80 } });
    at(150, { me: { cth: false, ccd: PRESSED + 80 } });
    assert.equal(cue(150, 'me'), null);
});

test('a new window whose gap the client did not see can be a miss', () => {
    at(0, { me: { cth: true, ccd: CCD } });
    at(60, { me: { cth: true, ccd: PRESSED + 60 } });
    at(160, { me: { cth: true, ccd: CCD + 160 } });
    assert.equal(cue(160, 'me'), 'catchOpen0', 'the new window opens');
    at(310, { me: { cth: false, ccd: CCD + 160 } });
    assert.equal(cue(310, 'me'), 'catchMiss0');
    assert.equal(cue(910, 'me'), 'catchReady0');
});

test('a window a shot ends early is a miss, ready at the same cooldown end', () => {
    at(0, { me: { cth: true, ccd: CCD } });
    at(50, { me: { cth: false, ccd: CCD, sht: true } });
    assert.equal(cue(50, 'me'), 'catchMiss0');
    assert.equal(cue(750, 'me'), 'catchReady0');
});

for (const [name, next] of [
    ['a death', { dead: true, ccd: PRESSED + 200 }],
    ['a room reset', { ccd: PRESSED + 200 }],
]) {
    test(`${name} ends the catch cues`, () => {
        at(0, { me: { cth: true, ccd: CCD } });
        at(150, { me: { cth: false, ccd: CCD } });
        at(200, { me: { cth: false, ...next } });
        at(220, { me: { cth: false, ccd: next.ccd } });
        assert.equal(cue(220, 'me'), null);
        assert.equal(cue(750, 'me'), null);
    });
}

test('only the current player hears its catch cues, each once', (t) => {
    const played = [];
    manager.sounds.play = (name, isOwn) => played.push([name, isOwn]);
    const open = { cth: true, ccd: CCD };
    const missed = { cth: false, ccd: CCD };
    at(0, { me: open, other: open });
    for (const ms of [0, 16, 32]) draw(ms);
    at(150, { me: missed, other: missed });
    for (const ms of [150, 166, 749, 750, 766, 900]) draw(ms);
    assert.deepEqual(played, [['catchOpen', true], ['catchMiss', true], ['catchReady', true]]);
});

test('a catch cue heard too late, as after a hidden page, is skipped', (t) => {
    const played = [];
    manager.sounds.play = (name, isOwn) => played.push(name);
    const late = Constants.CUE_SOUND_LATE_MS;
    at(0, { me: { cth: true, ccd: CCD } });
    draw(late - 1);
    at(150, { me: { cth: false, ccd: CCD } });
    draw(150 + late);
    draw(750 + late);
    draw(900);
    assert.deepEqual(played, ['catchOpen'], 'the miss and the ready came too late');
});

test('the catch cue of a giant is as much bigger as it is', () => {
    at(0, { me: { cth: true, ccd: CCD, rad: 40 } });
    const corners = draw(0).find(({ name, args }) => name === 'drawImage' && args[0]?.sheet === 'cues');
    assert.equal(corners.args[7], 24 * 2 * 2, 'two times its width in art pixels times the art scale');
    assert.equal(corners.args[5] + corners.args[7] / 2, X.me);
});

test('without the cue sheet, a catching player shows a plain outline, grey after a miss', () => {
    sprites.images = { player: { sheet: 'player' }, items: { sheet: 'items' } };
    const outline = (ms) => {
        canvas.ctx.strokeStyles = [];
        const original = Object.getOwnPropertyDescriptor(canvas.ctx, 'strokeStyle');
        let stroke;
        Object.defineProperty(canvas.ctx, 'strokeStyle', {
            configurable: true, get: () => stroke, set: (value) => { stroke = value; canvas.ctx.strokeStyles.push(value); },
        });
        const arcs = draw(ms).filter(({ name, args }) => name === 'arc' && args[0] === X.me);
        if (original) Object.defineProperty(canvas.ctx, 'strokeStyle', original);
        return { arcs, strokes: canvas.ctx.strokeStyles };
    };
    at(0, { me: { cth: true, ccd: CCD } });
    const open = outline(0);
    assert.equal(open.arcs.length, 1);
    assert.equal(open.arcs[0].args[2], 20 + Constants.CATCH_CUE_PLAIN_LINE_WIDTH);
    assert.ok(open.strokes.includes(Constants.CATCH_CUE_PLAIN_COLOR));
    at(150, { me: { cth: false, ccd: CCD } });
    assert.ok(outline(150).strokes.includes(Constants.CATCH_CUE_PLAIN_MISSED_COLOR));
});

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
