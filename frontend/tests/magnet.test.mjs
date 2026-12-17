import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 108 }, player: { width: 100, height: 40 } };
const SIM_MS = 1_700_000_000_000;

let manager, canvas, clock, error, strokes, sounds;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
    strokes = [];
    t.mock.method(canvas.ctx, 'stroke', () => strokes.push(canvas.ctx.strokeStyle));
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    sounds = [];
    manager.sounds.play = (name) => sounds.push(name);
    sprites.images = {};
    sprites.reset();
});

const update = (simTimeMs, ...states) => manager.handleGameStateUpdate({ simTimeMs, objectStates: statesById(...states) });
const draw = () => {
    canvas.ctx.drawn = [];
    strokes = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
// The arcs of a magnet that acts on the player at (x, 100), as [radius, middle]
const plainArcs = (drawn, x) => drawn
    .filter(({ name, args }) => name === 'arc' && args[0] === x
        && Math.abs(args[4] - args[3] - 2 * Constants.MAGNET_ARC_HALF_RAD) < 1e-9)
    .map(({ args }) => [args[2], (args[3] + args[4]) / 2]);
// Where the near edges of the arcs' frames are, beside the middle of the player at (x, 100)
const arcFrames = (drawn, x) => drawn
    .filter(({ name, args, x: left }) => name === 'drawImage' && args[1] === FRAMES.magnetArcs.x
        && args[2] === FRAMES.magnetArcs.y && Math.abs(left - x) < 50)
    .map(({ x: left }) => left - x);
const timeBars = (drawn) => drawn
    .filter(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.MAGNET_COLOR)
    .map(({ args }) => args[2]);

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a magnet item is drawn ${name} sprites`, () => {
        sprites.images = images;
        update(SIM_MS, { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'magnet' });

        const { x, y, w, h } = FRAMES.magnet;
        const frames = draw().filter(({ name, args }) => name === 'drawImage' && args[0] === SHEETS.items);
        if (images === SHEETS) {
            assert.deepEqual(frames.map(({ args }) => args.slice(1, 5)), [[x, y, w, h]]);
            assert.equal(frames[0].x + w, 300, 'centred on the item');
            assert.ok(Math.abs(frames[0].y + h - 200) <= Constants.ITEM_BOB_PX, 'and bobbing around its place');
        } else {
            assert.deepEqual(frames, []);
            assert.deepEqual(strokes, [Constants.MAGNET_COLOR, Constants.MAGNET_POLE_COLOR], 'the horseshoe and its tips');
        }
        assert.equal(error.mock.callCount(), 0);
    });

    test(`a magnet in effect is drawn on every player that has one ${name} sprites, and only the holder sees the time left`, () => {
        sprites.images = images;
        const fx = { magnet: SIM_MS + 5000 };
        const arcs = images === SHEETS ? [32, -32] : [[38, 0], [44, 0], [38, Math.PI], [44, Math.PI]];
        const magnetArcs = images === SHEETS ? arcFrames : plainArcs;
        update(SIM_MS, playerState('me', { fx: {} }), playerState('other', { x: 500, fx }));
        let drawn = draw();
        assert.deepEqual(magnetArcs(drawn, 100), []);
        assert.deepEqual(magnetArcs(drawn, 500), arcs, 'on the other player');
        assert.deepEqual(timeBars(drawn), []);

        update(SIM_MS, playerState('me', { fx }));
        drawn = draw();
        assert.deepEqual(magnetArcs(drawn, 100), arcs);
        assert.deepEqual(timeBars(drawn), [Constants.EFFECT_BAR_WIDTH_PX], 'a full bar');
        clock.now += 2500;
        assert.deepEqual(timeBars(draw()), [Constants.EFFECT_BAR_WIDTH_PX / 2], 'of 5 s');

        update(SIM_MS + 5000, playerState('me', { fx: {} }), playerState('other', { x: 500, fx: {} }));
        drawn = draw();
        assert.deepEqual([...magnetArcs(drawn, 100), ...magnetArcs(drawn, 500), ...timeBars(drawn)], []);
        assert.equal(error.mock.callCount(), 0);
    });
}

test('a pulled arrow is drawn where each update has it, and points down once it falls', () => {
    sprites.images = SHEETS;
    const landed = { ag: true, dx: 0, dy: 0, dir: undefined };
    const arrowAt = () => {
        const [arrow] = draw().filter(({ name, args }) => name === 'drawImage' && args[1] === FRAMES.arrow.x && args[2] === FRAMES.arrow.y);
        return arrow;
    };
    update(SIM_MS, arrowState('a', { x: 600, y: 400, ...landed }));
    const { x, y } = arrowAt();
    update(SIM_MS + 20, arrowState('a', { x: 594, y: 396, ...landed }));
    const moved = arrowAt();
    assert.deepEqual([moved.x - x, moved.y - y], [-6, -4]);
    assert.deepEqual(sounds, [], 'on its way it makes no sound');

    update(SIM_MS + 40, arrowState('a', { x: 594, y: 396, ag: false, dx: 0, dy: 8, dir: Math.PI / 2 }));
    assert.equal(manager.gameObjects.a.flightDir, Math.PI / 2);
    update(SIM_MS + 60, arrowState('a', { x: 594, y: 396, ...landed }));
    assert.deepEqual(sounds, ['landing']);
});
