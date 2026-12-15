import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 108 }, player: { width: 100, height: 40 } };
const SIM_MS = 1_700_000_000_000;

let manager, canvas, clock, error, fills;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
    fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    manager.sounds.play = () => {};
    sprites.images = {};
    sprites.reset();
});

const update = (simTimeMs, ...states) => manager.handleGameStateUpdate({ simTimeMs, objectStates: statesById(...states) });
const draw = () => {
    canvas.ctx.drawn = [];
    fills = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
const timeBars = (drawn) => drawn
    .filter(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.GIANT_COLOR)
    .map(({ args }) => args.slice(0, 3));
// The legs, the tinted body and the body, as [left, top, width, height]
const figures = (drawn) => drawn
    .filter(({ name, args }) => name === 'drawImage' && (args[0] === SHEETS.player || args[0].width === FRAMES.bodyTint.w))
    .map(({ args }) => args.slice(-4));
const isCircle = (x, y, radius) => ({ name, args }) => name === 'arc'
    && args[0] === x && args[1] === y && args[2] === radius && args[4] === Math.PI * 2;

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a giant item is drawn ${name} sprites`, () => {
        sprites.images = images;
        update(SIM_MS, { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'giant' });

        const { x, y, w, h } = FRAMES.giant;
        const frames = draw().filter(({ name, args }) => name === 'drawImage' && args[0] === SHEETS.items);
        if (images === SHEETS) {
            assert.deepEqual(frames.map(({ args }) => args.slice(1, 5)), [[x, y, w, h]]);
            assert.equal(frames[0].x + w, 300, 'centred on the item');
            assert.ok(Math.abs(frames[0].y + h - 200) <= Constants.ITEM_BOB_PX, 'and bobbing around its place');
        } else {
            assert.deepEqual(frames, []);
            assert.deepEqual(fills, [Constants.GIANT_PLAIN_STEM_COLOR, Constants.GIANT_COLOR], 'the stem and the cap');
        }
        assert.equal(error.mock.callCount(), 0);
    });

    test(`a giant is drawn twice as big ${name} sprites, and only the holder sees the time left`, () => {
        sprites.images = images;
        const fx = { giant: SIM_MS + 8000 };
        // Its feet are where those of a normal player at y = 100 are
        const giant = { y: 80, rad: 40, fx };
        const small = [[80, 80, 40, 40], [80, 80, 40, 40], [80, 80, 40, 40]];
        const big = (x) => [[x - 40, 40, 80, 80], [x - 40, 40, 80, 80], [x - 40, 40, 80, 80]];

        update(SIM_MS, playerState('me'), playerState('other', { x: 500, ...giant }));
        let drawn = draw();
        if (images === SHEETS) {
            assert.deepEqual(figures(drawn), [...small, ...big(500)]);
        } else {
            assert.equal(drawn.filter(isCircle(100, 100, 20)).length, 1);
            assert.equal(drawn.filter(isCircle(500, 80, 40)).length, 1);
        }
        assert.deepEqual(timeBars(drawn), []);

        update(SIM_MS, playerState('me', giant), playerState('other', { x: 500 }));
        drawn = draw();
        if (images === SHEETS) assert.deepEqual(figures(drawn).slice(0, 3), big(100));
        else assert.equal(drawn.filter(isCircle(100, 80, 40)).length, 1);
        const left = 100 - Constants.EFFECT_BAR_WIDTH_PX / 2;
        const top = 120 + Constants.EFFECT_BAR_OFFSET_PX;
        assert.deepEqual(timeBars(drawn), [[left, top, Constants.EFFECT_BAR_WIDTH_PX]], 'a full bar below its feet');
        clock.now += 4000;
        assert.deepEqual(timeBars(draw()), [[left, top, Constants.EFFECT_BAR_WIDTH_PX / 2]], 'of 8 s');

        update(SIM_MS + 8000, playerState('me'), playerState('other', { x: 500 }));
        drawn = draw();
        if (images === SHEETS) assert.deepEqual(figures(drawn).slice(0, 3), small);
        assert.deepEqual(timeBars(drawn), []);
        assert.equal(error.mock.callCount(), 0);
    });
}

test('the aim line and the bow of a giant grow with it', () => {
    sprites.images = SHEETS;
    const parts = (rad) => {
        update(SIM_MS, playerState('me', { rad, dir: 0 }));
        const drawn = draw();
        const firstDot = drawn.find(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.AIM_LINE_COLOR);
        const bow = drawn.find(({ name, args }) => name === 'drawImage' && args[0] === SHEETS.items && args[1] === FRAMES.bow0.x && args[2] === FRAMES.bow0.y);
        return { dot: firstDot.args[0], bow: Math.hypot(bow.x - 100, bow.y - 100) };
    };
    const normal = parts(20);
    const giant = parts(40);
    assert.equal(normal.dot, Constants.AIM_LINE_START_PX);
    assert.equal(giant.dot, Constants.AIM_LINE_START_PX + 20);
    assert.ok(normal.bow > 0);
    assert.ok(Math.abs(giant.bow - normal.bow * 2) < 1e-9);
});
