import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 92 }, player: { width: 100, height: 40 } };
// The server's sim clock is apart from the page's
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
    fills.length = 0;
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
const wingsDrawn = () => (sprites.images.items
    ? canvas.ctx.drawn.filter(({ name, args }) => name === 'drawImage'
        && args[1] === FRAMES.bootWing.x && args[2] === FRAMES.bootWing.y)
    : fills.filter(colour => colour === Constants.BOOTS_WING_COLOR)).length;
// The bars with the time left, as [left, top, width]
const timeBars = (drawn) => drawn
    .filter(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.BOOTS_TIME_COLOR)
    .map(({ args }) => args.slice(0, 3));

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a boots item is drawn ${name} sprites`, () => {
        sprites.images = images;
        update(SIM_MS, { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'boots' });

        const { x, y, w, h } = FRAMES.boots;
        const frames = draw().filter(({ name, args }) => name === 'drawImage' && args[0] === SHEETS.items);
        if (images === SHEETS) {
            assert.deepEqual(frames.map(({ args }) => args.slice(1, 5)), [[x, y, w, h]]);
            assert.equal(frames[0].x + w, 300, 'centred on the item');
            assert.ok(Math.abs(frames[0].y + h - 200) <= Constants.ITEM_BOB_PX, 'and bobbing around its place');
        } else {
            assert.deepEqual(frames, []);
            assert.equal(fills.filter(colour => colour === Constants.BOOTS_PLAIN_COLOR).length, 1);
        }
        assert.ok(!fills.includes(Constants.UNKNOWN_ITEM_COLOR));
        assert.equal(error.mock.callCount(), 0);
    });

    test(`boots in effect are drawn on every player that wears them ${name} sprites, and only the holder sees the time left`, () => {
        sprites.images = images;
        const fx = { boots: SIM_MS + 8000 };
        update(SIM_MS, playerState('me', { fx: {} }), playerState('other', { x: 500, fx: {} }));
        assert.deepEqual(timeBars(draw()), []);
        assert.equal(wingsDrawn(), 0);

        update(SIM_MS, playerState('other', { x: 500, fx }));
        assert.deepEqual(timeBars(draw()), []);
        assert.equal(wingsDrawn(), 2, 'on the other player');

        update(SIM_MS, playerState('me', { fx }));
        const [[left, top, width], ...more] = timeBars(draw());
        assert.equal(wingsDrawn(), 4, 'on both');
        assert.deepEqual(more, []);
        assert.equal(left + width / 2, 100, 'centred under the player');
        assert.ok(top > 100 + 20, 'below its body');
        assert.equal(width, Constants.EFFECT_BAR_WIDTH_PX, 'a full bar');

        update(SIM_MS + 8000, playerState('me', { fx: {} }), playerState('other', { x: 500, fx: {} }));
        assert.deepEqual(timeBars(draw()), []);
        assert.equal(wingsDrawn(), 0);
        assert.equal(error.mock.callCount(), 0);
    });
}

test('the bar shows the time left of 8 s, by the sim clock of the last update', () => {
    const full = Constants.EFFECT_BAR_WIDTH_PX;
    const width = () => timeBars(draw())[0]?.[2];
    // Also in the first state seen, as after a reload of the page
    update(SIM_MS + 2000, playerState('me', { fx: { boots: SIM_MS + 8000 } }));
    assert.equal(width(), full * 6 / 8);
    clock.now += 2000;
    assert.equal(width(), full * 4 / 8, 'it shrinks between updates');
    update(SIM_MS + 5000, playerState('me', { fx: { boots: SIM_MS + 8000 } }));
    assert.equal(width(), full * 3 / 8);

    update(SIM_MS + 6000, playerState('me', { fx: { boots: SIM_MS + 14_000 } }));
    assert.equal(width(), full, 'a second one starts the time again');
    clock.now += 8000;
    assert.equal(width(), undefined, 'nothing is left');
});

test('a shield has no end, so no bar', () => {
    update(SIM_MS, playerState('me', { fx: { shield: 0, teapot: SIM_MS + 1000 } }));
    const bars = draw().filter(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.EFFECT_BAR_TRACK_COLOR);
    assert.deepEqual(bars, []);
});

test('a player with boots is committed after 3 air moves, and without after 2', () => {
    const isCommitted = (jc, fx) => {
        update(SIM_MS, playerState('me', { jc, fx }));
        return manager.gameObjects.me.isCommitted();
    };
    const boots = { boots: SIM_MS + 8000 };
    assert.deepEqual([1, 2, 3].map(jc => isCommitted(jc, boots)), [false, false, true]);
    for (const fx of [undefined, {}, { shield: 0 }]) {
        assert.deepEqual([1, 2, 3].map(jc => isCommitted(jc, fx)), [false, true, true]);
    }
});
