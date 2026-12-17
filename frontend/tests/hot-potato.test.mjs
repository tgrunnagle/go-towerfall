import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 128 }, player: { width: 100, height: 40 } };
// The server's sim clock is apart from the page's
const SIM_MS = 1_700_000_000_000;
const FUSE_MS = 6000;
const fx = { hotpotato: SIM_MS + FUSE_MS };

let manager, canvas, clock, error, sounds;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    sounds = [];
    manager.sounds.play = (name, isOwn) => sounds.push([name, isOwn]);
    sprites.images = {};
    sprites.reset();
});

const update = (simTimeMs, ...states) => manager.handleGameStateUpdate({ simTimeMs, objectStates: statesById(...states) });
const draw = () => {
    canvas.ctx.drawn = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
// The dynamite that holders have in their hands, as the x of its middle and its width, and
// how wide the glows around their holders are
const dynamite = (drawn) => drawn.flatMap(({ name, args, x, fillStyle }) => {
    const { x: frameX, y: frameY } = FRAMES.dynamite;
    if (name === 'drawImage' && args[0] === SHEETS.items && args[1] === frameX && args[2] === frameY) {
        return [{ x: x + args[7] / 2, width: args[7] }];
    }
    const isPlain = name === 'fillRect' && fillStyle === Constants.HOT_POTATO_STICK_COLOR;
    return isPlain ? [{ x: x + args[2] / 2, width: args[2] }] : [];
});
const potatoes = (drawn) => dynamite(drawn).map(({ x }) => x);
const glows = (drawn) => drawn
    .filter(({ name, args }) => name === 'arc' && args[2] === 20 + Constants.HOT_POTATO_GLOW_OFFSET_PX)
    .map(({ x }) => x);
const timeBars = (drawn) => drawn
    .filter(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.HOT_POTATO_GLOW_COLOR)
    .map(({ args }) => args[2]);

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a hot potato item is drawn as a present ${name} sprites`, () => {
        sprites.images = images;
        update(SIM_MS, { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'hotpotato' });

        const drawn = draw();
        const { x, y, w, h } = FRAMES.present;
        const frames = drawn.filter(({ name, args }) => name === 'drawImage' && args[0] === SHEETS.items);
        const plain = drawn.filter(({ name, fillStyle }) => name === 'fillRect'
            && [Constants.HOT_POTATO_PRESENT_COLOR, Constants.HOT_POTATO_RIBBON_COLOR].includes(fillStyle));
        if (images === SHEETS) {
            assert.deepEqual(frames.map(({ args }) => args.slice(1, 5)), [[x, y, w, h]]);
            assert.equal(frames[0].x + w, 300, 'centred on the item');
            assert.ok(Math.abs(frames[0].y + h - 200) <= Constants.ITEM_BOB_PX, 'and bobbing around its place');
            assert.equal(plain.length, 0);
        } else {
            assert.deepEqual(frames, []);
            assert.equal(plain.length, 2, 'the box and its ribbon');
        }
        assert.equal(error.mock.callCount(), 0);
    });

    test(`everyone sees who holds a hot potato, and only the holder the time left, ${name} sprites`, () => {
        sprites.images = images;
        update(SIM_MS, playerState('me', { fx: {} }), playerState('other', { x: 500, rad: 20, fx }));
        let drawn = draw();
        assert.deepEqual([potatoes(drawn), glows(drawn), timeBars(drawn)], [[500], [500], []]);

        // It is passed on half way through
        clock.now += FUSE_MS / 2;
        update(SIM_MS + FUSE_MS / 2, playerState('me', { fx }), playerState('other', { x: 500, fx: {} }));
        drawn = draw();
        assert.deepEqual([potatoes(drawn), glows(drawn), timeBars(drawn)], [[100], [100], [Constants.EFFECT_BAR_WIDTH_PX / 2]]);

        update(SIM_MS + FUSE_MS, playerState('me', { fx: {} }));
        drawn = draw();
        assert.deepEqual([potatoes(drawn), glows(drawn), timeBars(drawn)], [[], [], []]);
        assert.equal(error.mock.callCount(), 0);
    });
}

for (const [name, images, width] of [['with', SHEETS, 26], ['without', {}, Constants.HOT_POTATO_RADIUS_PX * 2]]) {
    test(`on a giant the potato is twice as big, and the glow is around all of it, ${name} sprites`, () => {
        sprites.images = images;
        const sizes = (rad) => {
            update(SIM_MS, playerState('me', { rad, fx }));
            const drawn = draw();
            return {
                widths: dynamite(drawn).map((potato) => potato.width),
                glows: drawn.some(({ name, args }) => name === 'arc' && args[2] === rad + Constants.HOT_POTATO_GLOW_OFFSET_PX),
            };
        };
        assert.deepEqual(sizes(20), { widths: [width], glows: true });
        assert.deepEqual(sizes(40), { widths: [width * 2], glows: true });
    });
}

test('the fuse ticks faster towards the end, for whoever holds the potato', () => {
    update(SIM_MS, playerState('me', { fx: {} }), playerState('other', { fx }));
    const ticksIn = (ms) => {
        const before = sounds.length;
        for (const end = clock.now + ms; clock.now < end; clock.now += 10) draw();
        assert.ok(sounds.every(([name, isOwn]) => name === 'fuseTick' && !isOwn));
        return sounds.length - before;
    };
    const perSecond = Array.from({ length: FUSE_MS / 1000 }, () => ticksIn(1000));
    assert.ok(perSecond[0] >= 2 && perSecond[0] <= 3, `${perSecond[0]} ticks in the first second`);
    assert.ok(perSecond[5] >= 9 && perSecond[5] <= 10, `${perSecond[5]} ticks in the last second`);
    perSecond.slice(1).forEach((ticks, i) => assert.ok(ticks >= perSecond[i], `ticks per second ${perSecond}`));
    // The time is up on the page before the update that says what came of it
    assert.equal(ticksIn(500), 0);
});

test('a potato that is passed on ticks at once at the one who gets it, and no tick sounds twice', () => {
    update(SIM_MS, playerState('me', { fx }), playerState('other', { fx: {} }));
    draw();
    draw();
    assert.deepEqual(sounds, [['fuseTick', true]]);

    update(SIM_MS + 10, playerState('me', { fx: {} }), playerState('other', { fx }));
    draw();
    assert.deepEqual(sounds, [['fuseTick', true], ['fuseTick', false]]);

    // The second tick, and then an update that sets the time back to just before it
    clock.now += 500;
    draw();
    assert.equal(sounds.length, 3);
    update(SIM_MS + 350, playerState('other', { fx }));
    draw();
    assert.equal(sounds.length, 3);
});

test('the fuse is heard from a holder that a cloak hides', () => {
    update(SIM_MS, playerState('other', { clk: true, llut: 'now', fx: { ...fx, cloak: SIM_MS + FUSE_MS } }));
    assert.deepEqual(potatoes(draw()), []);
    assert.deepEqual(sounds, [['fuseTick', false]]);
});
