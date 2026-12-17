import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 92 }, player: { width: 100, height: 40 } };
const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'blackhole' };
const holeArrow = (state) => arrowState('hole', { x: 600, y: 400, dx: 0, dy: 0, kind: 'blackhole', rch: 0, ...state });

let manager, canvas, clock, fills, strokes;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas();
    fills = [];
    strokes = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    t.mock.method(canvas.ctx, 'stroke', () => strokes.push(canvas.ctx.strokeStyle));
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    manager.sounds.play = () => {};
    sprites.images = {};
    sprites.reset();
});

const update = (...states) => manager.handleGameStateUpdate({ objectStates: statesById(...states) });
const draw = (ms = 0) => {
    clock.now = 10_000 + ms;
    canvas.ctx.drawn = [];
    fills.length = 0;
    strokes.length = 0;
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
// How often a frame of the items sheet was drawn
const framesDrawn = (drawn, frame) => drawn.filter(({ name, args }) => name === 'drawImage'
    && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y).length;
// The core of an open hole, in any of its four turns
const CORE_FRAMES = [0, 1, 2, 3].map(i => FRAMES[`blackHoleCore${i}`]);
const cores = (drawn) => drawn.filter(({ name, args }) => name === 'drawImage'
    && args[0] === sprites.images.items && CORE_FRAMES.some(({ x, y }) => args[1] === x && args[2] === y));
// The radii of the circles drawn around the hole's place
const ringsAtHole = (drawn) => drawn
    .filter(({ name, args }) => name === 'arc' && args[0] === 600 && args[1] === 400)
    .map(({ args }) => args[2]);

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a black hole is drawn ${name} sprites, as an item and in effect`, () => {
        sprites.images = images;
        update(playerState('me', { ac: 2 }), playerState('holder', { x: 500, ac: 0 }), item);
        let drawn = draw();
        if (images === SHEETS) {
            assert.equal(framesDrawn(drawn, 'blackHole'), 1, 'the item');
            assert.equal(framesDrawn(drawn, 'blackHoleIcon'), 0);
        } else {
            assert.equal(fills.filter(colour => colour === Constants.BLACK_HOLE_CORE_COLOR).length, 1, 'the item');
            assert.equal(strokes.filter(colour => colour === Constants.BLACK_HOLE_PLAIN_COLOR).length, 1, 'the item');
        }
        assert.ok(!fills.includes(Constants.UNKNOWN_ITEM_COLOR), 'a known kind');

        update(playerState('holder', { x: 500, ac: 0, itm: 'blackhole' }));
        drawn = draw();
        if (images === SHEETS) {
            assert.equal(framesDrawn(drawn, 'blackHoleIcon'), 1, 'the icon');
        } else {
            assert.equal(fills.filter(colour => colour === Constants.BLACK_HOLE_CORE_COLOR).length, 2, 'the item and the icon');
        }

        update(holeArrow());
        drawn = draw();
        if (images === SHEETS) {
            assert.equal(framesDrawn(drawn, 'blackHoleArrow'), 1, 'the arrow');
            assert.equal(FRAMES.blackHoleArrow.w, FRAMES.arrow.w, 'as long as the hitbox');
        } else {
            assert.ok(fills.includes(Constants.BLACK_HOLE_PLAIN_COLOR), 'the arrow');
        }
        assert.deepEqual(ringsAtHole(drawn), [], 'no hole in flight');

        // Landed, before the server opened it
        update(holeArrow({ ag: true }));
        assert.deepEqual(ringsAtHole(draw()), [], 'no hole before the server opens it');

        update(holeArrow({ ag: true, rch: 200 }));
        drawn = draw();
        const rings = ringsAtHole(drawn);
        assert.ok(rings.includes(200), `the reach the server sent, exactly: ${rings}`);
        assert.ok(fills.includes(Constants.BLACK_HOLE_REACH_FILL_COLOR), 'the reach is shaded');
        assert.ok(strokes.includes(Constants.BLACK_HOLE_REACH_COLOR), 'and has a ring');
        if (images === SHEETS) {
            assert.equal(cores(drawn).length, 1, 'the core');
            const [{ x, y, args }] = cores(drawn);
            assert.deepEqual([x + args[7] / 2, y + args[8] / 2], [600, 400], 'at the hole');
        } else {
            assert.ok(rings.includes(Constants.BLACK_HOLE_CORE_RADIUS_PX), 'the core');
            assert.ok(fills.includes(Constants.BLACK_HOLE_CORE_COLOR), 'the core');
        }

        // The swirl turns
        const swirl = (ms) => {
            const shown = draw(ms);
            return images === SHEETS ? cores(shown).map(({ args }) => args[1])
                : shown.filter(({ name, args }) => name === 'arc' && args[2] === Constants.BLACK_HOLE_CORE_RADIUS_PX).map(({ args }) => args[3]);
        };
        assert.notDeepEqual(swirl(0), swirl(200));

        // Another reach is drawn as sent
        update(holeArrow({ ag: true, rch: 150 }));
        assert.ok(ringsAtHole(draw()).includes(150));

        // Closed, it lies there as an ordinary arrow
        update(holeArrow({ ag: true, kind: '', rch: 0 }));
        drawn = draw();
        assert.deepEqual(ringsAtHole(drawn), []);
        if (images === SHEETS) assert.equal(framesDrawn(drawn, 'arrow'), 1);
    });
}
