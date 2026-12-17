import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 48 }, player: { width: 100, height: 40 } };
const mineItem = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'mine' };
const mineArrow = (state) => arrowState('mine', { x: 600, y: 400, dx: 0, dy: 0, kind: 'mine', arm: false, ...state });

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
    sprites.images = {};
    sprites.reset();
});

const update = (...states) => manager.handleGameStateUpdate({ objectStates: statesById(...states) });
const draw = (ms = 0) => {
    clock.now = 10_000 + ms;
    canvas.ctx.drawn = [];
    fills.length = 0;
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
// How often a frame of the items sheet was drawn
const framesDrawn = (drawn, frame) => drawn.filter(({ name, args }) => name === 'drawImage'
    && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y).length;
// The colours of the mine's light over half a second, at each 10 ms
const lights = () => Array.from({ length: 50 }, (_, i) => {
    const drawn = draw(i * 10);
    if (sprites.images.items) {
        const frames = drawn.filter(({ name, args }) => name === 'drawImage' && args[2] === FRAMES.mineLight.y
            && [FRAMES.mineLight.x, FRAMES.mineLightOff.x].includes(args[1]));
        assert.ok(frames.length <= 1, 'one light at most');
        const [frame] = frames;
        if (!frame) return undefined;
        assert.deepEqual([frame.x + frame.args[7] / 2, frame.y + frame.args[8] / 2], [600, 400], 'at the mine');
        return frame.args[1] === FRAMES.mineLight.x ? Constants.MINE_LIGHT_COLOR : Constants.MINE_LIGHT_OFF_COLOR;
    }
    const colours = fills.filter(colour => [Constants.MINE_LIGHT_COLOR, Constants.MINE_LIGHT_OFF_COLOR].includes(colour));
    assert.ok(colours.length <= 1, 'one light at most');
    if (colours.length) {
        assert.ok(drawn.some(({ name, args }) => name === 'arc' && args[0] === 600 && args[1] === 400), 'at the mine');
    }
    return colours[0];
});

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a mine is drawn ${name} sprites`, () => {
        sprites.images = images;
        update(playerState('me', { ac: 2 }), playerState('holder', { x: 500, ac: 0 }), mineItem);
        let drawn = draw();
        if (images === SHEETS) {
            assert.equal(framesDrawn(drawn, 'mine'), 1, 'the item');
            assert.equal(framesDrawn(drawn, 'mineIcon'), 0);
        } else {
            assert.equal(fills.filter(colour => colour === Constants.MINE_PLAIN_COLOR).length, 1, 'the item');
        }
        assert.ok(!fills.includes(Constants.UNKNOWN_ITEM_COLOR), 'a known kind');

        update(playerState('holder', { x: 500, ac: 0, itm: 'mine' }));
        drawn = draw();
        if (images === SHEETS) {
            assert.equal(framesDrawn(drawn, 'mineIcon'), 1, 'the icon');
        } else {
            assert.equal(fills.filter(colour => colour === Constants.MINE_PLAIN_COLOR).length, 2, 'the item and the icon');
        }

        update(mineArrow());
        drawn = draw();
        if (images === SHEETS) {
            assert.equal(framesDrawn(drawn, 'specialArrow'), 1, 'the arrow');
        } else {
            assert.ok(fills.includes(Constants.SPECIAL_ARROW_PLAIN_COLOR), 'the arrow');
        }
        assert.deepEqual(new Set(lights()), new Set([undefined]), 'no light in flight');

        update(mineArrow({ ag: true }));
        assert.deepEqual(new Set(lights()), new Set([Constants.MINE_LIGHT_COLOR]), 'steady until it is armed');

        update(mineArrow({ ag: true, arm: true }));
        const blinking = lights();
        assert.equal(blinking.filter(colour => colour === Constants.MINE_LIGHT_COLOR).length, 25, 'half of the time on');
        assert.equal(blinking.filter(colour => colour === Constants.MINE_LIGHT_OFF_COLOR).length, 25, 'and half of it off');

        // It explodes or expires, and lies there as an ordinary arrow
        update(mineArrow({ ag: true, kind: '' }));
        assert.deepEqual(new Set(lights()), new Set([undefined]));
        if (images === SHEETS) assert.equal(framesDrawn(draw(), 'arrow'), 1);
        assert.equal(error.mock.callCount(), 0);
    });
}
