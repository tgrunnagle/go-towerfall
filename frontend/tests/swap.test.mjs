import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const itemState = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'swap' };
const me = playerState('me', { x: 100, ac: 2 });

let manager, canvas, clock, error;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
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
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
const framesDrawn = (frame) => draw().filter(({ name, args }) => name === 'drawImage'
    && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y);

test('the swap item and its arrow are drawn with sprites', () => {
    sprites.images = { items: { width: 64, height: 48 }, player: { width: 100, height: 40 } };
    update(me, itemState, arrowState('arrow', { kind: 'swap' }));
    const [item, ...others] = framesDrawn('swap');
    assert.equal(others.length, 0);
    assert.equal(item.x, 300 - 12, 'centred on the item');
    assert.ok(Math.abs(item.y + 13 - 200) <= Constants.ITEM_BOB_PX, 'centred on the item, but for the bob');
    assert.equal(framesDrawn('swapArrow').length, 1);
    assert.equal(framesDrawn('specialArrow').length, 0, 'not like a bomb arrow');
    assert.equal(FRAMES.swapArrow.w, FRAMES.arrow.w, 'as long as the hitbox');
    assert.equal(framesDrawn('swapIcon').length, 0, 'nobody holds one');

    update({ ...me, itm: 'swap' });
    assert.equal(framesDrawn('swapIcon').length, 1);

    // Once it has landed it is an ordinary arrow
    update(arrowState('arrow', { kind: '', ag: true }));
    assert.equal(framesDrawn('swapArrow').length, 0);
    assert.equal(framesDrawn('arrow').length, 1);
    assert.equal(error.mock.callCount(), 0);
});

test('the swap item and its arrow are drawn without sprites', (t) => {
    const fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    const swapFills = (...states) => {
        manager.reset();
        manager.setCurrentPlayerObjectId('me');
        update(...states);
        fills.length = 0;
        draw();
        return fills.filter(color => [Constants.SWAP_COLOR, Constants.SWAP_BACK_COLOR].includes(color));
    };
    const both = [Constants.SWAP_COLOR, Constants.SWAP_BACK_COLOR];
    assert.deepEqual(swapFills(me), []);
    assert.deepEqual(swapFills(me, itemState), both, 'the item');
    assert.deepEqual(swapFills({ ...me, itm: 'swap' }), both, 'the icon of its holder');
    assert.deepEqual(swapFills(me, arrowState('arrow', { kind: 'swap' })), [Constants.SWAP_COLOR], 'the arrow');
    assert.equal(error.mock.callCount(), 0);
});

test('a swap closes a ring around both places, and draws the players there at once', () => {
    for (const images of [{}, { items: { width: 64, height: 48 }, player: { width: 100, height: 40 } }]) {
        manager.reset();
        sprites.images = images;
        clock.now = 10_000;
        update(me, playerState('other', { x: 500 }));
        draw();
        manager.handleGameStateUpdate({
            objectStates: statesById({ ...me, x: 500 }, playerState('other', { x: 100 })),
            events: [{ type: 'swap', data: { x1: 100, y1: 350, x2: 500, y2: 350 } }],
        });
        const ringsAt = (ms, x) => draw(ms).filter(({ name, args }) => name === 'arc' && args[0] === x && args[1] === 350
            && args[2] > Constants.SWAP_RING_MIN_RADIUS_PX + 5).map(({ args }) => args[2]);
        for (const x of [100, 500]) {
            const [start] = ringsAt(0, x);
            const [later] = ringsAt(200, x);
            assert.equal(start, Constants.SWAP_RING_MAX_RADIUS_PX);
            assert.ok(later < start, 'it closes in');
        }
        assert.equal(manager.gameObjects.me.interpPosition(clock.now).predictedX, 500);
        assert.equal(manager.gameObjects.other.interpPosition(clock.now).predictedX, 100);

        draw(Constants.SWAP_RING_TIME_SEC * 1000);
        assert.equal(manager.animationManager.animations.size, 0, 'it is gone after its time');
    }
    assert.equal(error.mock.callCount(), 0);
});
