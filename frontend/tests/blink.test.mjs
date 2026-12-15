import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'blink' };
const loaded = { items: { width: 64, height: 80 }, player: { width: 100, height: 40 } };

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

test('the blink item, its holder and its arrow are drawn with sprites', () => {
    sprites.images = loaded;
    const framesDrawn = (frame) => draw().filter(({ name, args }) => name === 'drawImage'
        && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y).length;

    update(playerState('me', { x: 100, ac: 2, itm: 'blink' }), item, arrowState('a', { kind: 'blink' }));
    for (const frame of ['blink', 'blinkIcon', 'blinkArrow']) assert.equal(framesDrawn(frame), 1, frame);
    assert.equal(FRAMES.blinkArrow.w, FRAMES.arrow.w, 'as long as the hitbox');

    // Once it has moved its shooter it is an ordinary arrow
    update(arrowState('a', { kind: '', ag: true }));
    assert.equal(framesDrawn('blinkArrow'), 0);
    assert.equal(framesDrawn('arrow'), 1);
    assert.equal(error.mock.callCount(), 0);
});

test('the blink item, its holder and its arrow are drawn without sprites', (t) => {
    let fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    const sparksDrawn = () => {
        fills = [];
        draw();
        return fills.filter(colour => colour === Constants.BLINK_COLOR).length;
    };

    update(playerState('me', { x: 100, ac: 2 }), item);
    assert.equal(sparksDrawn(), 1, 'the item');
    update(playerState('me', { x: 100, ac: 2, itm: 'blink' }));
    assert.equal(sparksDrawn(), 2, 'and its holder');
    update(arrowState('a', { kind: 'blink' }));
    assert.equal(sparksDrawn(), 3, 'and its arrow');
    assert.equal(error.mock.callCount(), 0);
});

test('a blink shows a puff at both places, and draws the shooter there at once', () => {
    for (const images of [{}, loaded]) {
        manager.reset();
        sprites.images = images;
        clock.now = 10_000;
        update(playerState('me', { x: 100 }));
        draw();
        manager.handleGameStateUpdate({
            objectStates: statesById(playerState('me', { x: 500 })),
            events: [{ type: 'blink', data: { x1: 100, y1: 350, x2: 500, y2: 350 } }],
        });
        // The clouds of the puff at x: their arcs, each as far from the place as the others
        const cloudsAt = (ms, x) => draw(ms)
            .filter(({ name, args }) => name === 'arc' && Math.abs(args[0] - x) <= Constants.BLINK_PUFF_SPREAD_PX
                && Math.abs(args[1] - 350) <= Constants.BLINK_PUFF_SPREAD_PX
                && args[2] <= Constants.BLINK_PUFF_CLOUD_RADIUS_PX
                && args[2] >= Constants.BLINK_PUFF_CLOUD_RADIUS_PX / 2)
            .map(({ args }) => Math.hypot(args[0] - x, args[1] - 350));
        for (const x of [100, 500]) {
            const start = cloudsAt(0, x);
            const later = cloudsAt(200, x);
            assert.equal(start.length, Constants.BLINK_PUFF_CLOUDS);
            assert.equal(later.length, Constants.BLINK_PUFF_CLOUDS);
            assert.ok(later[0] > start[0], 'the clouds drift out');
        }
        assert.equal(manager.gameObjects.me.interpPosition(clock.now).predictedX, 500);

        draw(Constants.BLINK_PUFF_TIME_SEC * 1000);
        assert.equal(manager.animationManager.animations.size, 0, 'it is gone after its time');
    }
    assert.equal(error.mock.callCount(), 0);
});
