import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'ghost' };

let manager, canvas, clock;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas();
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    manager.sounds.play = () => {};
    sprites.images = {};
    sprites.reset();
});

const update = (...states) => manager.handleGameStateUpdate({ objectStates: statesById(...states) });
const draw = () => manager.render(canvas.ctx, clock.now);

test('the ghost item, its holder and its arrow are drawn with sprites, the arrow half transparent', (t) => {
    sprites.images = { items: { width: 64, height: 64 }, player: { width: 100, height: 40 } };
    let drawn = [];
    t.mock.method(canvas.ctx, 'drawImage', (image, x, y) => {
        if (image === sprites.images.items) drawn.push({ x, y, alpha: canvas.ctx.globalAlpha });
    });
    const framesDrawn = (frame) => {
        drawn = [];
        draw();
        return drawn.filter(({ x, y }) => x === FRAMES[frame].x && y === FRAMES[frame].y);
    };

    update(playerState('me', { x: 100, ac: 2, itm: 'ghost' }), item, arrowState('a', { kind: 'ghost' }));
    for (const frame of ['ghost', 'ghostIcon', 'ghostArrow']) assert.equal(framesDrawn(frame).length, 1, frame);
    assert.equal(framesDrawn('ghostArrow')[0].alpha, Constants.GHOST_ARROW_ALPHA);
    assert.equal(FRAMES.ghostArrow.w, FRAMES.arrow.w, 'as long as the hitbox');

    // Solid again, it is an ordinary arrow, opaque
    update(arrowState('a', { kind: '' }));
    assert.equal(framesDrawn('ghostArrow').length, 0);
    assert.deepEqual(framesDrawn('arrow').map(({ alpha }) => alpha), [1]);
});

test('the ghost item, its holder and its arrow are drawn without sprites, the arrow half transparent', (t) => {
    let fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push({ colour: canvas.ctx.fillStyle, alpha: canvas.ctx.globalAlpha }));
    const ghostFills = () => {
        fills = [];
        draw();
        return fills.filter(({ colour }) => colour === Constants.GHOST_PLAIN_COLOR);
    };

    update(playerState('me', { x: 100, ac: 2 }), item);
    assert.equal(ghostFills().length, 1, 'the item');
    update(playerState('me', { x: 100, ac: 2, itm: 'ghost' }));
    assert.equal(ghostFills().length, 2, 'and its holder');
    update(arrowState('a', { kind: 'ghost' }));
    const withArrow = ghostFills();
    assert.equal(withArrow.length, 3, 'and its arrow');
    assert.equal(withArrow.filter(({ alpha }) => alpha === Constants.GHOST_ARROW_ALPHA).length, 1, 'the arrow');

    fills = [];
    update(arrowState('a', { kind: '' }));
    draw();
    assert.ok(fills.some(({ colour, alpha }) => colour === '#000000' && alpha === 1), 'an opaque ordinary arrow');
});
