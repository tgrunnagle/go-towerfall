import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'split' };

// A split shot: only the middle arrow has the item's kind
const shot = [arrowState('a', { kind: 'split' }), arrowState('b', { kind: '' }), arrowState('c', { kind: '' })];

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
const draw = () => {
    canvas.ctx.drawn = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};

test('the split item, its holder and the arrows of its shot are drawn with sprites', () => {
    sprites.images = { items: { width: 64, height: 64 }, player: { width: 100, height: 40 } };
    const framesDrawn = (frame) => draw().filter(({ name, args }) => name === 'drawImage'
        && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y).length;

    update(playerState('me', { x: 100, ac: 2, itm: 'split' }), item, ...shot);
    for (const frame of ['split', 'splitIcon', 'splitArrow']) assert.equal(framesDrawn(frame), 1, frame);
    assert.equal(framesDrawn('arrow'), 2, 'the other two are ordinary arrows');
    assert.equal(FRAMES.splitArrow.w, FRAMES.arrow.w, 'as long as the hitbox');

    // Landed, the middle one is an ordinary arrow too
    update(arrowState('a', { kind: '', ag: true }));
    assert.equal(framesDrawn('splitArrow'), 0);
    assert.equal(framesDrawn('arrow'), 3);
});

test('the split item, its holder and its arrow are drawn without sprites', (t) => {
    let colours = [];
    t.mock.method(canvas.ctx, 'fill', () => colours.push(canvas.ctx.fillStyle));
    t.mock.method(canvas.ctx, 'stroke', () => colours.push(canvas.ctx.strokeStyle));
    const orange = () => {
        colours = [];
        draw();
        return colours.filter(colour => colour === Constants.SPLIT_PLAIN_COLOR).length;
    };

    update(playerState('me', { x: 100, ac: 2 }), item);
    assert.equal(orange(), 1, 'the item');
    update(playerState('me', { x: 100, ac: 2, itm: 'split' }));
    assert.equal(orange(), 2, 'and its holder');
    update(...shot);
    assert.equal(orange(), 3, 'and the middle arrow of its shot');
});
