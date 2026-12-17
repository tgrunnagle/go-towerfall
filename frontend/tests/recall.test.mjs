import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 103 }, player: { width: 100, height: 40 } };
const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'recall' };
const recallArrow = (state) => arrowState('a', { x: 600, y: 400, kind: 'recall', ...state });

let manager, canvas, clock, fills;

beforeEach((t) => {
    clock = fakeClock(t);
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

const update = (...states) => manager.handleGameStateUpdate({ objectStates: statesById(...states) });
const draw = () => {
    canvas.ctx.drawn = [];
    fills = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};
// How often a frame of the items sheet was drawn
const framesDrawn = (drawn, frame) => drawn.filter(({ name, args }) => name === 'drawImage'
    && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y).length;
const recallFills = () => fills.filter(colour => colour === Constants.RECALL_COLOR).length;
// How often the mark was drawn at the place of the arrow
const marks = (drawn) => drawn.filter(({ name, args, x, y }) => (sprites.images.items
    ? name === 'drawImage' && args[1] === FRAMES.recallMark.x && args[2] === FRAMES.recallMark.y
        && x + args[7] / 2 === 600 && y + args[8] / 2 === 400
    : name === 'arc' && args[0] === 600 && args[1] === 400)).length;

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a recall arrow is drawn ${name} sprites, as an item and in effect`, () => {
        const hasSprites = images === SHEETS;
        sprites.images = images;

        update(playerState('me', { x: 100, ac: 2 }), item);
        let drawn = draw();
        if (hasSprites) assert.equal(framesDrawn(drawn, 'recall'), 1, 'the item');
        else assert.equal(recallFills(), 1, 'the item');
        assert.ok(!fills.includes(Constants.UNKNOWN_ITEM_COLOR), 'a known kind');

        update(playerState('me', { x: 100, ac: 2, itm: 'recall' }));
        drawn = draw();
        if (hasSprites) assert.equal(framesDrawn(drawn, 'recallIcon'), 1, 'its holder');
        else assert.equal(recallFills(), 2, 'and its holder');

        update(recallArrow());
        drawn = draw();
        if (hasSprites) {
            assert.equal(framesDrawn(drawn, 'recallArrow'), 1, 'the arrow');
            assert.equal(FRAMES.recallArrow.w, FRAMES.arrow.w, 'as long as the hitbox');
        } else {
            assert.equal(recallFills(), 3, 'and its arrow');
        }
        assert.equal(marks(drawn), 0, 'no mark in flight');

        // Landed, it waits to fly back
        update(recallArrow({ ag: true, dx: 0, dy: 0, dir: undefined }));
        drawn = draw();
        assert.equal(marks(drawn), 1, 'a mark while nobody can pick it up');
        if (hasSprites) assert.equal(framesDrawn(drawn, 'recallArrow'), 1);

        // On its way back it looks as on its way out, turned to where it flies now
        update(recallArrow({ ag: false, dx: -500, dy: 0, dir: Math.PI }));
        drawn = draw();
        assert.equal(marks(drawn), 0, 'no mark on its way back');
        if (hasSprites) assert.equal(framesDrawn(drawn, 'recallArrow'), 1);
        else assert.equal(recallFills(), 3);
        assert.equal(manager.gameObjects.a.flightDir, Math.PI);

        // Its return over, it is an ordinary arrow, in flight and landed
        for (const ag of [false, true]) {
            update(recallArrow({ kind: '', ag }));
            drawn = draw();
            assert.equal(marks(drawn), 0);
            if (hasSprites) {
                assert.equal(framesDrawn(drawn, 'recallArrow'), 0);
                assert.equal(framesDrawn(drawn, 'arrow'), 1);
            } else {
                assert.equal(recallFills(), 2, 'only the item and its holder');
            }
        }
    });
}
