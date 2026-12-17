import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const BUBBLE_RADIUS = 20 + Constants.SHIELD_BUBBLE_OFFSET_PX;
const sheets = { items: { width: 64, height: 48 }, player: { width: 100, height: 40 } };

let manager, canvas, clock, error, played, fills;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
    fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    played = [];
    manager.sounds.play = (name, isOwn) => played.push([name, isOwn]);
    sprites.images = {};
    sprites.reset();
});

const update = (...states) => manager.handleGameStateUpdate({ objectStates: statesById(...states) });
const pop = (objectID, x, y) => manager.handleGameStateUpdate({
    objectStates: {}, events: [{ type: 'shield_popped', data: { objectID, x, y } }],
});
const draw = (ms = 0) => {
    canvas.ctx.drawn = [];
    fills = [];
    manager.render(canvas.ctx, clock.now + ms);
    return canvas.ctx.drawn;
};
// The centre of every circle drawn with the radius
const circles = (drawn, radius) => drawn
    .filter(({ name, args }) => name === 'arc' && args[2] === radius)
    .map(({ args }) => args.slice(0, 2));

for (const images of [sheets, {}]) {
    const name = images === sheets ? 'with' : 'without';

    test(`a shield item is drawn ${name} sprites`, () => {
        sprites.images = images;
        update({ id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'shield' });

        const { x, y, w, h } = FRAMES.shield;
        const frames = draw().filter(({ name, args }) => name === 'drawImage' && args[0] === sheets.items);
        if (images === sheets) {
            assert.deepEqual(frames.map(({ args }) => args.slice(1, 5)), [[x, y, w, h]]);
            assert.equal(frames[0].x + w, 300, 'centred on the item');
            assert.ok(Math.abs(frames[0].y + h - 200) <= Constants.ITEM_BOB_PX, 'and bobbing around its place');
        } else {
            assert.deepEqual(frames, []);
            assert.equal(fills.filter(color => color === Constants.SHIELD_PLAIN_COLOR).length, 1);
        }
        assert.ok(!fills.includes(Constants.UNKNOWN_ITEM_COLOR));
        assert.equal(error.mock.callCount(), 0);
    });

    test(`a bubble is drawn around each holder of a shield ${name} sprites`, () => {
        sprites.images = images;
        const me = playerState('me', { x: 100, y: 100 });
        const other = playerState('other', { x: 500, y: 300 });
        for (const fx of [undefined, {}, { teapot: 0 }]) {
            update({ ...me, fx }, { ...other, fx });
            assert.deepEqual(circles(draw(), BUBBLE_RADIUS), []);
        }

        // 0 means that it has no end
        update({ ...me, fx: { shield: 0 } }, { ...other, fx: { shield: 0 } });
        const drawn = draw();
        assert.deepEqual(circles(drawn, BUBBLE_RADIUS), [[100, 100], [500, 300]]);
        const { x: frameX, y: frameY } = FRAMES.shieldBubble;
        const rims = drawn.filter(({ name, args }) => name === 'drawImage' && args[1] === frameX && args[2] === frameY)
            .map(({ x, y, args }) => [x + args[7] / 2, y + args[8] / 2]);
        assert.deepEqual(rims, images === sheets ? [[100, 100], [500, 300]] : [], 'the rim of the bubble');

        update({ ...me, fx: {} });
        assert.deepEqual(circles(draw(), BUBBLE_RADIUS), [[500, 300]]);
        assert.equal(error.mock.callCount(), 0);
    });
}

test('a pop bursts the bubble and sounds, for the holder and for others', () => {
    for (const id of ['me', 'other', 'unknown']) {
        played.length = 0;
        manager.reset();
        manager.setCurrentPlayerObjectId('me');
        // The state is sent with the event, and has no shield any more
        update(playerState('me', { fx: {} }), playerState('other', { fx: {} }));
        assert.deepEqual(played, []);
        pop(id, 330, 90);

        assert.deepEqual(played, [['shieldPop', id === 'me']]);
        const radii = [0, 100, 200, 299].map((ms) => {
            const rings = draw(ms).filter(({ name, args }) => name === 'arc' && args[0] === 330 && args[1] === 90);
            assert.equal(rings.length, 1, `drawn at ${ms} ms`);
            return rings[0].args[2];
        });
        assert.equal(radii[0], BUBBLE_RADIUS, 'it starts as the bubble');
        assert.ok(radii.every((r, i) => i === 0 || r > radii[i - 1]), `it grows: ${radii}`);
        draw(Constants.SHIELD_POP_TIME_SEC * 1000);
        assert.equal(manager.animationManager.animations.size, 0, 'and is gone then');
    }
    assert.equal(error.mock.callCount(), 0);
});

test('a shield that a reset or a new round takes away does not pop', () => {
    update(playerState('me', { fx: { shield: 0 } }));
    update(playerState('me', { fx: {} }));
    assert.deepEqual(played, []);
    assert.equal(manager.animationManager.animations.size, 0);
});
