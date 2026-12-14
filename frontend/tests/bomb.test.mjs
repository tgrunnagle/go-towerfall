import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const itemState = (state) => ({ id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'bomb', ...state });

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
// Where a frame of the items sheet was drawn, as [x, y] of its top left corner
const frameDrawn = (drawn, frame) => drawn
    .filter(({ name, args }) => name === 'drawImage' && args[0] === sprites.images.items
        && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y)
    .map(({ x, y }) => [x, y]);
// Every arc drawn, as [x, y, radius]
const arcs = (drawn) => drawn.filter(({ name }) => name === 'arc')
    .map(({ args }) => args.slice(0, 3));

test('items and bombs are drawn', async (t) => {
    const me = playerState('me', { x: 100, ac: 2 });
    const other = playerState('other', { x: 500, ac: 2 });

    await t.test('with sprites', () => {
        sprites.images = { items: { width: 64, height: 32 }, player: { width: 100, height: 40 } };
        update(me, other, itemState(), arrowState('plain'), arrowState('bomb', { kind: 'bomb' }));

        const ys = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200].map((ms) => {
            const positions = frameDrawn(draw(ms), 'bomb');
            assert.equal(positions.length, 1);
            const [[x, y]] = positions;
            assert.equal(x, 300 - 12, 'centred on the item');
            return y + 20; // the middle of its body
        });
        assert.ok(ys.every(y => Math.abs(y - 200) <= Constants.ITEM_BOB_PX), `bobs by a few pixels: ${ys}`);
        assert.ok(Math.max(...ys) - Math.min(...ys) > Constants.ITEM_BOB_PX, `bobs: ${ys}`);

        let drawn = draw();
        assert.equal(frameDrawn(drawn, 'bombIcon').length, 0, 'nobody holds one');
        assert.equal(frameDrawn(drawn, 'arrow').length, 1, 'the ordinary arrow');
        assert.equal(frameDrawn(drawn, 'specialArrow').length, 1, 'the bomb arrow');
        assert.equal(FRAMES.specialArrow.w, FRAMES.arrow.w, 'as long as the hitbox');

        // Holders, also one without an arrow; the viewer and another player alike
        update({ ...me, itm: 'bomb' }, { ...other, itm: 'bomb', ac: 0 });
        drawn = draw();
        const arrowIcons = frameDrawn(drawn, 'arrowIcon');
        const bombIcons = frameDrawn(drawn, 'bombIcon');
        assert.equal(arrowIcons.length, 2);
        assert.equal(bombIcons.length, 2);
        assert.deepEqual(bombIcons[0], [arrowIcons[1][0] + 12, arrowIcons[1][1]], 'beside the last arrow icon');
        assert.equal(bombIcons[1][0], 500 - FRAMES.bombIcon.w, 'centred without arrows');

        // It explodes and lies there as an ordinary arrow
        update({ ...arrowState('bomb', { kind: '', ag: true }) });
        drawn = draw();
        assert.equal(frameDrawn(drawn, 'arrow').length, 2);
        assert.equal(frameDrawn(drawn, 'specialArrow').length, 0);

        // The sprite stands for every kind, also one the client does not know
        update(arrowState('bomb', { kind: 'other' }));
        assert.equal(frameDrawn(draw(), 'specialArrow').length, 1);
    });

    await t.test('without sprites', () => {
        sprites.images = {};
        manager.reset();
        manager.setCurrentPlayerObjectId('me');
        update(me, other, itemState());
        assert.deepEqual(arcs(draw()).filter(([x]) => x === 300).map(([, , radius]) => radius), [12]);
        const before = arcs(draw()).length;

        update({ ...me, itm: 'bomb' }, { ...other, itm: 'bomb' });
        const withBombs = arcs(draw());
        assert.equal(withBombs.length, before + 2, 'one small bomb for each holder');
        assert.equal(withBombs.filter(([, , radius]) => radius === 4).length, 2);

        const fills = [];
        const fill = t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
        update(arrowState('bomb', { kind: 'bomb' }));
        draw();
        assert.ok(fills.includes(Constants.SPECIAL_ARROW_PLAIN_COLOR));
        fills.length = 0;
        update(arrowState('bomb', { kind: '' }));
        draw();
        assert.ok(!fills.includes(Constants.SPECIAL_ARROW_PLAIN_COLOR));
        fill.mock.restore();
    });
    assert.equal(error.mock.callCount(), 0);
});

test('an item of an unknown kind is drawn as a plain marker', async (t) => {
    const sheets = { items: { width: 64, height: 32 }, player: { width: 100, height: 40 } };
    // 'constructor' is a property of every object, so a careless lookup would find it
    for (const kind of ['other', 'constructor']) {
        for (const images of [sheets, {}]) {
            await t.test(`${kind}, ${images === sheets ? 'with' : 'without'} sprites`, (t) => {
                manager.reset();
                manager.setCurrentPlayerObjectId('me');
                sprites.images = images;
                // Also tells the marker from the plain bomb, which is as large
                const fills = [];
                t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
                const markersDrawn = () => fills.filter(colour => colour === Constants.UNKNOWN_ITEM_COLOR).length;
                update(playerState('me', { x: 100, ac: 2 }), playerState('holder', { x: 500, ac: 0 }), itemState({ kind }));
                let drawn = draw();
                assert.deepEqual(arcs(drawn).filter(([x]) => x === 300).map(([, , radius]) => radius), [12]);
                assert.equal(frameDrawn(drawn, 'bomb').length, 0);
                assert.equal(markersDrawn(), 1);
                const iconsBefore = arcs(drawn).filter(([, , radius]) => radius === 4).length;
                fills.length = 0;

                update(playerState('holder', { x: 500, ac: 0, itm: kind }));
                drawn = draw();
                assert.equal(arcs(drawn).filter(([, , radius]) => radius === 4).length, iconsBefore + 1);
                assert.equal(frameDrawn(drawn, 'bombIcon').length, 0);
                assert.equal(markersDrawn(), 2, 'the item and the icon');
                assert.ok(!fills.includes(Constants.BOMB_PLAIN_COLOR));
            });
        }
    }
    assert.equal(error.mock.callCount(), 0);
});

test('a taken item disappears', () => {
    update(itemState());
    manager.handleGameStateUpdate({
        objectStates: { item: null }, events: [{ type: 'object_destroyed', data: { objectID: 'item', x: 300, y: 200 } }],
    });
    assert.deepEqual(manager.gameObjects, {});
    assert.equal(error.mock.callCount(), 0);
});

test('an explosion shows its reach', () => {
    for (const radius of [80, 50]) {
        clock.now = 10_000;
        manager.handleGameStateUpdate({
            objectStates: {}, events: [{ type: 'explosion', data: { x: 330, y: 90, radius } }],
        });
        const ring = (ms) => draw(ms).filter(({ name, args }) => name === 'arc' && args[0] === 330 && args[1] === 90)
            .map(({ args }) => args[2]);

        const radii = [];
        for (let ms = 0; ms < 300; ms += 10) {
            const drawn = ring(ms);
            assert.equal(drawn.length, 1, `drawn at ${ms} ms`);
            radii.push(drawn[0]);
        }
        assert.ok(radii[0] < radius / 2, 'it starts small');
        assert.ok(radii.every((r, i) => i === 0 || r >= radii[i - 1]), 'it only grows');
        assert.equal(Math.max(...radii), radius, 'it reaches the radius of the event, and no further');

        assert.deepEqual(ring(300), [], 'it is gone after 0.3 s');
        assert.equal(manager.animationManager.animations.size, 0);
    }
    assert.equal(error.mock.callCount(), 0);
});
