import assert from 'node:assert/strict';
import { test } from 'node:test';

import { FakeCanvas, installFakeBrowser } from './fake-browser.mjs';
import { drawMapPreview, layoutCells, layoutCrumbles, layoutTiles } from '../public/MapPreview.js';
import { Constants } from '../public/Constants.js';
import { FRAMES } from '../public/Sprites.js';
import { ROOM_THEMES } from '../public/RoomThemes.js';
import { sprites } from '../public/Sprites.js';

installFakeBrowser();
const images = [];
globalThis.Image = class { constructor() { images.push(this); this.width = 1; this.height = 1; } };

const drawn = (canvas, name) => canvas.ctx.drawn.filter(call => call.name === name);
const layout = ['....', '.BB.', 'BBBB'];

test('the cells of a layout are its blocks, as [column, row]', () => {
    assert.deepEqual(layoutCells(layout), [[1, 1], [2, 1], [0, 2], [1, 2], [2, 2], [3, 2]]);
    assert.deepEqual(layoutCells([]), []);
});

test('a preview is a room in plain colours until the sheets load, and then its art', async () => {
    const canvas = new FakeCanvas();
    drawMapPreview(canvas, { theme: 'desert', layout });
    // 20 pixels a cell, as the game draws it
    assert.deepEqual([canvas.width, canvas.height], [80, 60]);
    const [backdrop, ...blocks] = drawn(canvas, 'fillRect');
    assert.equal(backdrop.fillStyle, ROOM_THEMES.desert.backdropColor);
    assert.deepEqual(blocks.map(({ x, y }) => [x, y]), [[20, 20], [40, 20], [0, 40], [20, 40], [40, 40], [60, 40]]);
    assert.equal(drawn(canvas, 'drawImage').length, 0);

    images.forEach(image => image.onload());
    await Promise.all([sprites.whenLoaded('tiles'), sprites.whenLoaded('backdrop-desert')]);
    const tilesDrawn = drawn(canvas, 'drawImage').filter(({ args }) => args.length > 5);
    assert.ok(tilesDrawn.length >= 6, 'a tile for each block cell');
    assert.ok(drawn(canvas, 'drawImage').some(({ args }) => args.length === 5), 'the backdrop');
});

test('a theme this client does not know is drawn as the default one', () => {
    const canvas = new FakeCanvas();
    drawMapPreview(canvas, { theme: 'volcano', layout });
    assert.equal(drawn(canvas, 'fillRect')[0].fillStyle, ROOM_THEMES.meadow.backdropColor);
});

test('a map without a layout is an empty room', () => {
    const canvas = new FakeCanvas();
    drawMapPreview(canvas, { theme: 'sky' });
    assert.deepEqual([canvas.width, canvas.height], [20, 20]);
});

test('the preview shows pads and spikes, and a character it does not know as open space', async () => {
    const tiled = ['J.SX', 'BBBB'];
    assert.deepEqual(layoutTiles(tiled), [{ column: 0, row: 0, tile: 'JumpPad' }, { column: 2, row: 0, tile: 'Spikes' }]);
    assert.deepEqual(layoutCells(tiled), [[0, 1], [1, 1], [2, 1], [3, 1]]);

    // In plain colours: the backdrop, four blocks, then a pad and spikes, and nothing for 'X'
    sprites.images = {};
    const plain = new FakeCanvas();
    drawMapPreview(plain, { theme: 'castle', layout: tiled });
    const rects = drawn(plain, 'fillRect').slice(5).map(({ x, y, fillStyle }) => [x, y, fillStyle]);
    assert.deepEqual(rects, [[0, 0, Constants.JUMP_PAD_PLAIN_COLOR], [40, 0, Constants.SPIKES_PLAIN_COLOR]]);

    // With the sheets, each in its tile of the theme
    images.forEach(image => image.onload?.());
    await sprites.whenLoaded('tiles');
    const canvas = new FakeCanvas();
    drawMapPreview(canvas, { theme: 'castle', layout: tiled });
    const at = (x, y) => drawn(canvas, 'drawImage').filter(call => call.x === x && call.y === y && call.args.length > 5)
        .map(({ args }) => [args[1], args[2]]);
    for (const [x, tile] of [[0, 'castleJumpPad'], [40, 'castleSpikes']]) {
        assert.deepEqual(at(x, 0).at(-1), [FRAMES[tile].x, FRAMES[tile].y], tile);
    }
    assert.deepEqual(at(60, 0), [], 'nothing where the layout has X');
});

test('the preview shows crumbling platforms, one per run of C in a row, in place', () => {
    const crumbly = ['CCCC.CCCC', 'BBBBBBBBB'];
    assert.deepEqual(layoutCrumbles(crumbly).map(({ pts }) => [pts[0].X, pts[0].Y, pts[2].X, pts[2].Y]),
        [[0, 0, 80, 20], [100, 0, 180, 20]]);
    assert.ok(layoutCrumbles(crumbly).every(({ gone, goesMs }) => gone === false && goesMs === 0));

    sprites.images = {};
    const plain = new FakeCanvas();
    drawMapPreview(plain, { theme: 'castle', layout: crumbly });
    const crumbleCells = drawn(plain, 'fillRect').filter(({ fillStyle }) => fillStyle === Constants.CRUMBLE_PLAIN_COLOR)
        .map(({ x, y }) => [x, y]);
    assert.deepEqual(crumbleCells, [[0, 0], [20, 0], [40, 0], [60, 0], [100, 0], [120, 0], [140, 0], [160, 0]]);
    assert.equal(drawn(plain, 'strokeRect').length, 0, 'no outline: it is in place');
});
