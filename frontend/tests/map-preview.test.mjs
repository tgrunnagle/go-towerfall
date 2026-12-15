import assert from 'node:assert/strict';
import { test } from 'node:test';

import { FakeCanvas, installFakeBrowser } from './fake-browser.mjs';
import { drawMapPreview, layoutCells } from '../public/MapPreview.js';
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
