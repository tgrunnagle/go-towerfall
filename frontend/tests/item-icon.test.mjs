import assert from 'node:assert/strict';
import { test } from 'node:test';

import { FakeCanvas, installFakeBrowser } from './fake-browser.mjs';
import { drawItemIcon, ITEM_ICON_SIZE } from '../public/ItemIcon.js';
import { sprites } from '../public/Sprites.js';

installFakeBrowser();
const images = [];
globalThis.Image = class { constructor() { images.push(this); } };

const drawn = (canvas, name) => canvas.ctx.drawn.filter(call => call.name === name);

test('an icon is a plain shape until its sheet loads, and then the sprite', async () => {
    const canvas = new FakeCanvas();
    drawItemIcon(canvas, 'bomb');
    assert.equal(canvas.width, ITEM_ICON_SIZE);
    assert.equal(drawn(canvas, 'arc').length, 1);
    assert.equal(drawn(canvas, 'drawImage').length, 0);

    images.forEach(image => image.onload());
    await sprites.whenLoaded('items');
    const [sprite] = drawn(canvas, 'drawImage');
    // 12x16 art pixels at twice the size, in the middle
    assert.deepEqual([sprite.x, sprite.y], [4, 0]);

    const later = new FakeCanvas();
    drawItemIcon(later, 'bomb');
    assert.equal(drawn(later, 'arc').length, 0);
    assert.equal(drawn(later, 'drawImage').length, 1);
});

test('a kind this client does not know has a plain icon', () => {
    const canvas = new FakeCanvas();
    drawItemIcon(canvas, 'teapot');
    assert.equal(drawn(canvas, 'arc').length, 1);
    assert.equal(drawn(canvas, 'drawImage').length, 0);
});
