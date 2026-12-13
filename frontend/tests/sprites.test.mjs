import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { beforeEach, test } from 'node:test';

import { FRAMES, SHEETS, sprites } from '../public/Sprites.js';

// A 2D context that records each method call as [name, ...arguments]
const recordingContext = () => {
    const calls = [];
    return new Proxy({ calls }, {
        get: (target, name) => name in target ? target[name] : (...args) => { calls.push([name, ...args]); },
    });
};
const callsTo = (ctx, name) => ctx.calls.filter(([called]) => called === name);
// The names of the frames drawn straight from a sheet, in order
const framesDrawn = (ctx) => callsTo(ctx, 'drawImage')
    .filter(([, image]) => image.sheet)
    .map(([, { sheet }, x, y]) => Object.keys(FRAMES).find(name => {
        const frame = FRAMES[name];
        return frame.sheet === sheet && frame.x === x && frame.y === y;
    }));

const loadSheets = (...sheets) => sheets.forEach(sheet => { sprites.images[sheet] = { sheet }; });

// Canvases made by the client since the test started
let canvases;

beforeEach(() => {
    canvases = [];
    globalThis.document = {
        createElement: () => {
            const ctx = recordingContext();
            const canvas = { ctx, getContext: () => ctx };
            canvases.push(canvas);
            return canvas;
        },
    };
    sprites.requested = false;
    sprites.images = {};
    sprites.reset();
});

test('every frame fits its sheet', () => {
    const sizes = Object.fromEntries(Object.entries(SHEETS).map(([sheet, file]) => {
        const png = readFileSync(new URL(`../public/sprites/${file}`, import.meta.url));
        assert.equal(png.toString('latin1', 1, 4), 'PNG', file);
        assert.equal(png.toString('latin1', 12, 16), 'IHDR', file);
        return [sheet, { width: png.readUInt32BE(16), height: png.readUInt32BE(20) }];
    }));

    Object.entries(FRAMES).forEach(([name, { sheet, x, y, w, h }]) => {
        assert.ok(sizes[sheet], `${name} names a known sheet`);
        assert.ok(x >= 0 && y >= 0 && w > 0 && h > 0, name);
        assert.ok(x + w <= sizes[sheet].width && y + h <= sizes[sheet].height, `${name} is inside ${sheet}`);
    });
});

test('sheets load once, and a failed one logs one error', (t) => {
    const error = t.mock.method(console, 'error', () => {});
    const images = [];
    globalThis.Image = class { constructor() { images.push(this); } };

    sprites.load();
    sprites.load();
    assert.equal(images.length, 3);

    images.forEach(image => (image.src.endsWith('/sprites/player.png') ? image.onerror() : image.onload()));
    assert.ok(sprites.isLoaded('items', 'tiles'));
    assert.equal(sprites.isLoaded('player', 'items'), false);
    assert.equal(error.mock.callCount(), 1);
    assert.match(error.mock.calls[0].arguments[0], /player\.png/);
});
