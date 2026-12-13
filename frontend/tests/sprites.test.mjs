import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { beforeEach, test } from 'node:test';

import { BlockLayer, gridCells, tileCells } from '../public/BlockLayer.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, SHEETS, sprites } from '../public/Sprites.js';
import { ArrowGameObject } from '../public/game_objects/ArrowGameObject.js';
import { BlockGameObject } from '../public/game_objects/BlockGameObject.js';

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

// A block covering a rectangle given in cells, with its corners as the server sends them
const block = (column, row, width, height) => {
    const [left, top, right, bottom] = [column, row, column + width, row + height].map(cells => cells * 20);
    return new BlockGameObject({
        pts: [{ X: left, Y: top }, { X: right, Y: top }, { X: right, Y: bottom }, { X: left, Y: bottom }],
    });
};

test('grass only on exposed cells across blocks', () => {
    // Four cells wide, with a narrower block on its middle two
    const blocks = [block(2, 5, 4, 2), block(3, 4, 2, 1)];
    const tiles = tileCells(blocks.flatMap(({ serverState }) => gridCells(serverState.pts)));

    assert.equal(tiles.length, 10);
    const grass = tiles.filter(({ frame }) => frame === 'stoneGrass').map(({ column, row }) => [column, row]);
    assert.deepEqual(grass, [[2, 5], [5, 5], [3, 4], [4, 4]]);
    assert.ok(tiles.every(({ frame }) => ['stone', 'stoneGrass'].includes(frame)));
});

test('the block layer redraws only when blocks change', () => {
    const layer = new BlockLayer();
    const redraw = t => {
        const before = canvases[0]?.ctx.calls.length ?? 0;
        layer.render(recordingContext(), t.blocks, t.width ?? 800, t.height ?? 600);
        return canvases[0].ctx.calls.length > before;
    };
    const ground = block(0, 29, 40, 1);
    const ledge = block(5, 10, 4, 1);

    assert.equal(redraw({ blocks: [ground] }), true);
    assert.equal(redraw({ blocks: [ground] }), false);
    ground.setServerState({ pts: ground.serverState.pts.map(point => ({ ...point })) });
    assert.equal(redraw({ blocks: [ground] }), false, 'a full update with the same blocks');

    assert.equal(redraw({ blocks: [ground, ledge] }), true, 'a block added');
    assert.equal(redraw({ blocks: [ground] }), true, 'a block removed');
    assert.equal(redraw({ blocks: [ground], width: 1000 }), true, 'a new canvas size');
    loadSheets('tiles');
    assert.equal(redraw({ blocks: [ground], width: 1000 }), true, 'the tile sheet loaded');
    assert.equal(redraw({ blocks: [ground], width: 1000 }), false);
    assert.equal(canvases.length, 1);
});

test('an off-grid block falls back to a flat fill', () => {
    loadSheets('tiles');
    const offGrid = {
        'half a cell down': block(1, 1.5, 2, 1),
        'a triangle': new BlockGameObject({ pts: [{ X: 0, Y: 0 }, { X: 40, Y: 0 }, { X: 0, Y: 40 }] }),
        'a four-sided shape that is not a rectangle': new BlockGameObject({
            pts: [{ X: 0, Y: 0 }, { X: 40, Y: 0 }, { X: 60, Y: 40 }, { X: 0, Y: 40 }],
        }),
    };
    Object.entries(offGrid).forEach(([name, shape]) => {
        assert.equal(gridCells(shape.serverState.pts), null, name);

        canvases = [];
        new BlockLayer().render(recordingContext(), [shape, block(10, 10, 1, 1)], 800, 600);
        const { ctx } = canvases[0];
        assert.equal(callsTo(ctx, 'fill').length, 1, `${name} is filled`);
        const [{ X, Y }] = shape.serverState.pts;
        assert.deepEqual(callsTo(ctx, 'moveTo'), [['moveTo', X, Y]], name);
        assert.deepEqual(framesDrawn(ctx), ['stoneGrass'], 'the block on the grid is tiled');
    });
});

const arrowAngle = (arrow) => {
    const ctx = recordingContext();
    arrow.render(ctx, performance.now());
    assert.deepEqual(framesDrawn(ctx), ['arrow']);
    return callsTo(ctx, 'rotate')[0][1];
};

test('an arrow first seen landed points down', () => {
    loadSheets('items');
    const arrow = new ArrowGameObject({ id: 'a', x: 100, y: 100, dx: 0, dy: 0, ag: true });
    assert.equal(arrowAngle(arrow), Math.PI / 2);
    arrow.setServerState({ id: 'a', x: 100, y: 100, dx: 0, dy: 0, ag: true });
    assert.equal(arrowAngle(arrow), Math.PI / 2);
});

test('an arrow points along its flight and keeps that angle once landed', () => {
    loadSheets('items');
    const arrow = new ArrowGameObject({ id: 'a', x: 100, y: 100, dx: 100, dy: 0, dir: 0, ag: false });
    assert.equal(arrowAngle(arrow), 0);
    // Two updates between frames: the last direction counts though it was never drawn
    arrow.setServerState({ id: 'a', x: 120, y: 110, dx: 100, dy: 100, dir: Math.PI / 4, ag: false });
    arrow.setServerState({ id: 'a', x: 121, y: 111, dx: 0, dy: 0, ag: true });
    assert.equal(arrowAngle(arrow), Math.PI / 4);
});

test('the arrow destroy effect ends after its time', (t) => {
    t.mock.method(performance, 'now', () => 1000);
    const arrow = new ArrowGameObject({ id: 'a', x: 100, y: 100, ag: true });
    const effect = arrow.onDestroyAnimation({ x: 50, y: 60 });

    const ctx = recordingContext();
    assert.equal(effect(ctx, 1100), true);
    // Half way through it is an X of half its full size, 12 px
    assert.deepEqual(callsTo(ctx, 'moveTo')[0], ['moveTo', 44, 54]);
    assert.equal(effect(ctx, 1199), true);
    assert.equal(effect(ctx, 1200), false);
});

test('the game draws its blocks through the cached layer, behind the rest', () => {
    loadSheets('tiles', 'items');
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    const objectStates = {
        arrow: { objectType: 'arrow', x: 100, y: 100, ag: true },
        ground: { objectType: 'block', ...block(0, 29, 2, 1).serverState },
    };
    const render = () => {
        const ctx = recordingContext();
        manager.render(ctx, performance.now());
        return callsTo(ctx, 'drawImage').map(([, image]) => image);
    };

    manager.handleGameStateUpdate({ fullUpdate: true, objectStates });
    assert.deepEqual(render(), [canvases[0], { sheet: 'items' }]);
    assert.deepEqual(framesDrawn(canvases[0].ctx), ['stoneGrass', 'stoneGrass']);

    const drawn = canvases[0].ctx.calls.length;
    manager.handleGameStateUpdate({ fullUpdate: true, objectStates: structuredClone(objectStates) });
    render();
    assert.equal(canvases[0].ctx.calls.length, drawn);
});
