import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { beforeEach, test } from 'node:test';

import { BlockLayer, gridCells, tileCells } from '../public/BlockLayer.js';
import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { bodySide, bowPullStep, bowShake, legsFrame, nextPose, snapAim } from '../public/PlayerPose.js';
import { DEFAULT_THEME, ROOM_THEMES } from '../public/RoomThemes.js';
import { ART_SCALE, backdropSheet, FRAMES, SHEETS, sprites, TILES } from '../public/Sprites.js';
import { ArrowGameObject } from '../public/game_objects/ArrowGameObject.js';
import { BlockGameObject } from '../public/game_objects/BlockGameObject.js';
import { PlayerGameObject } from '../public/game_objects/PlayerGameObject.js';

// A 2D context that records each method call as [name, ...arguments], and each
// compositing mode or opacity set as [property, value]. fillStyles has each fill
// colour set. Like a browser's, it throws when asked to draw an image that is not there.
const recordingContext = () => {
    const calls = [];
    const record = (name) => (...args) => {
        if (name === 'drawImage' && !args[0]) throw new TypeError('drawImage without an image');
        calls.push([name, ...args]);
    };
    const fillStyles = [];
    return new Proxy({ calls, fillStyles }, {
        get: (target, name) => name in target ? target[name] : record(name),
        set: (target, name, value) => {
            if (['globalCompositeOperation', 'globalAlpha', 'strokeStyle'].includes(name)) calls.push([name, value]);
            if (name === 'fillStyle') fillStyles.push(value);
            target[name] = value;
            return true;
        },
    });
};
const assertClose = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, `${actual}, not ${expected}`);
const callsTo = (ctx, name) => ctx.calls.filter(([called]) => called === name);
// The names of the frames drawn straight from a sheet, in order
const framesDrawn = (ctx) => callsTo(ctx, 'drawImage')
    .filter(([, image]) => image.sheet)
    .map(([, { sheet }, x, y]) => Object.keys(FRAMES).find(name => {
        const frame = FRAMES[name];
        return frame.sheet === sheet && frame.x === x && frame.y === y;
    }));

// The tint of each tinted frame drawn, in order
const tintsDrawn = (ctx) => callsTo(ctx, 'drawImage')
    .filter(([, image]) => canvases.includes(image))
    .map(([, { ctx: { fillStyle } }]) => fillStyle);

// Where each image was drawn, as [x, y, width, height], in order
const destinations = (ctx) => callsTo(ctx, 'drawImage').map(call => call.slice(-4));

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

// The size of each sheet's file
const sheetSizes = () => Object.fromEntries(Object.entries(SHEETS).map(([sheet, file]) => {
    const png = readFileSync(new URL(`../public/sprites/${file}`, import.meta.url));
    assert.equal(png.toString('latin1', 1, 4), 'PNG', file);
    assert.equal(png.toString('latin1', 12, 16), 'IHDR', file);
    return [sheet, { width: png.readUInt32BE(16), height: png.readUInt32BE(20) }];
}));

test('every frame fits its sheet', () => {
    const sizes = sheetSizes();

    Object.entries(FRAMES).forEach(([name, { sheet, x, y, w, h }]) => {
        assert.ok(sizes[sheet], `${name} names a known sheet`);
        assert.ok(x >= 0 && y >= 0 && w > 0 && h > 0, name);
        assert.ok(x + w <= sizes[sheet].width && y + h <= sizes[sheet].height, `${name} is inside ${sheet}`);
    });
});

test('every room theme has a backdrop the size of a room and a row of tiles', () => {
    const sizes = sheetSizes();
    const themes = Object.keys(ROOM_THEMES);
    themes.forEach((theme) => {
        assert.deepEqual(sizes[backdropSheet(theme)], { width: 400, height: 300 }, theme);
        TILES.forEach(tile => assert.equal(FRAMES[theme + tile]?.sheet, 'tiles', theme + tile));
    });
    assert.deepEqual(sizes.tiles, { width: TILES.length * 10, height: themes.length * 10 });
});

// CI runs only this component's tests when only the client's themes change
test('every map of the server names a theme', () => {
    const maps = new URL('../../backend/pkg/server/game_maps/meta/', import.meta.url);
    const files = readdirSync(maps).filter(file => file.endsWith('.json'));
    assert.ok(files.length > 0);
    files.forEach((file) => {
        const { theme } = JSON.parse(readFileSync(new URL(file, maps), 'utf8'));
        assert.ok(Object.hasOwn(ROOM_THEMES, theme), `${file}: ${theme}`);
    });
});

test('sheets load once, and a failed one logs one error', (t) => {
    const error = t.mock.method(console, 'error', () => {});
    const images = [];
    globalThis.Image = class { constructor() { images.push(this); } };

    sprites.load();
    sprites.load();
    assert.equal(images.length, Object.keys(SHEETS).length);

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

test('tops only on exposed cells across blocks', () => {
    // Four cells wide, with a narrower block on its middle two
    const blocks = [block(2, 5, 4, 2), block(3, 4, 2, 1)];
    const tiles = tileCells(blocks.flatMap(({ serverState }) => gridCells(serverState.pts)), 'frost');

    const cellsOf = (pattern) => tiles.filter(({ frame }) => pattern.test(frame)).map(({ column, row }) => [column, row]);
    assert.deepEqual(cellsOf(/^frostTop[01]$/), [[2, 5], [5, 5], [3, 4], [4, 4]]);
    assert.equal(cellsOf(/^frostFill[012]$/).length, 6);
});

test('decorations stand on and hang from blocks, in free cells only, the same every time', () => {
    // A floor, a ceiling, and a pillar between them
    const cells = [block(0, 29, 40, 1), block(0, 0, 40, 1), block(10, 1, 2, 28)].flatMap(({ serverState }) => gridCells(serverState.pts));
    const tiles = tileCells(cells, 'cavern');
    const filled = new Set(cells.map(String));
    const isFilled = (column, row) => filled.has(String([column, row]));

    const plants = tiles.filter(({ frame }) => /Plant[01]$/.test(frame));
    const hanging = tiles.filter(({ frame }) => /Hang$/.test(frame));
    assert.ok(plants.length > 0 && hanging.length > 0);
    plants.forEach(({ column, row }) => assert.ok(!isFilled(column, row) && isFilled(column, row + 1)));
    hanging.forEach(({ column, row }) => assert.ok(!isFilled(column, row) && isFilled(column, row - 1)));
    assert.equal(tiles.length, cells.length + plants.length + hanging.length);
    assert.deepEqual(tileCells(cells, 'cavern'), tiles);
});

test('no decoration goes where a jump pad or spikes are', () => {
    const cells = [block(0, 29, 40, 1), block(0, 0, 40, 1)].flatMap(({ serverState }) => gridCells(serverState.pts));
    const decorations = tileCells(cells, 'cavern').filter(({ frame }) => /(Plant[01]|Hang)$/.test(frame));
    assert.ok(decorations.length > 1);
    const [taken, ...kept] = decorations;
    const withTiles = tileCells(cells, 'cavern', [[taken.column, taken.row]]);
    assert.deepEqual(withTiles.filter(({ frame }) => /(Plant[01]|Hang)$/.test(frame)), kept);
    assert.equal(withTiles.length, cells.length + kept.length);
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
    layer.setTheme('desert');
    assert.equal(redraw({ blocks: [ground], width: 1000 }), true, 'a new theme');
    loadSheets(backdropSheet('castle'));
    assert.equal(redraw({ blocks: [ground], width: 1000 }), false, 'the backdrop of another theme loaded');
    loadSheets(backdropSheet('desert'));
    assert.equal(redraw({ blocks: [ground], width: 1000 }), true, 'the backdrop loaded');
    assert.equal(canvases.length, 1);
});

test('a room is drawn with the backdrop and tiles of its theme', () => {
    const themes = Object.keys(ROOM_THEMES);
    loadSheets('tiles', ...themes.map(backdropSheet));
    const draw = (name) => {
        canvases = [];
        const layer = new BlockLayer();
        if (name !== null) layer.setTheme(name);
        layer.render(recordingContext(), [block(0, 29, 40, 1)], 800, 600);
        const { ctx } = canvases[0];
        return {
            fill: ctx.fillStyles[0],
            backdrops: callsTo(ctx, 'drawImage').filter(([, image]) => image.sheet !== 'tiles'),
            tiles: framesDrawn(ctx).filter(Boolean),
        };
    };

    themes.forEach((theme) => {
        const { fill, backdrops, tiles } = draw(theme);
        assert.equal(fill, ROOM_THEMES[theme].backdropColor);
        assert.deepEqual(backdrops, [['drawImage', { sheet: backdropSheet(theme) }, 0, 0, 800, 600]]);
        assert.ok(tiles.length >= 40 && tiles.every(frame => frame.startsWith(theme)), theme);
    });
    // From a server with other themes, or with none
    ['volcano', 'toString', undefined].forEach((name) => {
        assert.equal(draw(name).backdrops[0][1].sheet, backdropSheet(DEFAULT_THEME), String(name));
    });
    const unknownYet = draw(null);
    assert.equal(unknownYet.fill, Constants.BACKDROP_COLOR);
    assert.deepEqual(unknownYet.backdrops, [], 'no backdrop that the theme would replace a moment later');
});

test('a block on the grid has a flat fill until the tile sheet loads', () => {
    new BlockLayer().render(recordingContext(), [block(1, 1, 2, 1)], 800, 600);
    const { ctx } = canvases[0];
    assert.equal(callsTo(ctx, 'fill').length, 1);
    assert.equal(callsTo(ctx, 'drawImage').length, 0);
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
        assert.match(framesDrawn(ctx).at(-1), /^meadowTop/, 'the block on the grid is tiled');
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

test('an arrow has its tail at its position and its tip 20 px ahead', () => {
    loadSheets('items');
    const ctx = recordingContext();
    new ArrowGameObject({ id: 'a', x: 100, y: 100, dx: 0, dy: 0, ag: true }).render(ctx, performance.now());
    assert.deepEqual(callsTo(ctx, 'translate'), [['translate', 100, 100]]);
    assert.deepEqual(destinations(ctx), [[0, -5, 20, 10]]);
});

test('an arrow keeps its plain shape while its sheet is missing', () => {
    loadSheets('player', 'tiles');
    const ctx = recordingContext();
    new ArrowGameObject({ id: 'a', x: 100, y: 100, dx: 100, dy: 0, dir: 0, ag: false }).render(ctx, performance.now());
    assert.equal(callsTo(ctx, 'fill').length, 1, 'a triangle');
    assert.equal(callsTo(ctx, 'drawImage').length, 0);
});

test('a destroyed arrow is not drawn', () => {
    for (const sheets of [[], ['items']]) {
        loadSheets(...sheets);
        const ctx = recordingContext();
        new ArrowGameObject({ id: 'a', x: 100, y: 100, dx: 100, dy: 0, dir: 0, ag: false, d: true }).render(ctx, performance.now());
        assert.deepEqual(ctx.calls, []);
    }
});

test('an arrow the server says is not destroyed is drawn', () => {
    loadSheets('items');
    assert.equal(arrowAngle(new ArrowGameObject({ id: 'a', x: 100, y: 100, dx: 100, dy: 0, dir: 0, ag: false, d: false })), 0);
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
    framesDrawn(canvases[0].ctx).slice(-2).forEach(frame => assert.match(frame, /^meadowTop/));
    assert.deepEqual(destinations(canvases[0].ctx).slice(-2), [[0, 580, 20, 20], [20, 580, 20, 20]]);

    const drawn = canvases[0].ctx.calls.length;
    manager.handleGameStateUpdate({ fullUpdate: true, objectStates: structuredClone(objectStates) });
    render();
    assert.equal(canvases[0].ctx.calls.length, drawn);
});

// Runs a list of {dx, dy} updates, stepMs apart, and returns the legs shown after each
const legsShown = (updates, stepMs = 20) => {
    let pose = null;
    return updates.map((velocity, i) => {
        pose = nextPose(pose, velocity, i * stepMs);
        return pose.legs;
    });
};

test('standing jitter does not change the pose', () => {
    const jitter = (dx) => Array.from({ length: 100 }, (_, i) => ({ dx, dy: i % 2 * 14 }));
    assert.deepEqual(new Set(legsShown(jitter(0))), new Set(['idle']));
    assert.deepEqual(new Set(legsShown(jitter(300))), new Set(['run']));
    assert.deepEqual(new Set(legsShown(jitter(-300))), new Set(['run']));
});

test('a jump goes rise, fall, land', () => {
    for (const [dx, landed] of [[0, 'idle'], [300, 'run']]) {
        const updates = [];
        for (let dy = -530; dy <= 530; dy += 14) updates.push({ dx, dy });
        updates.push({ dx, dy: 0 });

        const legs = legsShown(updates);
        assert.deepEqual(legs.filter((shown, i) => shown !== legs[i - 1]), ['rise', 'fall', landed]);
        assert.equal(legs.at(-2), 'fall', 'lands on the first update with dy at 0');
    }
});

test('landing at the apex ends the airborne pose', () => {
    const updates = [];
    for (let dy = -530; dy < 0; dy += 14) updates.push({ dx: 0, dy });
    const landedAt = updates.length;
    for (let i = 0; i < 20; i++) updates.push({ dx: 0, dy: i % 2 * 14 });

    const legs = legsShown(updates);
    assert.equal(legs[landedAt], 'rise');
    assert.deepEqual(new Set(legs.slice(landedAt + 200 / 20)), new Set(['idle']));
});

test('run frames cycle and other poses have one frame', () => {
    const frameMs = Constants.PLAYER_RUN_FRAME_MS;
    assert.deepEqual([0, 1, 2, 3, 4].map(i => legsFrame('run', i * frameMs)),
        ['legsRun0', 'legsRun1', 'legsRun2', 'legsRun3', 'legsRun0']);
    assert.deepEqual(['idle', 'rise', 'fall'].map(legs => legsFrame(legs, 12345)), ['legsIdle', 'legsRise', 'legsFall']);
});

test('aim snaps to the nearest of 32 angles', () => {
    const shown = new Set();
    const check = (aim) => {
        const snapped = snapAim(aim);
        const off = Math.abs(Math.atan2(Math.sin(snapped - aim), Math.cos(snapped - aim)));
        assert.ok(off <= Math.PI / 32 + 1e-9, `${aim} snaps to ${snapped}`);
        const steps = snapped / (Math.PI / 16);
        assert.ok(Math.abs(steps - Math.round(steps)) < 1e-9, `${snapped} is one of the 32 angles`);
        // -pi and pi are the same angle
        shown.add(Math.round((snapped + 2 * Math.PI) / (Math.PI / 16)) % 32);
    };
    for (let aim = -2 * Math.PI; aim <= 2 * Math.PI; aim += 0.001) check(aim);
    [Math.PI - 1e-6, Math.PI, Math.PI + 1e-6, -Math.PI - 1e-6, -Math.PI, -Math.PI + 1e-6].forEach(check);
    assert.equal(shown.size, 32);
});

test('the body keeps its side near vertical', () => {
    assert.equal(bodySide(1, Math.PI), -1);
    assert.equal(bodySide(-1, 0), 1);
    for (const side of [1, -1]) {
        for (const vertical of [Math.PI / 2, -Math.PI / 2, 3 * Math.PI / 2]) {
            assert.equal(bodySide(side, vertical - 0.09), side);
            assert.equal(bodySide(side, vertical + 0.09), side);
        }
    }
});

test('the string is drawn in three steps up to full charge', () => {
    const charging = { phase: 'charging', startMs: 1000 };
    const steps = [900, 1000, 1260, 1270, 1530, 1540, 1790, 1800, 2700].map(nowMs => bowPullStep(charging, nowMs));
    assert.deepEqual(steps, [0, 0, 0, 1, 1, 2, 2, 3, 3]);
    assert.equal(bowPullStep(null, 1800), 0);
    assert.equal(bowPullStep({ phase: 'broken', startMs: 1000 }, 1800), 0);
});

const PLAYER_STATE = { id: 'p', name: 'P', x: 100, y: 100, dx: 0, dy: 0, dir: 0, rad: 20, ac: 0 };

test('legs follow the velocity while the body follows the aim', () => {
    loadSheets('player', 'items');
    // The legs, tinted body and body, as 1 drawn facing right or -1 mirrored
    const sides = (state) => {
        const ctx = recordingContext();
        new PlayerGameObject({ ...PLAYER_STATE, ...state }).render(ctx, 0);
        const firstThree = ctx.calls.slice(0, ctx.calls.findIndex(([name]) => name === 'rotate'));
        const result = [];
        let side = 1;
        firstThree.forEach(([name, x]) => {
            if (name === 'save') side = 1;
            if (name === 'scale') side = x;
            if (name === 'drawImage') result.push(side);
        });
        return result;
    };
    assert.deepEqual(sides({ dx: -300, dir: 0 }), [-1, 1, 1]);
    assert.deepEqual(sides({ dx: 300, dir: Math.PI }), [1, -1, -1]);
    assert.deepEqual(sides({ dx: 0, dir: Math.PI }), [-1, -1, -1]);
});

test('a mirrored frame covers the same place as the unmirrored one', () => {
    loadSheets('player');
    const ctx = recordingContext();
    sprites.draw(ctx, 'body', 80, 90, { flip: true });
    assert.deepEqual(ctx.calls.slice(0, 3), [['save'], ['translate', 2 * 80 + 40, 0], ['scale', -1, 1]]);
    assert.deepEqual(destinations(ctx), [[80, 90, 40, 40]]);
});

// Renders a player after each update in turn, at a time set by the test, and
// returns the context of each render
const playerOverTime = (t, clientState = undefined) => {
    let nowMs = 1000;
    t.mock.method(performance, 'now', () => nowMs);
    const player = new PlayerGameObject(PLAYER_STATE, clientState);
    return (state, atMs = nowMs) => {
        nowMs = atMs;
        player.setServerState({ ...PLAYER_STATE, ...state });
        const ctx = recordingContext();
        player.render(ctx, nowMs);
        return ctx;
    };
};

test('the drawn legs follow the pose from frame to frame', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    const legs = (state, atMs) => framesDrawn(update(state, atMs))[0];

    assert.equal(legs({ dy: -530 }, 1000), 'legsRise');
    assert.equal(legs({ dy: -14 }, 1020), 'legsRise', 'the top of a jump');
    assert.equal(legs({ dy: 530 }, 1100), 'legsFall');
    assert.equal(legs({ dy: 0 }, 1120), 'legsIdle');
    assert.equal(legs({ dx: 300 }, 1140), legsFrame('run', 1140));

    // Landing at the top of a jump
    assert.equal(legs({ dy: -530 }, 2000), 'legsRise');
    assert.equal(legs({ dy: 0 }, 2020), 'legsRise');
    assert.equal(legs({ dy: 0 }, 2220), 'legsIdle');
});

test('an air dash never runs', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    let nowMs = 1000;
    // The archer is drawn after the trail of its dash
    const legs = (state) => framesDrawn(update(state, nowMs += 20)).findLast(name => name.startsWith('legs'));

    // Off a ledge at a run, then a level dash and the slow start of the fall
    assert.equal(legs({ dx: 300, dy: 0 }), legsFrame('run', nowMs));
    for (let i = 0; i < 8; i++) assert.equal(legs({ dx: 600, dy: 0, dsh: true, jc: 1 }), 'legsRise');
    for (let i = 0; i < 20; i++) assert.equal(legs({ dx: 300, dy: 10, dsh: false, jc: 1 }), 'legsRise');
    assert.equal(legs({ dx: 300, dy: 400, dsh: false, jc: 1 }), 'legsFall');
    assert.equal(legs({ dx: 600, dy: 0, dsh: true, jc: 2 }), 'legsRise', 'a level dash out of a fall');
    assert.equal(legs({ dx: 300, dy: 300, dsh: false, jc: 2 }), 'legsFall');
    assert.equal(legs({ dx: 300, dy: 0, dsh: false, jc: 2 }), 'legsFall', 'not landed while jc is above 0');
    assert.equal(legs({ dx: 300, dy: 0, dsh: false, jc: 0 }), legsFrame('run', nowMs));

    // Along the ground, where jc stays 0
    assert.equal(legs({ dx: 600, dy: 0, dsh: true, jc: 0 }), 'legsRise');
    assert.equal(legs({ dx: 300, dy: 0, dsh: false, jc: 0 }), legsFrame('run', nowMs), 'runs on at once');

    assert.equal(legs({ dy: 600, dsh: true, jc: 1 }), 'legsFall', 'a dash down');

    assert.equal(nextPose(null, { dx: 300, dy: 0, jc: 1 }, 0).legs, 'rise', 'first seen at the top of a jump');
});

test('a committed player loses its colour until it lands', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    const own = new PlayerGameObject(PLAYER_STATE).getPlayerColor();
    const faded = own.replace('65%', `${Constants.PLAYER_COMMITTED_SATURATION_PCT}%`);
    assert.notEqual(faded, own);

    assert.deepEqual(tintsDrawn(update({})), [own], 'no jc in the state');
    assert.deepEqual(tintsDrawn(update({ jc: 1 })), [own]);
    assert.deepEqual(tintsDrawn(update({ jc: 2 })), [faded]);
    assert.deepEqual(tintsDrawn(update({ jc: 1 })), [own]);
    assert.deepEqual(tintsDrawn(update({ jc: 2 })), [faded]);
    assert.deepEqual(tintsDrawn(update({ jc: 0 })), [own]);
    assert.equal(canvases.length, 2, 'one faded tint in the cache');

    sprites.images = {};
    const circle = (state) => update(state).fillStyles[0];
    assert.equal(circle({ jc: 2 }), faded);
    assert.equal(circle({ jc: 0 }), own);
});

// The trail copies and then the archer in a render, each as { x, y, alpha } and the
// copies from the oldest. Each of them draws one tinted frame.
const figuresDrawn = (ctx) => {
    const figures = [];
    const saved = [];
    let alpha = 1;
    ctx.calls.forEach(([name, ...args]) => {
        if (name === 'save') saved.push(alpha);
        if (name === 'restore') alpha = saved.pop();
        if (name === 'globalAlpha') alpha = args[0];
        if (name === 'drawImage' && canvases.includes(args[0])) figures.push({ x: args[1] + 20, y: args[2] + 20, alpha });
    });
    return figures;
};
const trailCopies = (ctx) => figuresDrawn(ctx).slice(0, -1);

test('the dash trail fades after the dash', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    const dash = { dx: 600, dsh: true, jc: 1 };
    const copies = (state, atMs) => trailCopies(update(state, atMs));

    assert.deepEqual(copies({}, 980), []);
    let most = 0;
    for (let ms = 0; ms < 150; ms += 10) {
        const shown = copies({ ...dash, x: 100 + ms * 0.6 }, 1000 + ms);
        most = Math.max(most, shown.length);
        assert.ok(shown.every(({ x }) => x >= 100 && x < 100 + ms * 0.6), `behind the player at ${ms} ms`);
    }
    assert.equal(most, 3);

    const ended = { x: 190, dx: 300, dsh: false, jc: 1 };
    const figures = figuresDrawn(update(ended, 1150));
    assert.equal(figures.at(-1).alpha, 1, 'the archer itself is opaque');
    const atEnd = figures.slice(0, -1);
    assert.deepEqual(atEnd.map(({ x }) => x), [124, 148, 172], 'evenly spaced');
    assert.ok(atEnd[0].alpha < atEnd[1].alpha && atEnd[1].alpha < atEnd[2].alpha, 'the oldest is the faintest');
    const later = copies(ended, 1250);
    assert.ok(later.length > 0);
    assert.ok(later.at(-1).alpha < atEnd.at(-1).alpha, 'fading');
    assert.deepEqual(copies(ended, 1350), []);

    // Death, seen through the blink of the dead player
    copies({ ...dash }, 2000);
    assert.equal(copies({ ...dash, x: 130 }, 2050).length, 1);
    const player = new PlayerGameObject({ ...PLAYER_STATE, ...dash });
    player.render(recordingContext(), 2050);
    player.setServerState({ ...PLAYER_STATE, dsh: false, jc: 1, dead: true });
    const blink = recordingContext();
    player.onDiedAnimation({})(blink, 2060);
    assert.ok(framesDrawn(blink).includes('body'), 'the body itself is drawn');
    assert.deepEqual(trailCopies(blink), []);
});

test('the dash trail breaks at the room wrap', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    // An 800 px room, which wraps 40 px beyond its edges
    const xs = [800, 830, -34, -4, 26];
    const seen = xs.flatMap((x, i) =>
        trailCopies(update({ x, dx: 600, dsh: true, jc: 1 }, 1000 + i * 50)).map(copy => copy.x));
    assert.ok(seen.length > 0);
    assert.deepEqual(seen.filter(x => !xs.includes(x)), [], 'only where the player was drawn');
});

test('the plain circle has no dash trail', (t) => {
    const update = playerOverTime(t);
    const dash = { dsh: true, jc: 1 };
    update({ ...dash, x: 100 }, 1000);
    assert.equal(callsTo(update({ ...dash, x: 130 }, 1050), 'arc').length, 1);
});

test('the drawn bow follows the shot', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    const bow = (state, atMs) => framesDrawn(update(state, atMs)).find(name => name.startsWith('bow'));
    const fullMs = Constants.SHOT_FULL_CHARGE_SEC * 1000;

    assert.equal(bow({ sht: false }, 1000), 'bow0');
    for (const end of [{ sht: false }, { sht: false, shcd: 9000 }]) { // a release or cancel, and a break
        const startMs = performance.now() + 1000;
        assert.equal(bow({ sht: true }, startMs), 'bow0');
        assert.equal(bow({ sht: true }, startMs + fullMs / 2), 'bow1');
        assert.equal(bow({ sht: true }, startMs + fullMs), 'bow3');
        assert.equal(bow(end, startMs + fullMs + 100), 'bow0');
    }
});

test('the bow shows a glint at full charge and a puff at a break, and no ring', (t) => {
    loadSheets('player', 'items', 'cues');
    const update = playerOverTime(t);
    const cue = (state, atMs) => framesDrawn(update(state, atMs)).find(name => FRAMES[name]?.sheet === 'cues');
    const fullMs = Constants.SHOT_FULL_CHARGE_SEC * 1000;
    const frameMs = Constants.CUE_FRAME_SEC * 1000;

    update({ ac: 3 }, 1000);
    const startMs = 2000;
    assert.equal(cue({ sht: true, shts: 0, ac: 3 }, startMs), undefined);
    assert.equal(cue({ sht: true, shts: 0, ac: 3 }, startMs + fullMs - 1), undefined, 'not fully charged yet');
    assert.equal(cue({ sht: true, shts: 0, ac: 3 }, startMs + fullMs), 'chargeGlint0');
    assert.equal(cue({ sht: true, shts: 0, ac: 3 }, startMs + fullMs + frameMs), 'chargeGlint1');
    assert.equal(cue({ sht: true, shts: 0, ac: 3 }, startMs + fullMs + 3 * frameMs), undefined, 'the glint is over');
    assert.equal(callsTo(update({ sht: true, shts: 0, ac: 3 }, startMs + 1000), 'arc').length, 0, 'no charge ring');

    // A break
    const breakMs = startMs + 1800;
    assert.equal(cue({ sht: false, shcd: 2800, ac: 3 }, breakMs), 'breakPuff0');
    assert.equal(cue({ sht: false, shcd: 2800, ac: 3 }, breakMs + 2 * frameMs), 'breakPuff2');
    assert.equal(cue({ sht: false, shcd: 2800, ac: 3 }, breakMs + 3 * frameMs), undefined);
    assert.equal(callsTo(update({ sht: false, shcd: 2800, ac: 3 }, breakMs + 500), 'arc').length, 0, 'no cooldown ring');
});

for (const isCurrentPlayer of [true, false]) test(`the bow shows a pip as a cooldown ends, ${isCurrentPlayer ? 'the current player\'s' : 'another player\'s'} too`, (t) => {
    loadSheets('player', 'items', 'cues');
    const update = playerOverTime(t, { isCurrentPlayer });
    const cue = (state, atMs) => framesDrawn(update(state, atMs)).find(name => FRAMES[name]?.sheet === 'cues');
    const frameMs = Constants.CUE_FRAME_SEC * 1000;

    for (const [end, cooldownSec] of [
        [{ sht: false, ac: 2 }, Constants.SHOT_COOLDOWN_SEC], // a release that fires
        [{ sht: false, shcd: 2800, ac: 3 }, Constants.SHOT_BREAK_COOLDOWN_SEC], // a break
    ]) {
        const startMs = performance.now() + 1000;
        update({ ac: 3 }, startMs - 100);
        update({ sht: true, shts: 0, ac: 3 }, startMs);
        const endMs = startMs + 300;
        update({ ...end }, endMs);
        const readyMs = endMs + cooldownSec * 1000;
        assert.notEqual(cue(end, readyMs - 1), 'readyPip0', 'still cooling down');
        assert.equal(cue(end, readyMs), 'readyPip0');
        assert.equal(cue(end, readyMs + frameMs), 'readyPip1');
        assert.equal(cue(end, readyMs + 2 * frameMs), undefined);
    }

    // Without an arrow to shoot, the cooldown's end shows nothing
    {
        const startMs = performance.now() + 1000;
        update({ ac: 1 }, startMs - 100);
        update({ sht: true, shts: 0, ac: 1 }, startMs);
        update({ sht: false, ac: 0 }, startMs + 300);
        const readyMs = startMs + 300 + Constants.SHOT_COOLDOWN_SEC * 1000;
        for (const ms of [0, frameMs]) assert.equal(cue({ sht: false, ac: 0 }, readyMs + ms), undefined, 'after the last arrow');
    }

    // A cancel has no cooldown
    const startMs = performance.now() + 1000;
    update({ sht: true, shts: 0, ac: 3 }, startMs);
    update({ sht: false, ac: 3 }, startMs + 300);
    for (const ms of [0, 500, 1000]) assert.equal(cue({ sht: false, ac: 3 }, startMs + 300 + ms), undefined);
});

test('the drawn bow moves an art pixel up and down over the last of a full charge', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    // Where the bow was drawn, across the aim
    const bowY = (atMs) => {
        const ctx = update({ sht: true, shts: 0, ac: 3 }, atMs);
        const bow = callsTo(ctx, 'drawImage').find(([, image, x, y]) => image.sheet === 'items' && y === FRAMES.bow3.y && x === FRAMES.bow3.x);
        return bow[7];
    };
    update({ ac: 3 }, 1000);
    const startMs = 2000;
    update({ sht: true, shts: 0, ac: 3 }, startMs);
    const breakMs = startMs + (Constants.SHOT_FULL_CHARGE_SEC + Constants.SHOT_OVERCHARGE_BREAK_SEC) * 1000;
    const fromMs = breakMs - Constants.SHOT_SHAKE_SEC * 1000;
    const still = bowY(fromMs - 1);
    assert.equal(bowY(fromMs), still - ART_SCALE);
    assert.equal(bowY(fromMs + Constants.SHOT_SHAKE_STEP_MS), still + ART_SCALE);
});

test('the bow shakes over the last of a full charge before the break', () => {
    const charging = { phase: 'charging', startMs: 1000 };
    const breakMs = 1000 + (Constants.SHOT_FULL_CHARGE_SEC + Constants.SHOT_OVERCHARGE_BREAK_SEC) * 1000;
    const fromMs = breakMs - Constants.SHOT_SHAKE_SEC * 1000;
    const step = Constants.SHOT_SHAKE_STEP_MS;
    assert.equal(bowShake(charging, 1000), 0);
    assert.equal(bowShake(charging, fromMs - 1), 0);
    assert.equal(bowShake(charging, fromMs), -1);
    assert.equal(bowShake(charging, fromMs + step), 1);
    assert.equal(bowShake(charging, fromMs + 2 * step), -1);
    assert.equal(bowShake(charging, breakMs), 0, 'the server ends the shot at the break');
    assert.equal(bowShake({ phase: 'broken', startMs: 1000 }, fromMs), 0);
    assert.equal(bowShake(null, fromMs), 0);
});

test('the bow cue is centred past the edge of the body along the aim, and bigger for a giant', (t) => {
    loadSheets('player', 'items', 'cues');
    for (const rad of [20, 40]) {
        const update = playerOverTime(t);
        const scale = rad / 20;
        update({ ac: 3, rad, dir: Math.PI / 2 }, 1000);
        const startMs = 2000;
        update({ sht: true, shts: 0, ac: 3, rad, dir: Math.PI / 2 }, startMs);
        const ctx = update({ sht: true, shts: 0, ac: 3, rad, dir: Math.PI / 2 }, startMs + Constants.SHOT_FULL_CHARGE_SEC * 1000);
        const [, , , , , , dx, dy, dw, dh] = callsTo(ctx, 'drawImage').find(([, image]) => image.sheet === 'cues');
        assert.equal(dw, 11 * ART_SCALE * scale, `the width of rad ${rad}`);
        assertClose(dx + dw / 2, 100);
        assertClose(dy + dh / 2, 100 + rad + Constants.SHOT_CUE_OFFSET_PX * scale);
    }
});

test('without the cue sheet, each bow cue is a square of its colour', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    const frameMs = Constants.CUE_FRAME_SEC * 1000;
    // The colour of each square drawn, and its side
    const squares = (state, atMs) => {
        const ctx = update(state, atMs);
        return callsTo(ctx, 'fillRect').map(call => call[3]);
    };
    const fillsAt = (state, atMs) => {
        const ctx = update(state, atMs);
        return ctx.fillStyles;
    };
    update({ ac: 3 }, 1000);
    const startMs = 2000;
    update({ sht: true, shts: 0, ac: 3 }, startMs);
    const fullMs = startMs + Constants.SHOT_FULL_CHARGE_SEC * 1000;
    assert.ok(fillsAt({ sht: true, shts: 0, ac: 3 }, fullMs).includes(Constants.SHOT_CUE_PLAIN_FULL_COLOR));
    assert.ok(squares({ sht: true, shts: 0, ac: 3 }, fullMs).includes(3 * 2 * ART_SCALE), 'the first is the biggest');
    const breakMs = startMs + 1800;
    assert.ok(fillsAt({ sht: false, shcd: 2800, ac: 3 }, breakMs).includes(Constants.SHOT_CUE_PLAIN_BROKEN_COLOR));
    update({ sht: false, shcd: 2800, ac: 3 }, breakMs + 500); // the puff is over
    const readyMs = breakMs + Constants.SHOT_BREAK_COOLDOWN_SEC * 1000;
    assert.ok(fillsAt({ sht: false, shcd: 2800, ac: 3 }, readyMs + frameMs).includes(Constants.SHOT_CUE_PLAIN_READY_COLOR));
});

test('the drawn body stays on its side when the aim turns vertical', (t) => {
    loadSheets('player', 'items');
    const update = playerOverTime(t);
    // Legs, tinted body and body are each mirrored on the left side
    const mirrored = (dir) => callsTo(update({ dir }), 'scale').filter(([, x]) => x === -1).length;

    assert.equal(mirrored(0), 0);
    assert.equal(mirrored(-Math.PI / 2), 0);
    assert.equal(mirrored(Math.PI), 3);
    assert.equal(mirrored(-Math.PI / 2), 3);

    // The bow is mirrored top to bottom instead, so that its arm stays underneath
    assert.deepEqual(callsTo(update({ dir: Math.PI }), 'scale').at(-1), ['scale', 1, -1]);
    assert.deepEqual(callsTo(update({ dir: 0 }), 'scale').at(-1), ['scale', 1, 1]);
});

test('a player keeps its plain shape while a sheet it needs is missing', () => {
    for (const missing of ['player', 'items']) {
        sprites.images = {};
        loadSheets(...Object.keys(SHEETS).filter(sheet => sheet !== missing));
        const ctx = recordingContext();
        new PlayerGameObject({ ...PLAYER_STATE, ac: 2 }).render(ctx, 0);
        assert.equal(callsTo(ctx, 'arc').length, 1, `a circle without ${missing}`);
        assert.equal(callsTo(ctx, 'drawImage').length, 0);
    }
});

test('a killed player blinks where it died for 3 s', (t) => {
    loadSheets('player', 'items');
    t.mock.method(performance, 'now', () => 1000);
    const player = new PlayerGameObject(PLAYER_STATE);
    player.setServerState({ ...PLAYER_STATE, dead: true });
    const blink = player.onDiedAnimation({});
    // The server's periodic full update
    player.setServerState({ ...PLAYER_STATE, dead: true, dy: 571 });

    let visibleFrames = 0;
    for (let ms = 1000; ms < 4000; ms += 100) {
        const ctx = recordingContext();
        assert.equal(blink(ctx, ms), true);
        const body = callsTo(ctx, 'drawImage')[2];
        if (!body) continue;
        visibleFrames++;
        assert.deepEqual(body.slice(-4), [80, 80, 40, 40], `the body at ${ms} ms`);
    }
    assert.ok(visibleFrames > 10 && visibleFrames < 20, `visible in ${visibleFrames} of 30 frames`);

    const after = recordingContext();
    assert.equal(blink(after, 4000), false);
    player.render(after, 4000);
    assert.equal(after.calls.length, 0);
});

test('only the current player gets the marker and the exact aim line', () => {
    loadSheets('player', 'items');
    const dir = 0.15; // the bow snaps to 0.196
    const draw = (isCurrentPlayer) => {
        const ctx = recordingContext();
        const player = new PlayerGameObject({ ...PLAYER_STATE, dir, ac: 3 });
        player.setClientState(isCurrentPlayer, 'isCurrentPlayer');
        player.setClientState(dir, 'dir');
        player.render(ctx, 0);
        return ctx;
    };
    const other = draw(false);
    assert.deepEqual(framesDrawn(other), ['legsIdle', 'body', 'bow0', 'arrowIcon', 'arrowIcon', 'arrowIcon']);
    assert.deepEqual(callsTo(other, 'rotate'), [['rotate', snapAim(dir)]]);
    assert.equal(callsTo(other, 'fillRect').length, 0);

    const current = draw(true);
    assert.equal(framesDrawn(current).at(-1), 'marker');
    assert.deepEqual(destinations(current), [
        [80, 80, 40, 40], // legs
        [80, 80, 40, 40], // hood and tunic
        [80, 80, 40, 40], // body
        [-6, -15, 32, 30], // bow, from the player's position
        [83, 48, 10, 14], // arrow icons
        [95, 48, 10, 14],
        [107, 48, 10, 14],
        [93, 34, 14, 10], // marker
    ]);
    assert.deepEqual(callsTo(current, 'rotate').at(-1), ['rotate', dir]);
    assert.ok(callsTo(current, 'fillRect').length > 0);
});

test('contact points are drawn only in dev mode', (t) => {
    t.after(() => { delete globalThis.window; });
    const contactPoints = (config) => {
        globalThis.window = { APP_CONFIG: config };
        const manager = new GameStateManager();
        manager.handleGameStateUpdate({ objectStates: {}, events: [{ type: 'collision', data: { x: 30, y: 40 } }] });
        const ctx = recordingContext();
        manager.animationManager.render(ctx, performance.now());
        return callsTo(ctx, 'arc').map(([, x, y]) => [x, y]);
    };

    assert.deepEqual(contactPoints({ DEV_MODE: 'true' }), [[30, 40]]);
    assert.deepEqual(contactPoints({ DEV_MODE: 'false' }), []);
    assert.deepEqual(contactPoints({}), []);
    assert.deepEqual(contactPoints(undefined), []);
});

test('the reticle sprite is centred on the pointer', () => {
    const manager = new GameStateManager();
    manager.setCurrentPlayerObjectId('player-1');
    manager.handleGameStateUpdate({ objectStates: { 'player-1': { id: 'player-1', objectType: 'player', x: 100, y: 100 } } });
    manager.handleMouseMove(200, 150);

    const plain = recordingContext();
    manager.drawReticle(plain);
    assert.deepEqual(framesDrawn(plain), []);
    assert.equal(callsTo(plain, 'arc').length, 1, 'a plain ring until the sheet loads');
    assert.equal(callsTo(plain, 'stroke').length, 2, 'its outline, then its line');

    loadSheets('items');
    const ctx = recordingContext();
    manager.drawReticle(ctx);
    assert.deepEqual(framesDrawn(ctx), ['reticle']);
    assert.deepEqual(destinations(ctx), [[185, 135, 30, 30]]);
    assert.equal(callsTo(ctx, 'arc').length, 0);
});

test('a frame ends with the reticle, over everything else', () => {
    loadSheets('player', 'items', 'tiles');
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.setCurrentPlayerObjectId('player-1');
    manager.handleGameStateUpdate({
        objectStates: {
            'player-1': { ...PLAYER_STATE, id: 'player-1', objectType: 'player' },
            arrow: { objectType: 'arrow', x: 100, y: 100, ag: true },
        },
    });
    manager.handleSpectatorsUpdate({ spectators: ['Watcher'] });
    manager.handleMouseMove(200, 150);

    const ctx = recordingContext();
    manager.render(ctx, performance.now());
    assert.equal(framesDrawn(ctx).at(-1), 'reticle');
    const lastCall = (name) => ctx.calls.findLastIndex(([called]) => called === name);
    assert.ok(lastCall('drawImage') > lastCall('fillText'), 'over the text too');
});

test('player colour varies only in hue', () => {
    const colour = (id) => new PlayerGameObject({ ...PLAYER_STATE, id }).getPlayerColor();
    const hues = new Set();
    for (let i = 0; i < 1000; i++) {
        const id = `${(i * 2654435761 % 2 ** 32).toString(16)}-player-${i}`;
        const match = colour(id).match(/^hsl\((\d+), 65%, 50%\)$/);
        assert.ok(match, `${id}: ${colour(id)}`);
        assert.ok(Number(match[1]) < 360);
        assert.equal(colour(id), colour(id));
        hues.add(match[1]);
    }
    assert.ok(hues.size > 200, `${hues.size} hues`);
    // The same on every client: pinned, so a change of hash is noticed
    assert.equal(colour('player-1'), 'hsl(157, 65%, 50%)');
});

test('each player is tinted in its own colour', () => {
    loadSheets('player', 'items');
    const players = ['player-1', 'player-2'].map(id => new PlayerGameObject({ ...PLAYER_STATE, id }));
    const tintedBodies = players.map((player) => {
        const ctx = recordingContext();
        player.render(ctx, 0);
        return callsTo(ctx, 'drawImage').map(([, image]) => image).find(image => canvases.includes(image));
    });

    assert.equal(canvases.length, 2);
    assert.deepEqual(tintedBodies.map(canvas => canvases.indexOf(canvas)), [0, 1]);
    assert.deepEqual(canvases.map(({ ctx }) => ctx.fillStyle), players.map(player => player.getPlayerColor()));

    // The colour multiplies the grey frame, then is cut back to the frame's shape
    const { ctx } = canvases[0];
    assert.deepEqual(ctx.calls.map(([name, value]) => name === 'globalCompositeOperation' ? value : name),
        ['drawImage', 'multiply', 'fillRect', 'destination-in', 'drawImage']);
    assert.deepEqual(framesDrawn(ctx), ['bodyTint', 'bodyTint']);
    assert.deepEqual(callsTo(ctx, 'fillRect'), [['fillRect', 0, 0, 20, 20]]);
});

test('tinted frames are cached until the game resets', () => {
    loadSheets('player', 'items');
    const manager = new GameStateManager();
    const player = new PlayerGameObject(PLAYER_STATE);
    player.render(recordingContext(), 0);
    player.render(recordingContext(), 16);
    assert.equal(canvases.length, 1);

    manager.reset();
    player.render(recordingContext(), 32);
    assert.equal(canvases.length, 2);
});
