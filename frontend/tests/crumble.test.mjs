import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { CrumbleGameObject } from '../public/game_objects/CrumbleGameObject.js';
import { ROOM_THEMES } from '../public/RoomThemes.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

let manager, canvas, clock, played, reducedMotion;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas(800, 600);
    manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.setCurrentPlayerObjectId('me');
    played = [];
    manager.sounds.play = (name, isOwn) => played.push([name, isOwn]);
    reducedMotion = false;
    window.matchMedia = (query) => ({ matches: reducedMotion && query === '(prefers-reduced-motion: reduce)' });
    // Plain shapes, without the tiles sheet
    sprites.images = {};
    sprites.reset();
});

// The Foundry's trapdoor: 6 cells in the floor, from x = 340
const LEFT = 340;
const TOP = 500;
const crumble = (state) => ({
    id: 'crumble-1', objectType: 'crumble', gone: false, goesMs: 0,
    pts: [{ X: LEFT, Y: TOP }, { X: LEFT + 120, Y: TOP }, { X: LEFT + 120, Y: TOP + 20 }, { X: LEFT, Y: TOP + 20 }],
    ...state,
});

let seq = 0;
const update = (fullUpdate, simTimeMs, ...states) => manager.handleGameStateUpdate({
    seq: ++seq, fullUpdate, simTimeMs, mapTheme: 'castle', objectStates: statesById(...states),
});

// The x of each cell of the platform drawn at a time, and whether its outline is drawn instead
const drawnAt = (ms = 0) => {
    canvas.ctx.drawn = [];
    manager.render(canvas.ctx, clock.now + ms);
    return {
        cells: canvas.ctx.drawn.filter(call => call.name === 'fillRect' && call.fillStyle === Constants.CRUMBLE_PLAIN_COLOR)
            .map(({ x }) => x),
        outlined: canvas.ctx.drawn.some(call => call.name === 'strokeRect' && call.x === LEFT + 0.5 && call.y === TOP + 0.5),
    };
};
const cellXs = (offset = 0) => [0, 20, 40, 60, 80, 100].map(x => LEFT + x + offset);
// The offsets of the platform drawn at several times, 0 where it is in place
const offsetsOver = (fromMs, toMs) => {
    const offsets = new Set();
    for (let ms = fromMs; ms < toMs; ms += 10) offsets.add(drawnAt(ms).cells[0] - LEFT);
    return offsets;
};

test('a crumbling block is drawn in its cells with cracks, and only as an outline while it is gone', () => {
    update(true, 1000, crumble(), playerState('me'));
    assert.ok(manager.gameObjects['crumble-1'] instanceof CrumbleGameObject);
    assert.deepEqual(drawnAt(), { cells: cellXs(), outlined: false });

    update(false, 2000, crumble({ gone: true }));
    assert.deepEqual(drawnAt(), { cells: [], outlined: true });

    update(false, 7000, crumble());
    assert.deepEqual(drawnAt(), { cells: cellXs(), outlined: false });
});

test('a crumbling block shakes between its goesMs being set and its going', () => {
    update(true, 1000, crumble(), playerState('me'));
    assert.deepEqual(offsetsOver(0, 500), new Set([0]), 'still until it is set off');

    update(false, 1000, crumble({ goesMs: 1500 }));
    assert.deepEqual(offsetsOver(0, 480), new Set([-Constants.CRUMBLE_SHAKE_PX, Constants.CRUMBLE_SHAKE_PX]));
    // Its goesMs has passed on the server's clock, whatever the next update says
    assert.deepEqual(offsetsOver(500, 700), new Set([0]));

    update(false, 1500, crumble({ gone: true, goesMs: 1500 }));
    assert.deepEqual(drawnAt(), { cells: [], outlined: true });
});

test('a crumbling block shakes also for a client that joined in between', () => {
    // The full update that a client gets as it joins, 200 ms after the platform was set off
    update(true, 1300, crumble({ goesMs: 1500 }), playerState('me'));
    assert.deepEqual(offsetsOver(0, 180), new Set([-Constants.CRUMBLE_SHAKE_PX, Constants.CRUMBLE_SHAKE_PX]));
    assert.deepEqual(offsetsOver(200, 400), new Set([0]));
});

test('a crumbling block does not shake with reduced motion', () => {
    reducedMotion = true;
    update(true, 1000, crumble({ goesMs: 1500 }), playerState('me'));
    assert.deepEqual(offsetsOver(0, 480), new Set([0]));
    assert.deepEqual(drawnAt().cells, cellXs());
});

test('a crumbling block sounds once as it goes, and not as it comes back', () => {
    update(true, 1000, crumble(), playerState('me'));
    update(false, 1000, crumble({ goesMs: 1500 }));
    assert.deepEqual(played, []);
    update(false, 1500, crumble({ gone: true, goesMs: 1500 }));
    assert.deepEqual(played, [['crumble', false]]);
    update(false, 6500, crumble());
    assert.deepEqual(played, [['crumble', false]]);
});

test('a crumbling block covers the grid cells of its rectangle', () => {
    update(true, 1000, crumble(), playerState('me'));
    assert.deepEqual(manager.gameObjects['crumble-1'].cells(), [[17, 25], [18, 25], [19, 25], [20, 25], [21, 25], [22, 25]]);
});

// Draws a platform of 6 cells, with the tile sheet loaded unless tiles is false, and returns
// the frames drawn and whether its cracks are
const drawnWithTiles = (theme, state = {}, tiles = true) => {
    sprites.images = tiles ? { tiles: { sheet: 'tiles' } } : {};
    const frames = [];
    let cracked = false;
    const ctx = new Proxy({}, {
        get: (target, name) => {
            if (name in target) return target[name];
            if (name === 'drawImage') return (image, sx, sy) => frames.push(Object.keys(FRAMES).find(frame => FRAMES[frame].sheet === image.sheet && FRAMES[frame].x === sx && FRAMES[frame].y === sy));
            if (name === 'stroke') return () => { cracked = true; };
            return () => {};
        },
        set: (target, name, value) => { target[name] = value; return true; },
    });
    new CrumbleGameObject(crumble(state)).drawCrumble(ctx, 0, theme);
    return { frames, cracked, strokeStyle: ctx.strokeStyle };
};

test('a crumbling platform is drawn with its ends and its two middles in turn', () => {
    assert.deepEqual(CrumbleGameObject.cellTiles(6), ['CrumbleLeft', 'Crumble1', 'Crumble0', 'Crumble1', 'Crumble0', 'CrumbleRight']);
    assert.deepEqual(CrumbleGameObject.cellTiles(4), ['CrumbleLeft', 'Crumble1', 'Crumble0', 'CrumbleRight']);
    assert.deepEqual(drawnWithTiles('castle'), {
        frames: ['castleCrumbleLeft', 'castleCrumble1', 'castleCrumble0', 'castleCrumble1', 'castleCrumble0', 'castleCrumbleRight'],
        cracked: true,
        strokeStyle: Constants.CRUMBLE_CRACK_COLOR,
    });
});

test('the clouds of the cloud theme have no cracks, and their own outline while gone', () => {
    const { frames, cracked } = drawnWithTiles('cloud');
    assert.ok(frames.length === 6 && frames.every(frame => frame.startsWith('cloudCrumble')), String(frames));
    assert.equal(cracked, false);
    assert.equal(drawnWithTiles('cloud', { gone: true }).strokeStyle, ROOM_THEMES.cloud.crumbleOutlineColor);
    assert.equal(drawnWithTiles('castle', { gone: true }).strokeStyle, Constants.CRUMBLE_OUTLINE_COLOR);
});

test('without the tile sheet, the clouds of the cloud theme are plain cells with cracks', () => {
    assert.deepEqual(drawnWithTiles('cloud', {}, false), { frames: [], cracked: true, strokeStyle: Constants.CRUMBLE_CRACK_COLOR });
});
