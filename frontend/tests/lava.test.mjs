import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import { blockState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

// A round that began at this sim time, with the lava the server sends for an 800x600 room
const ROUND_START_MS = 1_000_000;
const COURSE = { startMs: ROUND_START_MS + 40_000, endMs: ROUND_START_MS + 60_000, fromY: 640, toY: -40 };
// Where the server has the surface at a sim time: it rises by 34 px/s
const serverSurfaceY = (simTimeMs) => 640 - 34 * (simTimeMs - COURSE.startMs) / 1000;

let clock, canvas, reducedMotion;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas(800, 600);
    sprites.images = {};
    reducedMotion = false;
    window.matchMedia = (query) => ({ matches: reducedMotion && query === '(prefers-reduced-motion: reduce)' });
});

const newManager = () => {
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    return manager;
};
const match = (state) => ({
    phase: 'playing', round: 1, roundsToWin: 3, winnerId: '', winnerName: '', scores: [{ playerId: 'p1', name: 'p1', wins: 0 }], ...state,
});
// An update read and received at the same time, ms after the round began
const receive = (manager, seq, ms, state = { lava: COURSE }, update = {}) => manager.handleGameStateUpdate({
    seq, simTimeMs: ROUND_START_MS + ms, objectStates: {}, match: match(state), ...update,
});

// Draws a frame now. Returns the points of the surface as {x, y}, none without lava, and what
// was drawn in order, with the lava as 'lava'
const drawFrame = (manager) => {
    const { ctx } = canvas;
    ctx.drawn = [];
    let points = [];
    let surface = [];
    ctx.beginPath = () => { points = []; };
    ctx.lineTo = (x, y) => { points.push({ x, y }); };
    ctx.stroke = () => { if (ctx.strokeStyle === Constants.LAVA_SURFACE_COLOR) surface = points; };
    ctx.fill = () => { if (ctx.fillStyle === Constants.LAVA_FILL_COLOR) ctx.drawn.push({ name: 'lava', args: [], points }); };
    manager.render(ctx, clock.now);
    return { surface, drawn: ctx.drawn };
};
const texts = ({ drawn }) => drawn.filter(({ name }) => name === 'fillText').map(({ args }) => args[0]);

test('the lava is drawn where the server has it', () => {
    const start = clock.now;
    const early = newManager();
    receive(early, 1, 0);
    const late = newManager();

    for (let ms = 41_100; ms <= 60_000; ms += 700) {
        clock.now = start + ms;
        // It joins while the lava rises, and gets nothing after its first update
        if (ms === 46_000) receive(late, 900, ms, { lava: COURSE }, { fullUpdate: true });
        for (const manager of ms < 46_000 ? [early] : [early, late]) {
            const { surface } = drawFrame(manager);
            const wantY = serverSurfaceY(ROUND_START_MS + ms);
            assert.ok(surface.length > 0, `there is lava ${ms} ms into the round`);
            assert.ok(surface.every(({ y }) => Math.abs(y - wantY) <= 2), `${surface[0].y} is not within 2 px of ${wantY}`);
            assert.ok(surface[0].x <= 0 && surface.at(-1).x >= 800, 'it spans the room');
        }
    }
    assert.ok(late.lava.course, 'the second client took part');

    clock.now = start + 61_000;
    assert.ok(drawFrame(early).surface.every(({ y }) => Math.abs(y - COURSE.toY) <= 2), 'it stays at the top');
});

test('an update that took long to arrive does not move the lava back', () => {
    const manager = newManager();
    receive(manager, 1, 50_000);
    const surfaceY = manager.lava.surfaceY(clock.now);
    receive(manager, 2, 49_500);
    assert.equal(manager.lava.surfaceY(clock.now), surfaceY);

    // The sim clock of the next round is taken anew
    receive(manager, 3, 49_000, { round: 2, lava: { ...COURSE, startMs: COURSE.startMs + 1, endMs: COURSE.endMs + 1 } });
    assert.ok(manager.lava.surfaceY(clock.now) > surfaceY + 30);
});

test('the lava has no waves with reduced motion', () => {
    const start = clock.now;
    const manager = newManager();
    receive(manager, 1, 0);

    clock.now = start + 50_000;
    assert.ok(new Set(drawFrame(manager).surface.map(({ y }) => y)).size > 1, 'waves');

    reducedMotion = true;
    for (const ms of [50_000, 55_000]) {
        clock.now = start + ms;
        const { surface } = drawFrame(manager);
        assert.ok(surface.length > 0);
        assert.deepEqual([...new Set(surface.map(({ y }) => y))], [serverSurfaceY(ROUND_START_MS + ms)]);
    }
});

test('the lava is drawn over the blocks and the players, down to the bottom', () => {
    const manager = newManager();
    receive(manager, 1, 50_000, undefined, { objectStates: statesById(blockState('b1', 0, 500), playerState('p1', { x: 400, y: 450 })) });
    const { drawn } = drawFrame(manager);
    const lava = drawn.findIndex(({ name }) => name === 'lava');
    const player = drawn.findLastIndex(({ name, x, y }) => name === 'arc' && x === 400 && y === 450);
    assert.ok(player >= 0 && lava > player, 'after the player');
    assert.ok(drawn.findIndex(({ name }) => name === 'drawImage') < lava, 'after the layer of the blocks');
    assert.ok(Math.max(...drawn[lava].points.map(({ y }) => y)) >= 600);
});

test('"Sudden death" shows for the 3 s before the lava rises', () => {
    const start = clock.now;
    const manager = newManager();
    receive(manager, 1, 0);
    const shownAt = (ms) => {
        clock.now = start + ms;
        const frame = drawFrame(manager);
        return { notice: texts(frame).includes('Sudden death'), lava: frame.surface.length > 0 };
    };
    assert.deepEqual(shownAt(36_999), { notice: false, lava: false });
    assert.deepEqual(shownAt(37_000), { notice: true, lava: false });
    assert.deepEqual(shownAt(39_999), { notice: true, lava: false });
    assert.equal(shownAt(40_000).notice, false);
    assert.deepEqual(shownAt(42_000), { notice: false, lava: true });
});

test('the lava stays where it was for the moment after the round that the replay shows', () => {
    const start = clock.now;
    const manager = newManager();
    receive(manager, 1, 50_000);
    receive(manager, 2, 50_000, { phase: 'round_over', winnerId: 'p1', winnerName: 'p1' });
    receive(manager, 3, 50_100, { phase: 'round_over', winnerId: 'p1', winnerName: 'p1' });
    for (const ms of [0, 100, Constants.REPLAY_AFTER_MS]) {
        clock.now = start + ms;
        const { surface } = drawFrame(manager);
        assert.ok(surface.length > 0, `${ms} ms after the round`);
        assert.ok(surface.every(({ y }) => Math.abs(y - serverSurfaceY(ROUND_START_MS + 50_000)) <= 2));
    }
    clock.now = start + Constants.REPLAY_AFTER_MS + 1;
    assert.equal(drawFrame(manager).surface.length, 0);

    // A round that ended before the lava rose leaves none
    const early = newManager();
    receive(early, 1, 20_000);
    receive(early, 2, 20_000, { phase: 'round_over' });
    assert.equal(drawFrame(early).surface.length, 0);

    // Nor does it show in a round that starts at once
    const next = newManager();
    receive(next, 1, 50_000);
    receive(next, 2, 50_000, { phase: 'round_over' });
    receive(next, 3, 50_000, { round: 2, lava: { ...COURSE, startMs: ROUND_START_MS + 90_000, endMs: ROUND_START_MS + 110_000 } });
    assert.equal(drawFrame(next).surface.length, 0);
});

test('there is no lava after the round, in a match without it, or in the next room', () => {
    const surfaceOf = (manager) => drawFrame(manager).surface.length;
    const manager = newManager();
    receive(manager, 5, 50_000);
    assert.ok(surfaceOf(manager) > 0);

    receive(manager, 6, 50_000, { phase: 'round_over' });
    clock.now += 1000;
    assert.equal(surfaceOf(manager), 0, 'the round is over');
    receive(manager, 4, 50_000);
    assert.equal(surfaceOf(manager), 0, 'an older update changes nothing');

    receive(manager, 7, 50_000);
    assert.ok(surfaceOf(manager) > 0);
    manager.reset();
    assert.equal(surfaceOf(manager), 0, 'the player left');

    receive(manager, 1, 50_000, {});
    assert.equal(surfaceOf(manager), 0, 'a match without sudden death');
});
