import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const SHEETS = { items: { width: 64, height: 108 }, player: { width: 100, height: 40 } };
// The server's sim clock is apart from the page's
const SIM_MS = 1_700_000_000_000;

let manager, canvas, clock, error, marks, sounds;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
    marks = [];
    // Every mark on the canvas with how opaque it is, which the fake context does not restore
    const { ctx } = canvas;
    const alphas = [];
    ctx.globalAlpha = 1;
    const { save, restore } = ctx;
    t.mock.method(ctx, 'save', () => { alphas.push(ctx.globalAlpha); save.call(ctx); });
    t.mock.method(ctx, 'restore', () => { ctx.globalAlpha = alphas.pop(); restore.call(ctx); });
    t.mock.method(ctx, 'fill', () => marks.push({ name: 'fill', color: ctx.fillStyle, alpha: ctx.globalAlpha }));
    t.mock.method(ctx, 'stroke', () => marks.push({ name: 'stroke', color: ctx.strokeStyle, alpha: ctx.globalAlpha }));
    const { record } = ctx;
    t.mock.method(ctx, 'record', (name, args, x, y) => {
        marks.push({ name, args, color: ctx.fillStyle, alpha: ctx.globalAlpha, at: [args[0], args[1]] });
        record.call(ctx, name, args, x, y);
    });
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    sounds = [];
    manager.sounds.play = (name) => sounds.push(name);
    sprites.images = {};
    sprites.reset();
});

const update = (...states) => manager.handleGameStateUpdate({ simTimeMs: SIM_MS, objectStates: statesById(...states) });
const draw = () => {
    marks.length = 0;
    manager.render(canvas.ctx, clock.now);
    return marks.slice();
};
const fx = { cloak: SIM_MS + 6000 };
// What the server sends of another player that is cloaked
const hidden = (second, state) => playerState('other', { x: 500, y: 300, rad: 20, clk: true, llut: `second ${second}`, shcd: 0, fx, ...state });
const shown = (state) => playerState('other', { x: 600, y: 300, rad: 20, clk: false, llut: 'now', fx: {}, ...state });

for (const [name, images] of [['with', SHEETS], ['without', {}]]) {
    test(`a cloak item is drawn ${name} sprites`, () => {
        sprites.images = images;
        update({ id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'cloak' });

        const drawn = draw();
        const frames = drawn.filter(({ name, args }) => name === 'drawImage' && args[0] === SHEETS.items);
        const { x, y, w, h } = FRAMES.cloak;
        assert.deepEqual(frames.map(({ args }) => args.slice(1, 5)), images === SHEETS ? [[x, y, w, h]] : []);
        assert.equal(drawn.filter(({ name, color }) => name === 'fill' && color === Constants.CLOAK_PLAIN_COLOR).length,
            images === SHEETS ? 0 : 1);
        assert.equal(error.mock.callCount(), 0);
    });

    test(`another player in a cloak is only an outline that fades, once a second, ${name} sprites`, () => {
        sprites.images = images;
        const nobody = draw().length;
        const outline = () => {
            const drawn = draw().slice(nobody);
            assert.ok(drawn.every(({ name }) => ['arc', 'stroke'].includes(name)), 'no body, name or arrows');
            const arcs = drawn.filter(({ name }) => name === 'arc');
            assert.ok(arcs.length <= 1);
            return arcs[0] && { at: arcs[0].at, alpha: arcs[0].alpha };
        };

        update(hidden(0));
        assert.deepEqual(outline(), { at: [500, 300], alpha: Constants.CLOAK_SHIMMER_ALPHA });
        clock.now += Constants.CLOAK_SHIMMER_FADE_MS / 2;
        update(hidden(0)); // updates between two shimmers do not start it again
        assert.deepEqual(outline(), { at: [500, 300], alpha: Constants.CLOAK_SHIMMER_ALPHA / 2 });
        clock.now += Constants.CLOAK_SHIMMER_FADE_MS / 2;
        update(hidden(0));
        assert.equal(outline(), undefined);

        clock.now += 200;
        update(hidden(1)); // in the same place
        assert.deepEqual(outline(), { at: [500, 300], alpha: Constants.CLOAK_SHIMMER_ALPHA });

        update(shown());
        assert.ok(draw().some(({ name, args }) => name === 'fillText' && args[0] === 'other' && args[1] === 600), 'it is back, where it is');
    });

    test(`a cloaked player sees itself half transparent, with the time left, ${name} sprites`, () => {
        sprites.images = images;
        const bodyAlphas = (drawn) => drawn
            .filter(({ name, args, color }) => (images === SHEETS
                ? name === 'drawImage' && args.length > 5 && args[0] === SHEETS.player
                : name === 'fill' && color === manager.gameObjects.me.getPlayerColor()))
            .map(({ alpha }) => alpha);
        const barWidths = (drawn) => drawn
            .filter(({ name, color }) => name === 'fillRect' && color === Constants.CLOAK_TIME_COLOR)
            .map(({ args }) => args[2]);

        update(playerState('me', { clk: false, fx: {} }));
        let drawn = draw();
        assert.ok(bodyAlphas(drawn).length > 0);
        assert.ok(bodyAlphas(drawn).every(alpha => alpha === 1));
        assert.deepEqual(barWidths(drawn), []);

        update(playerState('me', { clk: false, fx }));
        drawn = draw();
        assert.ok(bodyAlphas(drawn).length > 0);
        assert.ok(bodyAlphas(drawn).every(alpha => alpha === Constants.CLOAK_WEARER_ALPHA));
        assert.deepEqual(barWidths(drawn), [Constants.EFFECT_BAR_WIDTH_PX]);
        assert.equal(drawn.find(({ name, args }) => name === 'fillText' && args[0] === 'me').alpha, 1, 'its name stays readable');
    });
}

test('a hidden player makes no sound but that of the shot that reveals it', () => {
    update(playerState('me'), shown({ sht: true }), arrowState('arrow', { own: 'other' }));
    update(hidden(0, { ac: 3 })); // was drawing
    update(hidden(0, { ac: 4 })); // a pickup
    update(arrowState('arrow', { own: 'other', ag: true })); // a landing
    manager.handleGameStateUpdate({ events: [{ type: 'shield_popped', data: { objectID: 'other', x: 500, y: 300 } }], objectStates: {} });
    clock.now += 900;
    draw(); // the time for a full charge has passed
    assert.deepEqual(sounds, []);

    update(shown({ ac: 3, sht: false }));
    assert.deepEqual(sounds, ['shot']);
    update(shown({ ac: 4 }));
    assert.deepEqual(sounds, ['shot', 'pickup']);
});

test('a kill by a hidden player makes no sound, and one by a player without a cloak does', () => {
    const kill = () => manager.handleGameStateUpdate({ events: [playerDied('me', 'other')], objectStates: {} });
    update(playerState('me'), hidden(0));
    kill();
    assert.deepEqual(sounds, []);
    update(shown());
    kill();
    assert.deepEqual(sounds, ['kill']);
});

test('a player that comes out of its cloak while it draws shows no charge of unknown length', () => {
    update(hidden(0));
    update(shown({ sht: true, cth: true, ccd: 9000 }));
    assert.equal(manager.gameObjects.other.shotIndicator, null);
    assert.equal(manager.gameObjects.other.catchIndicator, null);
    clock.now += 900;
    draw();
    assert.deepEqual(sounds, []);
});
