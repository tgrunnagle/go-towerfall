import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const sheets = { items: { width: 64, height: 64 }, player: { width: 100, height: 40 } };
const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'lowgravity' };
const SIM_TIME_MS = 1_000_000;

let manager, canvas, clock, error, fills;

beforeEach((t) => {
    clock = fakeClock(t);
    error = t.mock.method(console, 'error', () => {});
    canvas = new FakeCanvas();
    fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    manager.sounds.play = () => {};
    sprites.images = {};
    sprites.reset();
});

// An update read at the sim time simTimeMs, with a low gravity that ends at endMs if that is set
const update = ({ seq, simTimeMs = SIM_TIME_MS, endMs, fullUpdate = false } = {}, ...states) => manager.handleGameStateUpdate({
    seq, simTimeMs, fullUpdate, objectStates: statesById(...states),
    ...(endMs == null ? {} : { roomEffects: { lowgravity: endMs } }),
});
const draw = (ms = 0) => {
    canvas.ctx.drawn = [];
    fills = [];
    manager.render(canvas.ctx, clock.now + ms);
    return canvas.ctx.drawn;
};
const banners = (drawn) => drawn.filter(({ name, args }) => name === 'fillText' && args[0].startsWith('Low gravity'))
    .map(({ args }) => args[0]);
const tints = (drawn) => drawn.filter(({ name, fillStyle }) => name === 'fillRect' && fillStyle === Constants.LOW_GRAVITY_TINT_COLOR);
const moonFrames = (drawn) => drawn.filter(({ name, args }) => name === 'drawImage' && args[0] === sheets.items
    && args[1] === FRAMES.lowGravity.x && args[2] === FRAMES.lowGravity.y);

for (const images of [sheets, {}]) {
    const name = images === sheets ? 'with' : 'without';

    test(`the low gravity item is drawn ${name} sprites`, () => {
        sprites.images = images;
        update({}, playerState('me', { x: 100 }), item);

        const drawn = draw();
        if (images === sheets) {
            const frames = moonFrames(drawn);
            assert.equal(frames.length, 1);
            assert.equal(frames[0].x + FRAMES.lowGravity.w, 300, 'centred on the item');
        } else {
            assert.equal(fills.filter(color => color === Constants.LOW_GRAVITY_PLAIN_COLOR).length, 1);
        }
        assert.deepEqual(banners(drawn), [], 'nobody has taken it yet');
        assert.deepEqual(tints(drawn), []);
        assert.ok(!fills.includes(Constants.UNKNOWN_ITEM_COLOR));
        assert.equal(error.mock.callCount(), 0);
    });

    test(`the low gravity in effect is drawn ${name} sprites: a banner with the time left and a tint`, () => {
        sprites.images = images;
        update({ seq: 1, endMs: SIM_TIME_MS + 8000 }, playerState('me', { x: 100 }));

        const drawn = draw();
        assert.deepEqual(banners(drawn), ['Low gravity  8']);
        assert.equal(tints(drawn).length, 1, 'over the backdrop');
        const tint = drawn.indexOf(tints(drawn)[0]);
        const player = drawn.findIndex(({ name, x }) => (name === 'drawImage' || name === 'arc') && x > 50 && x < 150);
        assert.ok(player < 0 || tint < player, 'under the players');
        if (images === sheets) {
            assert.equal(moonFrames(drawn).length, 1, 'the moon on the banner');
        } else {
            assert.equal(fills.filter(color => color === Constants.LOW_GRAVITY_PLAIN_COLOR).length, 1, 'the moon on the banner');
        }
        assert.equal(error.mock.callCount(), 0);
    });
}

test('the banner counts down by the local clock, from the time the update was read', () => {
    // The update was read 3 s of sim time before the end
    update({ seq: 1, simTimeMs: SIM_TIME_MS, endMs: SIM_TIME_MS + 3000 });
    assert.deepEqual(banners(draw()), ['Low gravity  3']);
    assert.deepEqual(banners(draw(1)), ['Low gravity  3']);
    assert.deepEqual(banners(draw(1000)), ['Low gravity  2']);
    assert.deepEqual(banners(draw(2999)), ['Low gravity  1']);
    const atEnd = draw(3000);
    assert.deepEqual(banners(atEnd), [], 'gone at the end');
    assert.deepEqual(tints(atEnd), []);
});

test('a second one starts the time again, and an update without it ends it', () => {
    update({ seq: 1, endMs: SIM_TIME_MS + 2000 });
    update({ seq: 2, simTimeMs: SIM_TIME_MS + 1000, endMs: SIM_TIME_MS + 9000 });
    assert.deepEqual(banners(draw()), ['Low gravity  8']);

    // An older update changes nothing
    update({ seq: 1, endMs: SIM_TIME_MS + 2000 });
    assert.deepEqual(banners(draw()), ['Low gravity  8']);

    // A reset or a new round: the next update has none
    update({ seq: 3, fullUpdate: true });
    assert.deepEqual(banners(draw()), []);
});

test('a player who joins sees it from its first full update', () => {
    update({ seq: 40, fullUpdate: true, simTimeMs: SIM_TIME_MS + 5000, endMs: SIM_TIME_MS + 8000 }, playerState('me'));
    assert.deepEqual(banners(draw()), ['Low gravity  3']);
});

test('leaving the room forgets it', () => {
    update({ seq: 5, endMs: SIM_TIME_MS + 8000 });
    manager.reset();
    assert.deepEqual(banners(draw()), []);
    update({ seq: 1, endMs: SIM_TIME_MS + 4000 });
    assert.deepEqual(banners(draw()), ['Low gravity  4'], 'and takes the next room\'s updates from seq 1');
});

test('the banner is at the top centre, below the score of a match', () => {
    const bannerAt = () => {
        const text = draw().find(({ name, args }) => name === 'fillText' && args[0].startsWith('Low gravity'));
        return { x: text.x, y: text.y };
    };
    const margin = Constants.OVERLAY_MARGIN_PX;
    const half = Constants.ROOM_EFFECT_HEIGHT_PX / 2;
    update({ seq: 1, endMs: SIM_TIME_MS + 8000 });
    assert.equal(bannerAt().y, margin + half, 'in free play');
    assert.ok(bannerAt().x < 400, 'its text starts left of the centre');

    const scores = [{ playerId: 'me', name: 'me', wins: 0 }, { playerId: 'other', name: 'other', wins: 1 }];
    manager.handleGameStateUpdate({
        seq: 2, simTimeMs: SIM_TIME_MS, objectStates: {}, roomEffects: { lowgravity: SIM_TIME_MS + 8000 },
        match: { phase: 'playing', round: 2, roundsToWin: 3, winnerId: '', winnerName: '', scores },
    });
    const scoreBottom = margin + 2 * Constants.MATCH_SCORE_LINE_HEIGHT_PX + 2 * Constants.MATCH_SCORE_PADDING_PX;
    assert.equal(bannerAt().y, scoreBottom + margin + half, 'in a match');
});

test('an update without seq still applies, and one without simTimeMs ends the effects', () => {
    update({ seq: 5, endMs: SIM_TIME_MS + 8000 });
    // A message without seq always applies, and keeps the seq of the last one
    manager.handleGameStateUpdate({ simTimeMs: SIM_TIME_MS, objectStates: {}, roomEffects: { lowgravity: SIM_TIME_MS + 6000 } });
    assert.deepEqual(banners(draw()), ['Low gravity  6']);
    update({ seq: 4, endMs: SIM_TIME_MS + 2000 });
    assert.deepEqual(banners(draw()), ['Low gravity  6'], 'an older one than seq 5 changes nothing');

    // Without the sim time the end cannot be timed
    manager.handleGameStateUpdate({ seq: 6, objectStates: {}, roomEffects: { lowgravity: SIM_TIME_MS + 8000 } });
    assert.deepEqual(banners(draw()), []);
    assert.deepEqual(tints(draw()), []);
});
