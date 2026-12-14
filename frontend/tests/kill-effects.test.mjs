import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { ROOM_THEMES } from '../public/RoomThemes.js';
import { sprites } from '../public/Sprites.js';
import { ArrowGameObject } from '../public/game_objects/ArrowGameObject.js';
import {
    arrowState, blockState, FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById,
} from './fake-browser.mjs';

const browser = installFakeBrowser();
const { default: game } = await import('../public/GameModule.js');

const EPSILON = 1e-9;
const PLAYER_RADIUS = 20;

// Starts a game as one player, with two others and a block in the room
const startGame = (currentPlayerId) => {
    game.cleanupGame();
    game.gameStateManager.heldCanvas = null; // with what earlier tests drew on it
    const canvas = new FakeCanvas();
    game.initGame(canvas, 'room', currentPlayerId, 'token', 800, 800);
    game.gameStateManager.setCurrentPlayerObjectId(currentPlayerId);
    update({
        fullUpdate: true,
        objectStates: statesById(
            playerState('p1', { x: 100 }), playerState('p2', { x: 300 }), playerState('p3', { x: 500 }),
            blockState('b1', 600, 600),
        ),
    });
    browser.sent.length = 0;
    return canvas;
};
const update = (payload) => game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload }) });
const kill = (...events) => update({ objectStates: {}, events });

// Draws a frame and returns what it drew. A picture held from an earlier frame
// comes back as a single drawImage of the canvas it is on.
const frame = (canvas, clock, now) => {
    clock.now = now;
    canvas.ctx.drawn = [];
    game.animate(now);
    return canvas.ctx.drawn;
};
const heldPicture = (drawn) => drawn.find(({ name, args }) =>
    name === 'drawImage' && args[0] === game.gameStateManager.heldCanvas)?.args[0];
const blockLayer = (drawn) => drawn.find(({ name, args }) =>
    name === 'drawImage' && args[0] === game.gameStateManager.blockLayer.canvas);
const bodies = (drawn) => drawn.filter(({ name, args }) => name === 'arc' && args[2] === PLAYER_RADIUS)
    .map(({ x, y }) => ({ x, y }));
const reticle = (drawn) => drawn.find(({ name, args }) => name === 'arc' && args[2] === Constants.RETICLE_RADIUS_PX);
const particles = (drawn) => drawn.filter(({ name, args }) =>
    name === 'fillRect' && args[2] === Constants.KILL_PARTICLE_SIZE_PX);

let reducedMotion;

beforeEach(() => {
    reducedMotion = false;
    window.matchMedia = (query) => ({ matches: reducedMotion && query === '(prefers-reduced-motion: reduce)' });
    sprites.images = {};
});

test('a kill throws particles', (t) => {
    const clock = fakeClock(t);
    const canvas = startGame('p3');
    const killedAt = clock.now;
    kill(playerDied('p2', 'p1', { x: 320, y: 210 }));

    const atStart = particles(frame(canvas, clock, killedAt));
    const { x: shakeX, y: shakeY } = blockLayer(canvas.ctx.drawn);
    const half = Constants.KILL_PARTICLE_SIZE_PX / 2;
    const color = game.gameStateManager.gameObjects.p2.getPlayerColor();
    assert.equal(atStart.length, 12);
    atStart.forEach(({ x, y, fillStyle }) => {
        assert.ok(Math.abs(x - shakeX - (320 - half)) < EPSILON && Math.abs(y - shakeY - (210 - half)) < EPSILON);
        assert.equal(fillStyle, color);
    });

    const meanY = (drawn) => drawn.reduce((sum, { y }) => sum + y, 0) / drawn.length;
    const early = particles(frame(canvas, clock, killedAt + 300));
    const late = particles(frame(canvas, clock, killedAt + 599));
    assert.equal(late.length, 12);
    assert.ok(meanY(late) > meanY(early) && meanY(early) > 210, 'they fall');
    assert.equal(particles(frame(canvas, clock, killedAt + 600)).length, 0);
});

test('a shake moves the world and not the aim', (t) => {
    const clock = fakeClock(t);
    const killedAt = clock.now;
    // The frames after a kill of another player, or after nothing
    const play = (isKill) => {
        clock.now = killedAt;
        const canvas = startGame('p3');
        // As for a player that was not playing before
        game.lastAimSentMs = null;
        browser.dispatch('mousemove', { clientX: 400, clientY: 300 });
        if (isKill) kill(playerDied('p2', 'p1'));
        const frames = [];
        for (let ms = 0; ms <= 300; ms += 10) {
            if (ms === 100) browser.dispatch('mousemove', { clientX: 450, clientY: 350 });
            frames.push({ ms, drawn: frame(canvas, clock, killedAt + ms) });
        }
        return { frames, aims: browser.sent.filter(({ type }) => type === 'ClientState') };
    };

    const still = play(false);
    const shaken = play(true);
    let moved = 0;
    shaken.frames.forEach(({ ms, drawn }, i) => {
        const { x, y } = blockLayer(drawn);
        const distance = Math.hypot(x, y);
        const allowed = Math.max(0, 6 * (1 - ms / 250));
        assert.ok(distance <= allowed + EPSILON, `${distance} px after ${ms} ms`);
        if (distance > 0) moved++;

        // p1 is drawn first, and is not the one that died
        const [body] = bodies(drawn);
        const [stillBody] = bodies(still.frames[i].drawn);
        assert.ok(Math.abs(body.x - stillBody.x - x) < EPSILON, 'players move with the blocks');
        assert.ok(Math.abs(body.y - stillBody.y - y) < EPSILON, 'players move with the blocks');

        // The first thing drawn covers the canvas, whatever moves after it
        const [first] = drawn;
        assert.deepEqual([first.x, first.y, ...first.args.slice(-2)], [0, 0, 800, 800]);

        const stillReticle = reticle(still.frames[i].drawn);
        assert.deepEqual([reticle(drawn).x, reticle(drawn).y], [stillReticle.x, stillReticle.y]);
    });
    assert.ok(moved > 20, 'the world shook');
    assert.ok(shaken.aims.length > 0);
    assert.deepEqual(shaken.aims, still.aims);
});

test('the edges a shake uncovers have the colour of the theme', (t) => {
    const clock = fakeClock(t);
    const canvas = startGame('p3');
    game.gameStateManager.blockLayer.setTheme('desert');
    kill(playerDied('p2', 'p1'));

    const drawn = frame(canvas, clock, clock.now + 20);
    const { x, y } = blockLayer(drawn);
    assert.ok(x !== 0 || y !== 0, 'the world shakes');
    const [first] = drawn;
    assert.equal(first.name, 'fillRect');
    assert.deepEqual(first.args, [0, 0, 800, 800]);
    assert.equal(first.fillStyle, ROOM_THEMES.desert.backdropColor);
});

test('a second kill restarts the shake and does not add to it', (t) => {
    const clock = fakeClock(t);
    const canvas = startGame('p3');
    const killedAt = clock.now;
    const distance = (now) => {
        const { x, y } = blockLayer(frame(canvas, clock, now));
        return Math.hypot(x, y);
    };

    kill(playerDied('p2', 'p1'));
    clock.now = killedAt + 200;
    kill(playerDied('p1', 'p2'));
    assert.ok(Math.abs(distance(killedAt + 200) - 6) < EPSILON, 'as strong as after one kill');
    assert.notEqual(distance(killedAt + 440), 0);
    assert.equal(distance(killedAt + 450), 0);
});

for (const currentPlayerId of ['p1', 'p2']) {
    test(`a hit-pause holds the picture and not the input: ${currentPlayerId === 'p1' ? 'killer' : 'victim'}`, (t) => {
        const clock = fakeClock(t);
        const canvas = startGame(currentPlayerId);
        const killedAt = clock.now;
        browser.dispatch('mousemove', { clientX: 400, clientY: 300 });
        kill(playerDied('p2', 'p1'));

        const held = heldPicture(frame(canvas, clock, killedAt + 5));
        assert.ok(held, 'the first frame after the kill is drawn to a picture');
        const drawnOnPicture = held.ctx.drawn.length;
        assert.equal(bodies(held.ctx.drawn).length > 0, true);

        // Messages, keys and the pointer go on
        browser.sent.length = 0;
        browser.dispatch('keydown', { key: 'd' });
        assert.deepEqual(browser.sent, [{ type: 'Key', payload: { key: 'D', isDown: true } }]);
        update({ objectStates: statesById(playerState('p3', { x: 560 })) });
        browser.dispatch('mousemove', { clientX: 420, clientY: 300 });

        browser.sent.length = 0;
        game.lastAimSentMs = null;
        for (const ms of [20, 40, 59]) {
            const drawn = frame(canvas, clock, killedAt + ms);
            assert.equal(heldPicture(drawn), held, `${ms} ms`);
            assert.deepEqual(bodies(drawn), [], 'nothing of the world is drawn over the picture');
            assert.equal(reticle(drawn).x, 420);
            assert.ok(drawn.some(({ name, args }) => name === 'fillText' && args[0] === ' \u2192 '), 'the kill feed');
        }
        const playerX = currentPlayerId === 'p1' ? 100 : 300;
        assert.deepEqual(browser.sent, [
            { type: 'ClientState', payload: { dir: Math.atan2(300 - 100, 420 - playerX) } },
        ], 'the aim at the moved pointer is sent');
        assert.equal(held.ctx.drawn.length, drawnOnPicture, 'the picture is drawn once');

        const after = frame(canvas, clock, killedAt + 60);
        assert.equal(heldPicture(after), undefined);
        const shakeX = blockLayer(after).x;
        assert.ok(bodies(after).some(({ x }) => Math.abs(x - shakeX - 560) < EPSILON), 'the newest state');
    });
}

test('a hit-pause holds the picture at the resolution of the canvas', (t) => {
    const clock = fakeClock(t);
    t.after(() => { delete window.devicePixelRatio; });
    window.devicePixelRatio = 2;
    const canvas = startGame('p1');
    const killedAt = clock.now;
    kill(playerDied('p2', 'p1'));

    const drawn = frame(canvas, clock, killedAt + 5);
    const held = heldPicture(drawn);
    assert.deepEqual([held.width, held.height], [1600, 1600]);
    const { x: shakeX, y: shakeY } = blockLayer(held.ctx.drawn);
    const [body] = bodies(held.ctx.drawn);
    assert.ok(Math.abs(body.x - shakeX - 2 * 100) < EPSILON && Math.abs(body.y - shakeY - 2 * 100) < EPSILON);
    const copy = drawn.find(({ args }) => args[0] === held);
    assert.deepEqual(copy.args.slice(1), [0, 0, 800, 800]);
});

test('a kill while the canvas is off the page does not stop the game', (t) => {
    const clock = fakeClock(t);
    const canvas = startGame('p1');
    const killedAt = clock.now;
    Object.assign(canvas, { clientWidth: 0, clientHeight: 0 });
    kill(playerDied('p2', 'p1'));
    frame(canvas, clock, killedAt + 10);

    // Back on the page during the same hit-pause
    Object.assign(canvas, { clientWidth: 800, clientHeight: 800 });
    assert.ok(heldPicture(frame(canvas, clock, killedAt + 30)));
});

for (const currentPlayerId of ['p3', 'spectator']) {
    test(`a hit-pause does not stop the game for ${currentPlayerId === 'p3' ? 'another player' : 'a spectator'}`, (t) => {
        const clock = fakeClock(t);
        const canvas = startGame(currentPlayerId);
        const killedAt = clock.now;
        kill(playerDied('p2', 'p1'));
        for (const ms of [0, 30, 59]) {
            const drawn = frame(canvas, clock, killedAt + ms);
            assert.equal(heldPicture(drawn), undefined);
            assert.ok(bodies(drawn).length > 0);
        }
    });
}

test('hit-pauses do not add up, and a later one draws a new picture', (t) => {
    const clock = fakeClock(t);
    const canvas = startGame('p1');
    const killedAt = clock.now;

    kill(playerDied('p2', 'p1'), playerDied('p3', 'p1'));
    assert.ok(heldPicture(frame(canvas, clock, killedAt + 10)));
    clock.now = killedAt + 40;
    kill(playerDied('p3', 'p1'));
    assert.ok(heldPicture(frame(canvas, clock, killedAt + 59)));
    assert.equal(heldPicture(frame(canvas, clock, killedAt + 60)), undefined);

    clock.now = killedAt + 1000;
    kill(playerDied('p2', 'p1'));
    const picture = game.gameStateManager.heldCanvas.ctx;
    picture.drawn = [];
    assert.ok(heldPicture(frame(canvas, clock, killedAt + 1010)));
    assert.ok(picture.drawn.length > 0);
});

test('reduced motion turns off shake and pause', (t) => {
    const clock = fakeClock(t);
    reducedMotion = true;
    const canvas = startGame('p1');
    const killedAt = clock.now;
    kill(playerDied('p2', 'p1'));

    for (const ms of [0, 20, 59, 100]) {
        const drawn = frame(canvas, clock, killedAt + ms);
        assert.equal(heldPicture(drawn), undefined);
        assert.deepEqual([blockLayer(drawn).x, blockLayer(drawn).y], [0, 0]);
        assert.equal(particles(drawn).length, 12, 'the particles stay');
    }
});

test('an arrow quivers when it lands', (t) => {
    const clock = fakeClock(t);
    sprites.images = { items: { sheet: 'items' } };
    const landedAt = clock.now;
    const landed = { x: 100, y: 100, dx: 0, ag: true, dir: undefined };
    // Where the tip is drawn, and how far the arrow is turned from pointing right
    const drawnAt = (arrow, now) => {
        const { ctx } = new FakeCanvas();
        ctx.drawImage = () => { [ctx.cos, ctx.sin, , , ctx.x, ctx.y] = ctx.matrix; };
        arrow.render(ctx, now);
        return { tip: [ctx.x + 20 * ctx.cos, ctx.y + 20 * ctx.sin], angle: Math.atan2(ctx.sin, ctx.cos) };
    };

    const arrow = new ArrowGameObject(arrowState('a', { x: 90, y: 100 }));
    arrow.setServerState(arrowState('a', landed));
    const angles = [];
    for (let ms = 0; ms < 250; ms += 5) {
        const { tip, angle } = drawnAt(arrow, landedAt + ms);
        assert.ok(Math.abs(tip[0] - 120) < EPSILON && Math.abs(tip[1] - 100) < EPSILON, 'the tip stays');
        angles.push(angle);
    }
    const limit = 8 * Math.PI / 180;
    assert.ok(angles.every(angle => Math.abs(angle) <= limit));
    assert.ok(Math.max(...angles) > limit / 2 && Math.min(...angles) < -limit / 4, 'it swings to both sides');

    // A later update of the landed arrow does not start it again
    clock.now = landedAt + 250;
    arrow.setServerState(arrowState('a', landed));
    for (const ms of [250, 270, 400]) assert.equal(drawnAt(arrow, landedAt + ms).angle, 0);

    const seenLanded = new ArrowGameObject(arrowState('b', { ...landed, dir: 0 }));
    seenLanded.setServerState(arrowState('b', landed));
    for (const ms of [250, 270, 290]) assert.equal(drawnAt(seenLanded, landedAt + ms).angle, 0);
});
