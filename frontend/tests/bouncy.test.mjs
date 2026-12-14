import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const item = { id: 'item', objectType: 'item', x: 300, y: 200, rad: 12, kind: 'bouncy' };

let manager, canvas, clock, played;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas();
    manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.setCurrentPlayerObjectId('me');
    played = [];
    manager.sounds.play = (name, isOwn) => played.push([name, isOwn]);
    sprites.images = {};
    sprites.reset();
});

const update = (...states) => manager.handleGameStateUpdate({ objectStates: statesById(...states) });
const draw = () => {
    canvas.ctx.drawn = [];
    manager.render(canvas.ctx, clock.now);
    return canvas.ctx.drawn;
};

test('the bouncy item, its holder and its arrow are drawn with sprites', () => {
    sprites.images = { items: { width: 64, height: 48 }, player: { width: 100, height: 40 } };
    const framesDrawn = (frame) => draw().filter(({ name, args }) => name === 'drawImage'
        && args[0] === sprites.images.items && args[1] === FRAMES[frame].x && args[2] === FRAMES[frame].y).length;

    update(playerState('me', { x: 100, ac: 2, itm: 'bouncy' }), item, arrowState('a', { kind: 'bouncy' }));
    for (const frame of ['bouncy', 'bouncyIcon', 'bouncyArrow']) assert.equal(framesDrawn(frame), 1, frame);
    assert.equal(FRAMES.bouncyArrow.w, FRAMES.arrow.w, 'as long as the hitbox');

    // Landed, it is an ordinary arrow
    update(arrowState('a', { kind: '', ag: true, bnc: 3 }));
    assert.equal(framesDrawn('bouncyArrow'), 0);
    assert.equal(framesDrawn('arrow'), 1);
});

test('the bouncy item, its holder and its arrow are drawn without sprites', (t) => {
    let fills = [];
    t.mock.method(canvas.ctx, 'fill', () => fills.push(canvas.ctx.fillStyle));
    const ballsDrawn = () => {
        fills = [];
        draw();
        return fills.filter(colour => colour === Constants.BOUNCY_PLAIN_COLOR).length;
    };

    update(playerState('me', { x: 100, ac: 2 }), item);
    assert.equal(ballsDrawn(), 1, 'the item');
    update(playerState('me', { x: 100, ac: 2, itm: 'bouncy' }));
    assert.equal(ballsDrawn(), 2, 'and its holder');
    update(arrowState('a', { kind: 'bouncy' }));
    assert.equal(ballsDrawn(), 3, 'and its arrow');
});

test('each bounce plays a sound, and the landing its own', () => {
    for (const own of ['me', 'other']) {
        const isOwn = own === 'me';
        const arrow = (state) => arrowState(own, { own, kind: 'bouncy', ...state });
        const soundsOf = (state) => {
            played = [];
            update(arrow(state));
            return played;
        };
        assert.deepEqual(soundsOf({}), [], 'a new arrow');
        assert.deepEqual(soundsOf({ bnc: 1 }), [['bounce', isOwn]]);
        assert.deepEqual(soundsOf({ bnc: 1 }), [], 'no new bounce');
        assert.deepEqual(soundsOf({ bnc: 3 }), [['bounce', isOwn]], 'two bounces in one update');
        assert.deepEqual(soundsOf({ bnc: 3, ag: true, kind: '' }), [['landing', isOwn]]);
    }
});

test('an arrow that bounced and landed in one update lies the way it landed', () => {
    update(arrowState('a', { kind: 'bouncy', dir: 0 }));
    update(arrowState('a', { kind: '', ag: true, bnc: 3, dir: Math.PI / 2 }));
    assert.equal(manager.gameObjects.a.flightDir, Math.PI / 2);
    assert.deepEqual(played, [['bounce', false], ['landing', false]]);
});
