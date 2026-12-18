import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { JumpPadGameObject, SpikesGameObject } from '../public/game_objects/TileGameObject.js';
import { ART_SCALE, FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

let manager, canvas, clock, played;

beforeEach((t) => {
    clock = fakeClock(t);
    canvas = new FakeCanvas(800, 600);
    manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.setCurrentPlayerObjectId('me');
    played = [];
    manager.sounds.play = (name, isOwn) => played.push([name, isOwn]);
    // The tiles sheet, and no other
    sprites.images = { tiles: { width: 110, height: 60 } };
    sprites.reset();
});

const tile = (id, objectType, x, y) => ({ id, objectType, x, y, w: 20, h: 20 });
const PADS = [tile('pad-1', 'jump_pad', 200, 480), tile('pad-2', 'jump_pad', 580, 480)];
const SPIKES = tile('spikes-1', 'spikes', 360, 480);

const fullUpdate = (...states) => manager.handleGameStateUpdate({
    seq: 1, fullUpdate: true, mapTheme: 'castle', objectStates: statesById(...states),
});
const padUsed = (objectID, x, y) => manager.handleGameStateUpdate({
    seq: 2, objectStates: {}, events: [{ type: 'jump_pad_used', data: { objectID, x, y } }],
});

// The tile frames drawn at a place, by name
const tilesAt = (x, y, ms = 0) => {
    canvas.ctx.drawn = [];
    manager.render(canvas.ctx, clock.now + ms);
    return canvas.ctx.drawn
        .filter(call => call.name === 'drawImage' && call.args[0] === sprites.images.tiles && call.x === x && call.y === y)
        .map(({ args }) => Object.keys(FRAMES).find(name => FRAMES[name].sheet === 'tiles'
            && FRAMES[name].x === args[1] && FRAMES[name].y === args[2]));
};

test('pads and spikes are drawn with the tiles of the theme, each in its cell', () => {
    fullUpdate(...PADS, SPIKES, playerState('me', { x: 100, y: 100 }));
    assert.ok(manager.gameObjects['pad-1'] instanceof JumpPadGameObject);
    assert.ok(manager.gameObjects['spikes-1'] instanceof SpikesGameObject);
    assert.deepEqual(tilesAt(200, 480), ['castleJumpPad']);
    assert.deepEqual(tilesAt(580, 480), ['castleJumpPad']);
    assert.deepEqual(tilesAt(360, 480), ['castleSpikes']);
    // A tile is 10 art pixels, a cell
    assert.equal(FRAMES.castleSpikes.w * ART_SCALE, Constants.BLOCK_CELL_PX);
});

test('a jump pad that throws somebody opens, the one the event names only, and sounds once', () => {
    fullUpdate(...PADS, SPIKES, playerState('me'), playerState('other'));

    padUsed('other', 580, 480);
    assert.deepEqual(tilesAt(580, 480), ['castleJumpPadUp']);
    assert.deepEqual(tilesAt(200, 480), ['castleJumpPad']);
    assert.deepEqual(played, [['jumpPad', false]]);
    // And closes again
    assert.deepEqual(tilesAt(580, 480, Constants.JUMP_PAD_OPEN_MS), ['castleJumpPad']);
    assert.deepEqual(played, [['jumpPad', false]], 'drawing plays nothing more');

    played.length = 0;
    padUsed('me', 200, 480);
    assert.deepEqual(tilesAt(200, 480), ['castleJumpPadUp']);
    assert.deepEqual(played, [['jumpPad', true]]);
});

test('an event of a pad the client does not hold still sounds, and opens no pad', () => {
    fullUpdate(...PADS, playerState('me'));
    padUsed('me', 20, 20);
    assert.deepEqual(played, [['jumpPad', true]]);
    assert.deepEqual(tilesAt(200, 480), ['castleJumpPad']);
    assert.deepEqual(tilesAt(580, 480), ['castleJumpPad']);
});

test('without the sheet, pads and spikes are plain shapes, and the plate springs up', () => {
    sprites.images = {};
    fullUpdate(PADS[0], SPIKES, playerState('me'));
    const plates = (ms = 0) => {
        canvas.ctx.drawn = [];
        manager.render(canvas.ctx, clock.now + ms);
        return canvas.ctx.drawn.filter(call => call.name === 'fillRect' && call.fillStyle === Constants.JUMP_PAD_PLAIN_COLOR)
            .map(({ y }) => y);
    };
    assert.deepEqual(plates(), [486]);
    padUsed('me', 200, 480);
    assert.deepEqual(plates(), [480]);
});

test('a death in spikes names the spikes in the kill feed', () => {
    fullUpdate(playerState('me'), playerState('Ann'));
    const death = playerDied('Ann', '');
    death.data.cause = 'spikes';
    manager.handleGameStateUpdate({ seq: 2, objectStates: {}, events: [death] });
    canvas.ctx.drawn = [];
    manager.killFeed.render(canvas.ctx, clock.now, 800, 0);
    const texts = canvas.ctx.drawn.filter(call => call.name === 'fillText').map(({ args, fillStyle }) => [args[0], fillStyle]);
    assert.deepEqual(texts[0], ['Spikes', Constants.SPIKES_COLOR]);
    assert.equal(texts.map(([text]) => text).join(''), 'Spikes \u2192 Ann');
});
