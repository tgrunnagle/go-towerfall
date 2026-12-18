import assert from 'node:assert/strict';
import { test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock } from './fake-browser.mjs';
import { itemVoteMessage, loadGameWithInput, PLAYER_ID, VOTE_KINDS, voteUpdate } from './fake-game.mjs';

// Draws a frame of the game's state with the real render, and returns what it drew
const drawFrame = (manager, timestamp) => {
    const canvas = new FakeCanvas(800, 600);
    globalThis.document.createElement = () => new FakeCanvas();
    sprites.images = {};
    GameStateManager.prototype.render.call(manager, canvas.ctx, timestamp);
    return canvas.ctx.drawn;
};

const texts = (drawn) => drawn.filter(({ name }) => name === 'fillText').map(({ args }) => args[0]);

// The slots of the row: the boxes of its size, left to right
const slots = (drawn) => drawn
    .filter(({ name, args: [, , w, h] }) => name === 'fillRect' && w === Constants.ITEM_VOTE_SLOT_PX && h === Constants.ITEM_VOTE_SLOT_PX)
    .map(({ x, y }) => ({ x, y }));

// The candidates' keys in the row, and the title with the seconds left
const rowTexts = (drawn) => texts(drawn).filter(text => /^[123]$/.test(text) || String(text).startsWith(Constants.ITEM_VOTE_TITLE));

test('only the dead can vote', async (t) => {
    const clock = fakeClock(t);
    const { game, press, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    manager.setCanvasSize(800, 600);

    // Alive, it sees no row, and its keys send nothing
    manager.handleGameStateUpdate(voteUpdate({ seq: 1, dead: false }));
    assert.deepEqual(slots(drawFrame(manager, clock.now)), [], 'a living player sees no row');
    ['1', '2', '3'].forEach(key => press(key));
    assert.deepEqual(sent(), [], 'the keys of a living player send nothing');

    // Dead, it sees the candidates at the bottom of the canvas with the keys and the time left
    manager.handleGameStateUpdate(voteUpdate({ seq: 2, dead: true }));
    const drawn = drawFrame(manager, clock.now + 2400);
    const row = slots(drawn);
    assert.equal(row.length, 3);
    assert.ok(row.every(({ y }) => y === 600 - Constants.OVERLAY_MARGIN_PX - Constants.ITEM_VOTE_SLOT_PX), 'at the bottom');
    assert.ok(row[0].x < row[1].x && row[1].x < row[2].x, 'in a row');
    assert.equal((row[0].x + row[2].x + Constants.ITEM_VOTE_SLOT_PX) / 2, 400, 'centred');
    assert.deepEqual(rowTexts(drawn), [`${Constants.ITEM_VOTE_TITLE}  8`, '1', '2', '3']);

    press('2');
    assert.deepEqual(sent(), [itemVoteMessage(VOTE_KINDS[1])]);
    press('2', { repeat: true });
    press('4');
    press('0');
    assert.deepEqual(sent(), [], 'a repeat and other keys send nothing');
    press('3');
    assert.deepEqual(sent(), [itemVoteMessage(VOTE_KINDS[2])], 'another key votes again');

    // Its choice is marked
    const marks = drawFrame(manager, clock.now).filter(({ name }) => name === 'strokeRect');
    assert.equal(marks.length, 1);
    assert.equal(marks[0].x, row[2].x);

    // Alive again, the row goes and the keys send nothing
    manager.handleGameStateUpdate(voteUpdate({ seq: 3, dead: false }));
    assert.deepEqual(slots(drawFrame(manager, clock.now)), [], 'the row goes when the player lives again');
    press('1');
    assert.deepEqual(sent(), []);
});

test('the row goes when the vote ends', async (t) => {
    const clock = fakeClock(t);
    const { game, press, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    manager.setCanvasSize(800, 600);
    manager.handleGameStateUpdate(voteUpdate({ seq: 1, dead: true }));

    assert.equal(slots(drawFrame(manager, clock.now + 9_999)).length, 3);
    clock.now += 10_000;
    assert.deepEqual(slots(drawFrame(manager, clock.now)), [], 'at the time the item is due');
    press('1');
    assert.deepEqual(sent(), [], 'too late to vote');

    // The item dropped, and the update says the vote is over
    clock.now -= 10_000;
    manager.handleGameStateUpdate(voteUpdate({ seq: 2, dead: true, itemVote: null }));
    assert.deepEqual(slots(drawFrame(manager, clock.now)), []);
    press('1');
    assert.deepEqual(sent(), []);
});

test('the vote on the next item starts without a choice', async (t) => {
    const clock = fakeClock(t);
    const { game, press, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    manager.setCanvasSize(800, 600);
    manager.handleGameStateUpdate(voteUpdate({ seq: 1, dead: true }));
    press('1');
    assert.deepEqual(sent(), [itemVoteMessage(VOTE_KINDS[0])]);

    // An update that took longer to arrive leaves the choice and the earlier end alone
    clock.now += 500;
    manager.handleGameStateUpdate(voteUpdate({ seq: 2, dead: true }));
    assert.equal(manager.itemVote.chosen, VOTE_KINDS[0]);
    assert.equal(slots(drawFrame(manager, clock.now + 9_499)).length, 3);
    assert.deepEqual(slots(drawFrame(manager, clock.now + 9_500)), []);

    const next = { kinds: ['mine', 'ghost', 'magnet'], endMs: 90_000 };
    manager.handleGameStateUpdate(voteUpdate({ seq: 3, dead: true, itemVote: next }));
    assert.equal(manager.itemVote.chosen, null);
    assert.equal(drawFrame(manager, clock.now).filter(({ name }) => name === 'strokeRect').length, 0, 'nothing is marked');
    press('3');
    assert.deepEqual(sent(), [itemVoteMessage('magnet')]);
});

test('a spectator sees the row without keys', async (t) => {
    const clock = fakeClock(t);
    const { game } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    manager.setCanvasSize(800, 600);
    manager.setCurrentPlayerObjectId('spectator-1');
    manager.handleGameStateUpdate(voteUpdate({ seq: 1, dead: false }));
    assert.ok(PLAYER_ID in manager.gameObjects, 'it sees the player');

    const drawn = drawFrame(manager, clock.now);
    assert.equal(slots(drawn).length, 3);
    assert.deepEqual(rowTexts(drawn), [`${Constants.ITEM_VOTE_TITLE}  10`]);
    assert.equal(manager.itemVoteKind(0, clock.now), null, 'it cannot vote');
});

test('a key votes only on its own, in the game', async (t) => {
    const { game, press, sent } = await loadGameWithInput(t);
    game.gameStateManager.handleGameStateUpdate(voteUpdate({ seq: 1, dead: true }));
    const field = (tag) => ({ closest: (selector) => (selector.split(', ').includes(tag) ? {} : null) });

    for (const modifier of ['ctrlKey', 'metaKey', 'altKey']) {
        press('1', { [modifier]: true });
        assert.deepEqual(sent(), [], `with ${modifier}`);
    }
    for (const tag of ['input', 'select', 'textarea']) {
        press('1', { target: field(tag) });
        assert.deepEqual(sent(), [], `typed into a ${tag}`);
    }
    press('1', { target: field('div') });
    assert.deepEqual(sent(), [itemVoteMessage(VOTE_KINDS[0])], 'pressed on the page');

    // The browser's Back button leaves the game without a cleanup
    game.canvas.isConnected = false;
    press('2');
    assert.deepEqual(sent(), [], 'with the game off the page');
});
