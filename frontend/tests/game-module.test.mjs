import assert from 'node:assert/strict';
import { test } from 'node:test';

import { installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

const gameState = (seq, ...ids) => ({
    type: 'GameState',
    payload: { seq, fullUpdate: true, objectStates: statesById(...ids.map(id => playerState(id))) },
});
const rejoined = (success, mapTheme) => ({ type: 'RejoinGameResponse', payload: { success, playerId: 'p2', mapTheme } });

test('a rejoin starts the order of updates over, a failed one does not', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const heldAfter = (...messages) => {
        messages.forEach(message => game.handleMessage({ data: JSON.stringify(message) }));
        return Object.keys(game.gameStateManager.gameObjects);
    };

    assert.deepEqual(heldAfter(gameState(100, 'p1')), ['p1']);
    assert.deepEqual(heldAfter(rejoined(false), gameState(1, 'p2')), ['p1']);
    assert.deepEqual(heldAfter(rejoined(true), gameState(1, 'p2')), ['p2']);
});

test('a rejoin sets the theme of the room, and leaving forgets it', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const { blockLayer } = game.gameStateManager;

    game.handleMessage({ data: JSON.stringify(rejoined(true, 'cavern')) });
    assert.equal(blockLayer.theme, 'cavern');
    game.cleanupGame();
    assert.equal(blockLayer.theme, null);
});

test('the newest full update says who the game master is, and other updates leave it as it is', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const shown = [];
    game.options.onGameMasterChange = (gameMaster) => shown.push(gameMaster);
    const update = (seq, fullUpdate, gameMasterId) => ({
        type: 'GameState',
        payload: { seq, fullUpdate, gameMasterId, objectStates: statesById(playerState('p1'), playerState('p2')) },
    });
    const shownAfter = (message) => {
        game.handleMessage({ data: JSON.stringify(message) });
        return game.gameMaster;
    };

    game.handleMessage({ data: JSON.stringify(rejoined(true)) });
    assert.deepEqual(shownAfter(update(1, true, 'p1')), { id: 'p1', name: 'p1', isYou: false });
    // An update that is not full has no gameMasterId, and changes nothing
    assert.deepEqual(shownAfter(update(2, false)), { id: 'p1', name: 'p1', isYou: false });
    assert.deepEqual(shownAfter(update(3, true, 'p2')), { id: 'p2', name: 'p2', isYou: true });
    // A full update older than the last one applied may be out of date
    assert.deepEqual(shownAfter(update(2, true, 'p1')), { id: 'p2', name: 'p2', isYou: true });
    assert.equal(shownAfter(update(4, true)), null);
    // The page heard of each change once
    assert.deepEqual(shown, [
        { id: 'p1', name: 'p1', isYou: false },
        { id: 'p2', name: 'p2', isYou: true },
        null,
    ]);

    shownAfter(update(5, true, 'p1'));
    game.cleanupGame();
    assert.equal(game.gameMaster, null);
});
