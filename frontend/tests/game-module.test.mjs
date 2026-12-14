import assert from 'node:assert/strict';
import { test } from 'node:test';

import { installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

const gameState = (seq, ...ids) => ({
    type: 'GameState',
    payload: { seq, fullUpdate: true, objectStates: statesById(...ids.map(id => playerState(id))) },
});
const rejoined = (success) => ({ type: 'RejoinGameResponse', payload: { success, playerId: 'p2' } });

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
