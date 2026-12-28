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
    const update = (seq, fullUpdate, gameMasterId, gameMasterName = gameMasterId) => ({
        type: 'GameState',
        payload: { seq, fullUpdate, gameMasterId, gameMasterName, objectStates: statesById(playerState('p1'), playerState('p2')) },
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
    // A spectator has no player state, so its name is only in the update itself
    assert.deepEqual(shownAfter(update(5, true, 'watcher', 'Carol')), { id: 'watcher', name: 'Carol', isYou: false });
    // The page heard of each change once
    assert.deepEqual(shown, [
        { id: 'p1', name: 'p1', isYou: false },
        { id: 'p2', name: 'p2', isYou: true },
        null,
        { id: 'watcher', name: 'Carol', isYou: false },
    ]);

    shownAfter(update(6, true, 'p1'));
    game.cleanupGame();
    assert.equal(game.gameMaster, null);
});

test('the newest full update says whether this person spectates', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const heard = [];
    game.options.onSpectatorChange = (isSpectator) => heard.push(isSpectator);
    // p2 is the person at this page
    const roleAfter = (seq, fullUpdate, ...ids) => {
        const objectStates = statesById(...ids.map(id => playerState(id)));
        game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload: { seq, fullUpdate, objectStates } }) });
        return game.isSpectator;
    };
    const rejoin = () => game.handleMessage({ data: JSON.stringify(rejoined(true)) });

    rejoin();
    assert.equal(game.isSpectator, null, 'unknown before the first full update');
    assert.equal(roleAfter(1, false, 'p1'), null, 'an update that is not full does not say');
    assert.equal(roleAfter(2, true, 'p1', 'p2'), false);
    assert.equal(roleAfter(3, false, 'p1'), false, 'an update that is not full leaves out who did not change');
    assert.equal(roleAfter(5, true, 'p1'), true);
    assert.equal(roleAfter(4, true, 'p1', 'p2'), true, 'a full update older than the last one');
    assert.equal(roleAfter(6, true, 'p1', 'p2'), false);
    assert.equal(roleAfter(5, true, 'p1'), false, 'a full update older than the last one');

    // After a lost connection the order starts over, and the role stays until a full update names it
    rejoin();
    assert.equal(game.isSpectator, false);
    assert.equal(roleAfter(1, true, 'p1'), true);
    rejoin();
    assert.equal(game.isSpectator, true);
    assert.equal(roleAfter(1, true, 'p1', 'p2'), false);
    // The page heard of each change once
    assert.deepEqual(heard, [false, true, false, true, false]);

    game.cleanupGame();
    assert.equal(game.isSpectator, null, 'leaving forgets it');
});

test('a switch of the role asks for the other one, and the item vote of a new spectator goes', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const sent = [];
    t.mock.method(game, 'sendMessage', (type, payload) => sent.push({ type, payload }));
    const { itemVote } = game.gameStateManager;
    const update = (seq, ...ids) => game.handleMessage({ data: JSON.stringify(gameState(seq, ...ids)) });

    game.handleMessage({ data: JSON.stringify(rejoined(true)) });
    game.switchRole();
    assert.deepEqual(sent, [], 'nothing before the role is known');

    update(1, 'p1', 'p2');
    itemVote.choose('bomb');
    game.switchRole();
    assert.equal(itemVote.chosen, 'bomb');
    update(2, 'p1');
    assert.equal(itemVote.chosen, null);
    game.switchRole();
    assert.deepEqual(sent, [
        { type: 'SetSpectator', payload: { isSpectator: true } },
        { type: 'SetSpectator', payload: { isSpectator: false } },
    ]);
    game.cleanupGame();
});

test('the newest full update says who is on which team, and none in a room without teams', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const shown = [];
    game.options.onTeamsChange = (teams) => shown.push(teams);
    const score = (playerId, team) => ({ playerId, name: playerId.toUpperCase(), team, wins: 0 });
    const update = (seq, fullUpdate, match) => ({
        type: 'GameState',
        payload: { seq, fullUpdate, match, objectStates: statesById(playerState('p1'), playerState('p2')) },
    });
    const teamsAfter = (message) => {
        game.handleMessage({ data: JSON.stringify(message) });
        return game.teams;
    };
    const match = (...scores) => ({ phase: 'countdown', round: 1, roundsToWin: 3, scores });

    game.handleMessage({ data: JSON.stringify(rejoined(true)) });
    const first = [{ playerId: 'p1', name: 'P1', team: 1 }, { playerId: 'p2', name: 'P2', team: 2 }];
    assert.deepEqual(teamsAfter(update(1, true, match(score('p1', 1), score('p2', 2)))), first);
    // Only a full update says it
    assert.deepEqual(teamsAfter(update(2, false, match(score('p1', 2), score('p2', 2)))), first);
    const moved = [{ playerId: 'p1', name: 'P1', team: 2 }, { playerId: 'p2', name: 'P2', team: 2 }];
    assert.deepEqual(teamsAfter(update(3, true, match(score('p1', 2), score('p2', 2)))), moved);
    // A full update older than the last one applied may be out of date
    assert.deepEqual(teamsAfter(update(2, true, match(score('p1', 1), score('p2', 2)))), moved);
    // The same teams again tell the page nothing
    teamsAfter(update(4, true, match(score('p1', 2), score('p2', 2))));
    // A match without teams, and free play
    assert.equal(teamsAfter(update(5, true, match({ playerId: 'p1', name: 'P1', wins: 0 }))), null);
    teamsAfter(update(6, true, match(score('p1', 1))));
    assert.equal(teamsAfter(update(7, true, undefined)), null);
    assert.deepEqual(shown, [first, moved, null, [{ playerId: 'p1', name: 'P1', team: 1 }], null]);

    // With the team of one whose switch waits for the next round
    assert.deepEqual(teamsAfter(update(8, true, match({ ...score('p1', 1), nextTeam: 2 }))),
        [{ playerId: 'p1', name: 'P1', team: 1, nextTeam: 2 }]);
    game.cleanupGame();
    assert.equal(game.teams, null);
});
