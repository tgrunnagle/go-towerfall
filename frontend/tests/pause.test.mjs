import assert from 'node:assert/strict';
import { test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { pauseKeyAction } from '../public/Pause.js';
import { sprites } from '../public/Sprites.js';
import { FakeCanvas, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';
import { loadGameWithInput, PLAYER_ID, playerUpdate } from './fake-game.mjs';

const matchIn = (phase) => ({
    phase, round: 1, roundsToWin: 1, winnerId: PLAYER_ID, winnerName: 'Me',
    scores: [{ playerId: PLAYER_ID, name: 'Me', wins: 1 }, { playerId: 'foe', name: 'Foe', wins: 0 }],
});

test('what O does, and for whom', () => {
    const cases = [
        { name: 'the game master at the end of a match', match: matchIn('match_over'), isGameMaster: true, want: 'pause' },
        { name: 'the game master during the pause', match: matchIn('paused'), isGameMaster: true, want: 'resume' },
        { name: 'the game master in another phase', match: matchIn('round_over'), isGameMaster: true, want: null },
        { name: 'the game master in free play', match: null, isGameMaster: true, want: null },
        { name: 'another player at the end of a match', match: matchIn('match_over'), isGameMaster: false, want: null },
        { name: 'another player during the pause', match: matchIn('paused'), isGameMaster: false, want: null },
    ];
    for (const { name, match, isGameMaster, want } of cases) {
        assert.equal(pauseKeyAction(match, isGameMaster), want, name);
    }
});

// The texts of a frame drawn with the real render, with their heights
const shownTexts = (manager) => {
    const canvas = new FakeCanvas(800, 600);
    globalThis.document.createElement = () => new FakeCanvas();
    sprites.images = {};
    GameStateManager.prototype.render.call(manager, canvas.ctx, performance.now());
    return canvas.ctx.drawn.filter(({ name }) => name === 'fillText').map(({ args, y }) => ({ text: args[0], y }));
};

test('O tells the page to pause and resume for the game master only, which a hint tells at the end of a match', async (t) => {
    const { game, press } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    manager.setCanvasSize(800, 600);
    const actions = [];
    game.options.onPauseKey = (action) => actions.push(action);
    let seq = 0;
    const receive = (match) => manager.handleGameStateUpdate({ seq: ++seq, ...playerUpdate({}), match });
    const hint = () => shownTexts(manager).filter(({ text }) => text === Constants.PAUSE_HINT);

    receive(matchIn('match_over'));
    press('o');
    assert.deepEqual(actions, [], 'O does nothing for a player that is not the game master');
    assert.deepEqual(hint(), [], 'nor does it see the hint');

    game.setGameMaster({ id: PLAYER_ID, name: 'Me', isYou: true });
    const [shown] = hint();
    assert.ok(shown && shown.y > 500, 'the game master sees the hint at the bottom');
    press('o');
    press('O', { repeat: true });
    press('o', { ctrlKey: true });
    press('o', { target: { closest: () => ({}) } });
    assert.deepEqual(actions.splice(0), ['pause'], 'once, not for a repeat, a shortcut or a key typed into a field');

    receive(matchIn('paused'));
    assert.deepEqual(hint(), [], 'no hint during the pause');
    press('O');
    assert.deepEqual(actions.splice(0), ['resume']);

    receive(matchIn('playing'));
    press('o');
    assert.deepEqual(actions, [], 'O does nothing while a round is played');
});

test('the page hears of a new phase, new settings and settings that wait, once each', async (t) => {
    installFakeBrowser();
    t.mock.method(console, 'log', () => {});
    const { default: game } = await import('../public/GameModule.js');
    const heard = [];
    game.options.onRoomStateChange = (roomState) => heard.push(roomState);
    const players = statesById(playerState('p1'), playerState('p2'));
    const settings = { roundsToWin: 3, mapRotation: false, suddenDeath: false, itemDrops: false };
    game.handleGameStateUpdate({ seq: 1, fullUpdate: true, objectStates: players, settings, match: matchIn('playing') });
    game.handleGameStateUpdate({ seq: 2, fullUpdate: false, objectStates: {}, match: matchIn('playing') });
    game.handleGameStateUpdate({ seq: 3, fullUpdate: true, objectStates: players, settings: { ...settings }, match: matchIn('paused') });
    const changed = { ...settings, disabledFeatures: ['spikes'] };
    game.handleGameStateUpdate({ seq: 4, fullUpdate: true, objectStates: players, settings: changed, match: matchIn('paused') });
    const pendingSettings = { ...changed, suddenDeath: true };
    game.handleGameStateUpdate({ seq: 5, fullUpdate: true, objectStates: players, settings: changed, pendingSettings, match: matchIn('paused') });
    game.handleGameStateUpdate({ seq: 6, fullUpdate: false, objectStates: {}, match: matchIn('paused') });
    game.handleGameStateUpdate({ seq: 7, fullUpdate: true, objectStates: players, settings: changed, match: matchIn('paused') });
    assert.deepEqual(heard, [
        { settings, pendingSettings: null, phase: 'playing' },
        { settings, pendingSettings: null, phase: 'paused' },
        { settings: changed, pendingSettings: null, phase: 'paused' },
        { settings: changed, pendingSettings, phase: 'paused' },
        { settings: changed, pendingSettings: null, phase: 'paused' },
    ]);
    game.cleanupGame();
    assert.deepEqual(heard.at(-1), { settings: null, pendingSettings: null, phase: null });
});

test('the score says that the game master is changing the settings during the pause, below the winner', () => {
    installFakeBrowser();
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.handleGameStateUpdate({ seq: 1, fullUpdate: true, objectStates: statesById(playerState(PLAYER_ID), playerState('foe')), match: matchIn('paused') });
    const texts = shownTexts(manager).map(({ text }) => text);
    const winner = texts.indexOf('Me wins the match');
    assert.ok(winner >= 0, 'the winner stays');
    assert.equal(texts[winner + 1], Constants.PAUSED_STATUS);
});
