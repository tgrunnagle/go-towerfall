import assert from 'node:assert/strict';
import { test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import { canSwitchTeam } from '../public/TeamSwitch.js';
import { FakeCanvas } from './fake-browser.mjs';
import { loadGameWithInput, PLAYER_ID, playerUpdate } from './fake-game.mjs';

const switchMessage = { type: 'SwitchTeam', payload: {} };

// A match with teams in a phase, where the current player and 'mate' are of team 1 and 'foe' of
// team 2, unless scores says otherwise
const teamMatch = (phase, scores = [
    { playerId: PLAYER_ID, name: 'Me', team: 1, wins: 0 },
    { playerId: 'mate', name: 'Mate', team: 1, wins: 0 },
    { playerId: 'foe', name: 'Foe', team: 2, wins: 0 },
]) => ({ phase, round: 1, roundsToWin: 3, winnerId: '', winnerName: '', scores });

const alone = [{ playerId: PLAYER_ID, name: 'Me', team: 1, wins: 0 }, { playerId: 'foe', name: 'Foe', team: 2, wins: 0 }];

test('who may switch teams, and when', () => {
    const cases = [
        { name: 'waiting', match: teamMatch('waiting'), want: true },
        { name: 'in the countdown', match: teamMatch('countdown'), want: true },
        { name: 'while a round is played', match: teamMatch('playing'), want: false },
        { name: 'after a round', match: teamMatch('round_over'), want: true },
        { name: 'after the match', match: teamMatch('match_over'), want: true },
        { name: 'while paused', match: teamMatch('paused'), want: true },
        { name: 'the last of its team while paused', match: teamMatch('paused', alone), want: false },
        { name: 'the last of its team in the countdown', match: teamMatch('countdown', alone), want: false },
        { name: 'the last of its team while waiting', match: teamMatch('waiting', alone), want: true },
        { name: 'without teams', match: teamMatch('countdown', [{ playerId: PLAYER_ID, name: 'Me', wins: 0 }]), want: false },
        { name: 'free play', match: undefined, want: false },
        { name: 'a spectator, in no score', match: teamMatch('countdown', alone.slice(1)), want: false },
    ];
    for (const { name, match, want } of cases) {
        assert.equal(canSwitchTeam(match, PLAYER_ID), want, name);
    }
});

// Draws a frame with the real render, and returns its texts
const shownTexts = (manager) => {
    const canvas = new FakeCanvas(800, 600);
    globalThis.document.createElement = () => new FakeCanvas();
    sprites.images = {};
    GameStateManager.prototype.render.call(manager, canvas.ctx, performance.now());
    return canvas.ctx.drawn.filter(({ name }) => name === 'fillText').map(({ args, y }) => ({ text: args[0], y }));
};

test('T switches teams while the player may, and a hint says so', async (t) => {
    const { game, press, sent } = await loadGameWithInput(t);
    const manager = game.gameStateManager;
    manager.setCanvasSize(800, 600);
    let seq = 0;
    const receive = (match) => manager.handleGameStateUpdate({ seq: ++seq, ...playerUpdate({ team: 1 }), match });
    const hint = () => shownTexts(manager).filter(({ text }) => text === Constants.TEAM_SWITCH_HINT);

    receive(teamMatch('countdown'));
    const [shown] = hint();
    assert.ok(shown && shown.y > 500, 'the hint is at the bottom');
    press('t');
    assert.deepEqual(sent(), [switchMessage]);
    press('T');
    assert.deepEqual(sent(), [switchMessage], 'in either case');
    press('t', { repeat: true });
    press('t', { ctrlKey: true });
    assert.deepEqual(sent(), [], 'a repeat or a shortcut sends nothing');

    receive(teamMatch('playing'));
    assert.deepEqual(hint(), [], 'no hint while a round is played');
    press('t');
    assert.deepEqual(sent(), [], 'nor a switch');

    receive(teamMatch('round_over', alone));
    assert.deepEqual(hint(), [], 'the last of a team cannot switch');
    press('t');
    assert.deepEqual(sent(), []);

    receive(teamMatch('paused'));
    assert.equal(hint().length, 1, 'the hint shows during the pause');
    press('t');
    assert.deepEqual(sent(), [switchMessage], 'and T switches');

    receive(teamMatch('round_over'));
    press('t', { target: { closest: () => ({}) } });
    assert.deepEqual(sent(), [], 'typed into a field');
});
