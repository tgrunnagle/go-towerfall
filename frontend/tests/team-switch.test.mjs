import assert from 'node:assert/strict';
import { test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import { canSwitchTeam } from '../public/TeamSwitch.js';
import { FakeCanvas, installFakeBrowser } from './fake-browser.mjs';
import { loadGameWithInput, managerWithPlayer, PLAYER_ID, playerUpdate, VOTE_KINDS, voteUpdate } from './fake-game.mjs';

const switchMessage = { type: 'SwitchTeam', payload: {} };

// A match with teams in a phase, where the current player and 'mate' are of team 1 and 'foe' of
// team 2, unless scores says otherwise
const teamMatch = (phase, scores = [
    { playerId: PLAYER_ID, name: 'Me', team: 1, wins: 0 },
    { playerId: 'mate', name: 'Mate', team: 1, wins: 0 },
    { playerId: 'foe', name: 'Foe', team: 2, wins: 0 },
]) => ({ phase, round: 1, roundsToWin: 3, winnerId: '', winnerName: '', scores });

const alone = [{ playerId: PLAYER_ID, name: 'Me', team: 1, wins: 0 }, { playerId: 'foe', name: 'Foe', team: 2, wins: 0 }];

// The current player, and its mate, go to team 2 at the next round
const queued = teamMatch('playing').scores.map(score => (score.playerId === PLAYER_ID ? { ...score, nextTeam: 2 } : score));
const mateLeaves = teamMatch('playing').scores.map(score => (score.playerId === 'mate' ? { ...score, nextTeam: 2 } : score));

test('who may switch teams, and when', () => {
    const cases = [
        { name: 'waiting', match: teamMatch('waiting'), want: true },
        { name: 'in the countdown', match: teamMatch('countdown'), want: true },
        { name: 'while a round is played', match: teamMatch('playing'), want: true },
        { name: 'the last of its team while a round is played', match: teamMatch('playing', alone), want: false },
        { name: 'the last of its team in the next round', match: teamMatch('playing', mateLeaves), want: false },
        { name: 'back from a team with others in the next round', match: teamMatch('playing', queued), want: true },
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

// Draws a frame with the real render, and returns what it drew
const drawFrame = (manager) => {
    const canvas = new FakeCanvas(800, 600);
    globalThis.document.createElement = () => new FakeCanvas();
    sprites.images = {};
    GameStateManager.prototype.render.call(manager, canvas.ctx, performance.now());
    return canvas.ctx.drawn;
};

// The texts of a frame
const textsOf = (drawn) => drawn.filter(({ name }) => name === 'fillText').map(({ args, y }) => ({ text: args[0], y }));
const shownTexts = (manager) => textsOf(drawFrame(manager));

test('the item vote of a dead player is above the hint', (t) => {
    installFakeBrowser();
    t.mock.method(performance, 'now', () => 1000);
    const manager = managerWithPlayer();
    manager.setCanvasSize(800, 600);
    const update = voteUpdate({ seq: 1, dead: true });
    manager.handleGameStateUpdate({ ...update, match: { ...update.match, scores: teamMatch('playing').scores } });

    const drawn = drawFrame(manager);
    const size = Constants.ITEM_VOTE_SLOT_PX;
    const slots = drawn.filter(({ name, args }) => name === 'fillRect' && args[2] === size && args[3] === size);
    assert.equal(slots.length, VOTE_KINDS.length, 'the vote is open');
    const hint = textsOf(drawn).find(({ text }) => text === Constants.TEAM_SWITCH_NEXT_ROUND_HINT);
    const hintHeight = Constants.MATCH_SCORE_LINE_HEIGHT_PX + 2 * Constants.MATCH_SCORE_PADDING_PX;
    for (const slot of slots) assert.ok(slot.y + size <= hint.y - hintHeight / 2, `the slot at ${slot.y} covers the hint at ${hint.y}`);
});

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

    const texts = () => shownTexts(manager).map(({ text }) => text);
    receive(teamMatch('playing'));
    assert.ok(!texts().some(text => text?.startsWith('Press T')), 'no hint over the floor of a living player');
    press('t');
    assert.deepEqual(sent(), [switchMessage], 'but T switches for the next round');
    receive(teamMatch('playing', queued));
    assert.ok(texts().includes('You join Blue next round'));
    press('t');
    assert.deepEqual(sent(), [switchMessage], 'and T again takes it back');
    receive(teamMatch('round_over', queued));
    assert.ok(texts().includes(Constants.TEAM_STAY_HINT));

    const receiveDead = (match) => manager.handleGameStateUpdate({ seq: ++seq, ...playerUpdate({ team: 1, dead: true }), match });
    receiveDead(teamMatch('playing'));
    assert.ok(texts().includes(Constants.TEAM_SWITCH_NEXT_ROUND_HINT), 'a dead player sees the hint');
    receive(teamMatch('playing'));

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
