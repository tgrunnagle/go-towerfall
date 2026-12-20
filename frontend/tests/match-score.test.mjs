import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { playerColor, teamColor } from '../public/game_objects/PlayerGameObject.js';
import { AWARD_TITLES, drawMatchScore } from '../public/MatchScore.js';
import { sprites } from '../public/Sprites.js';
import { FakeCanvas, FakeContext, fakeClock, installFakeBrowser, playerDied, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

beforeEach(() => { sprites.images = {}; });

const LONG_NAME = 'A name longer than 16';

const managerWith = (match, seq = 1) => {
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.handleGameStateUpdate({ seq, fullUpdate: true, objectStates: statesById(playerState('p1'), playerState('p2')), match });
    return manager;
};
const matchState = (phase, state) => ({
    phase, round: 1, roundsToWin: 3, winnerId: '', winnerName: '',
    scores: [{ playerId: 'p1', name: 'Ann', wins: 2 }, { playerId: 'p2', name: LONG_NAME, wins: 0 }],
    ...state,
});

// The texts drawn at the horizontal centre, from the top: {text, color}
const centredTexts = (manager) => {
    const { ctx } = new FakeCanvas();
    manager.render(ctx, performance.now());
    return ctx.drawn
        .filter(({ name, x, y }) => name === 'fillText' && x === 400 && y < 100)
        .map(({ args, fillStyle }) => ({ text: args[0], color: fillStyle }));
};

test('the score shows each player in its colour, and how the round ended', () => {
    const cases = [
        { phase: 'waiting', status: 'Waiting for a second player' },
        { phase: 'countdown', status: null },
        { phase: 'playing', status: null },
        { phase: 'round_over', winnerName: 'Ann', status: 'Ann wins the round' },
        { phase: 'round_over', winnerName: '', status: 'Draw' },
        { phase: 'match_over', winnerName: LONG_NAME, status: 'A name longer th wins the match' },
    ];
    for (const { phase, winnerName = '', status } of cases) {
        const manager = managerWith(matchState(phase, { winnerName }));
        const color = (id) => manager.gameObjects[id].getPlayerColor();
        assert.deepEqual(centredTexts(manager), [
            { text: 'Ann  2', color: color('p1') },
            { text: 'A name longer th  0', color: color('p2') },
            ...(status ? [{ text: status, color: '#FFFFFF' }] : []),
        ], phase);
    }
});

test('a pause names the winner of the match, and only the game master at work once the teams changed', () => {
    for (const { winnerName, status } of [
        { winnerName: 'Ann', status: ['Ann wins the match', Constants.PAUSED_STATUS] },
        { winnerName: '', status: [Constants.PAUSED_STATUS] },
    ]) {
        const texts = centredTexts(managerWith(matchState('paused', { winnerName }))).map(({ text }) => text);
        assert.deepEqual(texts.slice(2), status, `winner ${JSON.stringify(winnerName)}`);
    }
});

test('with teams the score shows each team in its colour, and which won', () => {
    // Ann and Cy play Bob, of a long name, and Dee, at 2 to 0
    const players = statesById(
        playerState('p1', { team: 1 }), playerState('p2', { team: 2 }), playerState('p3', { team: 1 }), playerState('p4', { team: 2 }));
    const teamMatch = (phase, state) => matchState(phase, {
        scores: [
            { playerId: 'p1', name: 'Ann', team: 1, wins: 2 }, { playerId: 'p2', name: LONG_NAME, team: 2, wins: 0 },
            { playerId: 'p3', name: 'Cy', team: 1, wins: 2 }, { playerId: 'p4', name: 'Dee', team: 2, wins: 0 },
        ],
        ...state,
    });
    const cases = [
        { phase: 'playing', status: null },
        { phase: 'round_over', winnerTeam: 1, status: 'Orange wins the round' },
        { phase: 'round_over', status: 'Draw' },
        { phase: 'match_over', winnerTeam: 2, status: 'Blue wins the match' },
    ];
    for (const { phase, winnerTeam, status } of cases) {
        const manager = new GameStateManager();
        manager.setCanvasSize(800, 600);
        manager.handleGameStateUpdate({ seq: 1, fullUpdate: true, objectStates: players, match: teamMatch(phase, { winnerTeam }) });
        const color = (id) => manager.gameObjects[id].getPlayerColor();
        assert.equal(color('p1'), teamColor(1), 'a player has the colour of its team');
        assert.equal(color('p3'), color('p1'));
        assert.equal(color('p4'), color('p2'));
        assert.notEqual(color('p1'), color('p2'));
        assert.deepEqual(centredTexts(manager), [
            { text: 'Ann, Cy  2', color: teamColor(1) },
            { text: 'A name longer th, Dee  0', color: teamColor(2) },
            ...(status ? [{ text: status, color: '#FFFFFF' }] : []),
        ], phase);
    }
});

test('with teams the awards are in the colour of the team, and a big team takes more lines', () => {
    const scores = Array.from({ length: 10 }, (_, i) => ({ playerId: `p${i}`, name: `N${i}`, team: i % 2 === 0 ? 1 : 2, wins: 1 }));
    const match = matchState('match_over', {
        winnerTeam: 1, scores, awards: [{ kind: 'shots', playerId: 'p3', name: 'N3', count: 4 }, { kind: 'catches', playerId: 'gone', name: 'Cy', count: 2 }],
    });
    const ctx = new FakeContext(new FakeCanvas(800, 600));
    drawMatchScore(ctx, match, 400, Constants.OVERLAY_MARGIN_PX);
    const lines = ctx.drawn.filter(({ name }) => name === 'fillText').map(({ args, fillStyle }) => ({ text: args[0], color: fillStyle }));
    assert.deepEqual(lines, [
        { text: 'N0, N2, N4, N6  1', color: teamColor(1) },
        { text: 'N8', color: teamColor(1) },
        { text: 'N1, N3, N5, N7  1', color: teamColor(2) },
        { text: 'N9', color: teamColor(2) },
        { text: 'Orange wins the match', color: '#FFFFFF' },
        { text: 'Trigger-happy  N3  4', color: teamColor(2) },
        { text: 'Best catcher  Cy  2', color: playerColor('gone') }, // left the room
    ]);
});

test('free play shows no score, also after a match', () => {
    assert.deepEqual(centredTexts(managerWith(undefined)), []);

    const manager = managerWith(matchState('playing'));
    assert.equal(centredTexts(manager).length, 2);
    manager.startUpdateOrder(); // joined another room
    assert.deepEqual(centredTexts(manager), []);
});

test('the awards of a match', async (t) => {
    const award = (kind, playerId, name, count) => ({ kind, playerId, name, count });
    const awards = [
        award('catches', 'p1', 'Ann', 3),
        award('stomps', 'p2', LONG_NAME, 1),
        award('cartwheels', 'p1', 'Ann', 9),
        award('shots', 'p1', 'Ann', 12),
        award('dashes', 'p2', LONG_NAME, 20),
        award('self_kills', 'gone', 'Cy', 2),
    ];
    // The texts drawn at the horizontal centre, from the top, below the scores and the status
    const awardTexts = (manager) => {
        const { ctx } = new FakeCanvas(800, 600);
        manager.render(ctx, performance.now());
        return ctx.drawn
            .filter(({ name, x }) => name === 'fillText' && x === 400)
            .slice(3)
            .map(({ args, fillStyle }) => ({ text: args[0], color: fillStyle }));
    };

    await t.test('each kind the client knows has its title, in the order sent, in the colour of its player', () => {
        const manager = managerWith(matchState('match_over', { winnerName: 'Ann', awards }));
        const color = (id) => manager.gameObjects[id].getPlayerColor();
        assert.deepEqual(awardTexts(manager), [
            { text: 'Best catcher  Ann  3', color: color('p1') },
            { text: 'Head stomper  A name longer th  1', color: color('p2') },
            { text: 'Trigger-happy  Ann  12', color: color('p1') },
            { text: 'Always dashing  A name longer th  20', color: color('p2') },
            { text: 'Own worst enemy  Cy  2', color: playerColor('gone') }, // left the room
        ]);
    });

    await t.test('every kind the server gives has a title', () => {
        assert.deepEqual(Object.keys(AWARD_TITLES), ['catches', 'stomps', 'shots', 'dashes', 'self_kills']);
        for (const title of Object.values(AWARD_TITLES)) assert.ok(title.length > 0);
    });

    await t.test('an unknown kind draws nothing, and no awards draw no lines', () => {
        for (const only of [[award('cartwheels', 'p1', 'Ann', 9)], [], undefined]) {
            const manager = managerWith(matchState('match_over', { winnerName: 'Ann', awards: only }));
            assert.deepEqual(awardTexts(manager), [], JSON.stringify(only));
        }
    });

    await t.test('five awards and 16 players fit on the canvas', () => {
        const scores = Array.from({ length: 16 }, (_, i) => ({ playerId: `player-${i}`, name: `${LONG_NAME} ${i}`, wins: 10 }));
        const longest = (kind) => award(kind, 'player-0', `${LONG_NAME} 0`, 99999);
        const match = matchState('match_over', {
            winnerName: LONG_NAME, scores, awards: Object.keys(AWARD_TITLES).map(longest),
        });
        const ctx = new FakeContext(new FakeCanvas(800, 600));
        const bottom = drawMatchScore(ctx, match, 400, Constants.OVERLAY_MARGIN_PX);
        const [box] = ctx.drawn.filter(({ name }) => name === 'fillRect');
        const [, , width, height] = box.args;
        assert.equal(ctx.drawn.filter(({ name }) => name === 'fillText').length, 16 + 1 + 5);
        assert.ok(bottom <= 600, `the box ends at ${bottom}`);
        assert.equal(box.y + height, bottom);
        assert.ok(box.x >= 0 && box.x + width <= 800, `the box spans ${box.x} to ${box.x + width}`);
    });
});

test('an older message does not change the score', () => {
    const manager = managerWith(matchState('round_over'), 5);
    const receive = (seq, phase) => {
        manager.handleGameStateUpdate({ seq, objectStates: {}, match: matchState(phase) });
        return manager.match.phase;
    };
    assert.equal(receive(4, 'playing'), 'round_over');
    assert.equal(receive(6, 'playing'), 'playing');
});

test('the death animation ends when the player lives again', (t) => {
    const clock = fakeClock(t);
    const start = clock.now;
    const manager = managerWith(undefined);
    const setDead = (dead, events) => manager.handleGameStateUpdate({
        objectStates: statesById(playerState('p1', { dead })), events,
    });
    // How often p1 is drawn in one frame, living or blinking, told by the name above it.
    // The kill feed shows the name elsewhere
    const bodies = (now) => {
        const { ctx } = new FakeCanvas();
        manager.render(ctx, now);
        return ctx.drawn.filter(({ name, args, x }) => name === 'fillText' && args[0] === 'p1' && x === 100).length;
    };
    const blinks = (from, until) => {
        let count = 0;
        for (let now = from; now < until; now += 50) count += bodies(now);
        return count;
    };

    setDead(true, [playerDied('p1', 'p2')]);
    assert.ok(blinks(start + 100, start + 1900) > 5, 'blinks until the round restarts');
    setDead(false);
    for (let now = start + 2000; now < start + 3500; now += 50) {
        assert.equal(bodies(now), 1, 'the living player alone is drawn');
    }

    const secondDeath = start + 5000;
    clock.now = secondDeath;
    setDead(true, [playerDied('p1', 'p2')]);
    assert.ok(blinks(secondDeath + 2500, secondDeath + 3000) > 0, 'blinks for 3 s in free play');
    assert.equal(blinks(secondDeath + 3000, secondDeath + 4900), 0);
});

test('a countdown shows the step of its end time', (t) => {
    const clock = fakeClock(t);
    // The server's clock reads 50 s when the countdown ends. The client's is another one
    const END_MS = 50_000;
    const start = clock.now;
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    const sounds = t.mock.method(manager.sounds, 'play', () => {});
    let seq = 0;
    const receive = (phase, simTimeMs, round = 1) => manager.handleGameStateUpdate({
        seq: ++seq, simTimeMs, objectStates: statesById(playerState('p1'), playerState('p2')),
        match: matchState(phase, { round, ...(phase === 'countdown' && { countdownEndMs: END_MS }) }),
    });
    // The text in the middle of the canvas at this time after the start, and the sounds of that frame
    const frame = (afterMs) => {
        clock.now = start + afterMs;
        sounds.mock.resetCalls();
        const { ctx } = new FakeCanvas();
        manager.render(ctx, clock.now);
        const shown = ctx.drawn.filter(({ name, x, y }) => name === 'fillText' && x === 400 && y === 300).map(({ args }) => args[0]);
        return [shown, sounds.mock.calls.map(({ arguments: [name] }) => name)];
    };

    // The first update comes 1 s into the 1.8 s
    receive('countdown', END_MS - 800);
    assert.deepEqual(frame(0), [['2'], ['countdown']]);
    assert.equal(centredTexts(manager).length, 2, 'the score stays');
    assert.deepEqual(frame(199), [['2'], []], 'one sound per step');
    assert.deepEqual(frame(200), [['1'], ['countdown']]);

    // An update that was held up for 300 ms does not turn it back
    clock.now = start + 250;
    receive('countdown', END_MS - 850);
    assert.deepEqual(frame(250), [['1'], []]);

    assert.deepEqual(frame(799), [['1'], []]);
    assert.deepEqual(frame(800), [['Go!'], ['go']]);
    receive('playing', END_MS + 20);
    assert.deepEqual(frame(1299), [['Go!'], []]);
    assert.deepEqual(frame(1300), [[], []]);

    receive('round_over', END_MS + 3000);
    assert.deepEqual(frame(2000), [[], []]);
});

test('a countdown starts at 3, again in each round, and ends with the phase', (t) => {
    const clock = fakeClock(t);
    const manager = new GameStateManager();
    let seq = 0;
    const receive = (phase, leftMs, endMs) => manager.handleGameStateUpdate({
        seq: ++seq, simTimeMs: endMs - leftMs, objectStates: {}, match: matchState(phase, phase === 'countdown' ? { countdownEndMs: endMs } : {}),
    });
    const shown = () => manager.countdown.step(clock.now);
    assert.equal(shown(), null);
    receive('playing', 0, 1800);
    assert.equal(shown(), null, 'joined after the countdown');

    receive('countdown', 1800, 5000);
    assert.equal(shown(), '3');
    clock.now += 600;
    assert.equal(shown(), '2');
    receive('playing', 0, 5000);
    assert.equal(shown(), 'Go!', 'the players can act');
    clock.now += 400;
    receive('playing', -400, 5000);
    clock.now += 100;
    assert.equal(shown(), null, 'later updates do not start it again');

    receive('countdown', 1800, 60_000);
    assert.equal(shown(), '3', 'the next round');
    receive('match_over', 0, 60_000);
    assert.equal(shown(), null, 'a player left');

    receive('countdown', 1800, 90_000);
    manager.startUpdateOrder();
    assert.equal(shown(), null, 'joined another room');
});
