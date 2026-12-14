import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import { FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById } from './fake-browser.mjs';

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

test('free play shows no score, also after a match', () => {
    assert.deepEqual(centredTexts(managerWith(undefined)), []);

    const manager = managerWith(matchState('playing'));
    assert.equal(centredTexts(manager).length, 2);
    manager.startUpdateOrder(); // joined another room
    assert.deepEqual(centredTexts(manager), []);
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
