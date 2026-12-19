import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { CROWN_HEIGHT_PX, CROWN_WIDTH_PX, crownedIds, matchLeader } from '../public/Crown.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { FRAMES, sprites } from '../public/Sprites.js';
import { FakeCanvas, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();

const loadSheets = (...sheets) => sheets.forEach(sheet => { sprites.images[sheet] = { sheet }; });

beforeEach(() => {
    sprites.images = {};
    sprites.reset();
    loadSheets('player', 'items', 'crown');
});

// Ann and Bob stand apart, at the height of PLAYER_Y. Ann is the current player
const PLAYER_Y = 400;
const players = (annState, bobState) => statesById(
    playerState('ann', { name: 'Ann', x: 200, y: PLAYER_Y, rad: 20, ...annState }),
    playerState('bob', { name: 'Bob', x: 600, y: PLAYER_Y, rad: 20, ...bobState }));
const matchState = (annWins, bobWins, phase = 'playing') => ({
    phase, round: annWins + bobWins + 1, roundsToWin: 3, winnerId: '', winnerName: '',
    scores: [{ playerId: 'ann', name: 'Ann', wins: annWins }, { playerId: 'bob', name: 'Bob', wins: bobWins }],
});

const managerWith = (match, annState, bobState) => {
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.setCurrentPlayerObjectId('ann');
    manager.handleGameStateUpdate({ seq: 1, fullUpdate: true, objectStates: players(annState, bobState), match });
    return manager;
};

// Where the crown sprite was drawn, as {x, y} of its top left corner, from the top
const crownsDrawn = (manager) => {
    const { ctx } = new FakeCanvas();
    manager.render(ctx, performance.now());
    return ctx.drawn
        .filter(({ name, args }) => name === 'drawImage' && args[0]?.sheet === 'crown')
        .map(({ args, x, y }) => {
            const { x: frameX, y: frameY, w, h } = FRAMES.crown;
            assert.deepEqual(args.slice(1, 5), [frameX, frameY, w, h], 'the whole crown frame');
            assert.deepEqual(args.slice(7), [CROWN_WIDTH_PX, CROWN_HEIGHT_PX]);
            return { x, y };
        })
        .sort((a, b) => a.y - b.y);
};

// The left edge of the line of the score with a text, which is centred on the canvas at 8 px a character
const scoreLineLeft = (text) => 400 - text.length * 8 / 2;

test('the winner of a round wears the crown', () => {
    // Bob won the first round, which Ann, the current player, sees
    const manager = managerWith(matchState(0, 1, 'round_over'));
    const [inScore, overHead] = crownsDrawn(manager);

    // Left of Bob's line of the score, the second one, in its middle
    const lineMiddle = Constants.OVERLAY_MARGIN_PX + Constants.MATCH_SCORE_PADDING_PX
        + 1.5 * Constants.MATCH_SCORE_LINE_HEIGHT_PX;
    assert.deepEqual(inScore, {
        x: scoreLineLeft('Bob  1') - Constants.CROWN_GAP_PX - CROWN_WIDTH_PX,
        y: lineMiddle - CROWN_HEIGHT_PX / 2,
    });
    // Centred above Bob's head, over his arrow icons, which are 32 px above the top of his circle
    assert.deepEqual(overHead, { x: 600 - CROWN_WIDTH_PX / 2, y: PLAYER_Y - 20 - 32 - Constants.CROWN_GAP_PX - CROWN_HEIGHT_PX });

    // The current player's crown is above its marker, which is 46 px above the top of its circle
    const [, overAnn] = crownsDrawn(managerWith(matchState(2, 1)));
    assert.deepEqual(overAnn, { x: 200 - CROWN_WIDTH_PX / 2, y: PLAYER_Y - 20 - 46 - Constants.CROWN_GAP_PX - CROWN_HEIGHT_PX });
});

test('the crown goes to whoever leads now', () => {
    const manager = managerWith(matchState(1, 0));
    assert.equal(crownsDrawn(manager)[1].x, 200 - CROWN_WIDTH_PX / 2);

    manager.handleGameStateUpdate({ seq: 2, objectStates: {}, match: matchState(1, 2) });
    assert.equal(crownsDrawn(manager)[1].x, 600 - CROWN_WIDTH_PX / 2);

    manager.handleGameStateUpdate({ seq: 3, objectStates: {}, match: matchState(0, 0, 'countdown') });
    assert.deepEqual(crownsDrawn(manager), [], 'a new match');
});

test('who wears the crown', () => {
    const cases = [
        { name: 'one player with the most wins', scores: [['a', 2], ['b', 1], ['c', 0]], leader: 'a' },
        { name: 'the most wins after the first', scores: [['a', 0], ['b', 1], ['c', 1], ['d', 3]], leader: 'd' },
        { name: 'a tie for the most wins', scores: [['a', 2], ['b', 2], ['c', 0]], leader: null },
        { name: 'a tie below the most wins', scores: [['a', 1], ['b', 1], ['c', 2]], leader: 'c' },
        { name: 'no wins', scores: [['a', 0], ['b', 0]], leader: null },
        { name: 'nobody in the match', scores: [], leader: null },
    ];
    for (const { name, scores, leader } of cases) {
        const match = { phase: 'playing', scores: scores.map(([playerId, wins]) => ({ playerId, name: playerId, wins })) };
        assert.equal(matchLeader(match), leader, name);
    }
    assert.equal(matchLeader(null), null, 'free play');

    assert.deepEqual(crownsDrawn(managerWith(matchState(1, 1))), [], 'a tie');
    assert.deepEqual(crownsDrawn(managerWith(matchState(0, 0))), [], 'no wins');
    assert.deepEqual(crownsDrawn(managerWith(undefined)), [], 'free play');

    // A cloak hides Bob from Ann: the score still crowns him, but nothing shows where he is
    const hidden = { clk: true, llut: 'shimmer', fx: { cloak: 6000 } };
    const crowns = crownsDrawn(managerWith(matchState(0, 2), {}, hidden));
    assert.equal(crowns.length, 1);
    assert.ok(crowns[0].y < 100, 'only the one in the score');
});

test('the crown is a plain shape until its sheet loads', () => {
    sprites.images = {};
    const manager = managerWith(matchState(0, 1));
    const { ctx } = new FakeCanvas();
    const fills = [];
    ctx.fill = () => fills.push(ctx.fillStyle);
    manager.render(ctx, performance.now());
    assert.equal(fills.filter(color => color === Constants.CROWN_PLAIN_COLOR).length, 2, 'in the score and over the head');
    assert.equal(ctx.drawn.filter(({ name, args }) => name === 'drawImage' && args[0]?.sheet).length, 0, 'no sprite');
});

test('a team wears the crown', () => {
    // Ann and Cy play Bob and Dee, at 2 to 0. Ann is the current player
    const teamMatch = (team1Wins, team2Wins) => ({
        phase: 'playing', round: team1Wins + team2Wins + 1, roundsToWin: 3, winnerId: '', winnerName: '',
        scores: [
            { playerId: 'ann', name: 'Ann', team: 1, wins: team1Wins }, { playerId: 'bob', name: 'Bob', team: 2, wins: team2Wins },
            { playerId: 'cy', name: 'Cy', team: 1, wins: team1Wins }, { playerId: 'dee', name: 'Dee', team: 2, wins: team2Wins },
        ],
    });
    const objectStates = statesById(
        playerState('ann', { name: 'Ann', x: 100, y: PLAYER_Y, rad: 20, team: 1 }),
        playerState('bob', { name: 'Bob', x: 300, y: PLAYER_Y, rad: 20, team: 2 }),
        playerState('cy', { name: 'Cy', x: 500, y: PLAYER_Y, rad: 20, team: 1 }),
        playerState('dee', { name: 'Dee', x: 700, y: PLAYER_Y, rad: 20, team: 2 }));
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 600);
    manager.setCurrentPlayerObjectId('ann');
    manager.handleGameStateUpdate({ seq: 1, fullUpdate: true, objectStates, match: teamMatch(2, 0) });

    const [inScore, ...overHeads] = crownsDrawn(manager);
    // Left of the line of team 1, the first one, in its middle
    const lineMiddle = Constants.OVERLAY_MARGIN_PX + Constants.MATCH_SCORE_PADDING_PX + 0.5 * Constants.MATCH_SCORE_LINE_HEIGHT_PX;
    assert.deepEqual(inScore, {
        x: scoreLineLeft('Ann, Cy  2') - Constants.CROWN_GAP_PX - CROWN_WIDTH_PX,
        y: lineMiddle - CROWN_HEIGHT_PX / 2,
    });
    assert.deepEqual(overHeads.map(({ x }) => x + CROWN_WIDTH_PX / 2).sort((a, b) => a - b), [100, 500], 'over Ann and Cy');

    assert.equal(matchLeader(teamMatch(2, 0)), 'team 1');
    assert.equal(matchLeader(teamMatch(1, 3)), 'team 2');
    assert.equal(matchLeader(teamMatch(1, 1)), null, 'a tie');
    assert.deepEqual([...crownedIds(teamMatch(0, 1))], ['bob', 'dee']);
    manager.handleGameStateUpdate({ seq: 2, objectStates: {}, match: teamMatch(1, 1) });
    assert.deepEqual(crownsDrawn(manager), [], 'nobody leads a tie');
});

test('a full update without match, as after a switch to free play, takes the score, the crowns, the lava, the countdown and the vote away', () => {
    const lava = { startMs: 0, endMs: 20_000, fromY: 640, toY: -40 };
    const manager = managerWith({ ...matchState(2, 1, 'countdown'), countdownEndMs: 2_000 });
    manager.handleGameStateUpdate({ seq: 2, simTimeMs: 1_000, objectStates: {}, match: { ...matchState(2, 1, 'countdown'), countdownEndMs: 2_000 } });
    assert.notEqual(manager.countdown.simEndMs, null);
    manager.handleGameStateUpdate({ seq: 3, simTimeMs: 2_500, objectStates: {}, match: { ...matchState(2, 1), lava, itemVote: { kinds: ['bomb', 'shield'], endMs: 5_000 } } });
    assert.notEqual(manager.lava.course, null);
    assert.notEqual(manager.itemVote.kinds, null);
    assert.equal(crownsDrawn(manager).length, 2);

    // An older full update without match changes nothing, nor does one that is not full
    manager.handleGameStateUpdate({ seq: 1, fullUpdate: true, objectStates: players() });
    manager.handleGameStateUpdate({ seq: 4, objectStates: {} });
    assert.notEqual(manager.match, null);

    manager.handleGameStateUpdate({ seq: 5, fullUpdate: true, objectStates: players() });
    assert.equal(manager.match, null);
    assert.equal(manager.lava.course, null);
    assert.equal(manager.countdown.simEndMs, null);
    assert.equal(manager.itemVote.kinds, null);
    assert.deepEqual(crownsDrawn(manager), []);

    // A match that comes back is shown again
    manager.handleGameStateUpdate({ seq: 6, fullUpdate: true, objectStates: players(), match: matchState(0, 0, 'countdown') });
    assert.equal(manager.match.phase, 'countdown');
});
