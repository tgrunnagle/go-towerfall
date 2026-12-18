import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { sprites } from '../public/Sprites.js';
import { blockState, FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();
const { default: game } = await import('../public/GameModule.js');

const { LAVA_SURFACE_COLOR } = Constants;
const WIDTH = 800;
const HEIGHT = 600;
const matchState = (phase, state) => ({
    phase, round: 1, roundsToWin: 3, winnerId: '', winnerName: '',
    scores: [{ playerId: 'p1', name: 'Ann', wins: 0 }, { playerId: 'p2', name: 'Bob', wins: 0 }],
    ...state,
});
const playing = matchState('playing');
const won = (phase = 'round_over') => matchState(phase, { winnerId: 'p1', winnerName: 'Ann' });
const REPLAY_STARTS_MS = 400;
const REPLAY_ENDS_MS = 2800;

let clock, canvas, created, sounds, reducedMotion;

// The canvases that pictures for a replay are drawn on, in the order they were created
const pictureCanvases = () => created.filter(({ width }) => width === WIDTH / 2);

beforeEach((t) => {
    clock = fakeClock(t);
    sprites.images = {};
    t.mock.method(console, 'log', () => {});
    created = [];
    t.mock.method(document, 'createElement', () => {
        const element = new FakeCanvas();
        created.push(element);
        // What the game's canvas showed when it was copied to this one, and when that was
        const { drawImage } = element.ctx;
        element.ctx.drawImage = (source, ...args) => {
            if (source === canvas) Object.assign(element, { takenMs: clock.now, shows: canvas.ctx.drawn.slice() });
            drawImage.call(element.ctx, source, ...args);
        };
        return element;
    });
    sounds = [];
    t.mock.method(game.gameStateManager.sounds, 'play', (name) => sounds.push(name));
    reducedMotion = false;
    window.matchMedia = () => ({ matches: reducedMotion });
});

const update = (payload) => game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload }) });

// Starts a game as p1, which the room's p2 plays against. Free play without a match
const startGame = (match) => {
    game.cleanupGame();
    canvas = new FakeCanvas(WIDTH, HEIGHT);
    game.initGame(canvas, 'room', 'p1', 'token', WIDTH, HEIGHT);
    game.handleRejoinGameResponse({ success: true, playerId: 'p1' });
    update({ fullUpdate: true, objectStates: statesById(playerState('p1'), playerState('p2', { x: 300 }), blockState('b1', 600, 400)), match });
};

// Draws the frame at a time, and returns what it drew
const frame = (now) => {
    clock.now = now;
    canvas.ctx.drawn = [];
    game.animate(now);
    return canvas.ctx.drawn;
};

// Draws frames for some time after now, as many a second as fps
const play = (ms, fps = 60) => {
    const start = clock.now;
    for (let i = 1; i <= Math.round(ms * fps / 1000); i++) frame(start + i * 1000 / fps);
};

// The picture that a frame shows in place of the world, or undefined
const replayed = (drawn) => drawn.find(({ name, args }) => name === 'drawImage' && args[0].takenMs !== undefined)?.args[0];
const texts = (drawn) => drawn.filter(({ name }) => name === 'fillText').map(({ args }) => args[0]);
// Whether a frame shows the players themselves, told by the body of p2
const showsWorld = (drawn) => drawn.some(({ name, args }) => name === 'arc' && args[2] === 20);

// p1 kills p2, which brings the match to a state
const kill = (match = won(), events = [playerDied('p2', 'p1')]) =>
    update({ fullUpdate: true, objectStates: statesById(playerState('p1'), playerState('p2', { x: 300, dead: true }), blockState('b1', 600, 400)), events, match });

// Draws 60 frames a second for some time after now, and returns the times after now at which
// they showed a replay
const replayTimes = (ms) => {
    const start = clock.now;
    const times = [];
    for (let at = 1000 / 60; at <= ms; at += 1000 / 60) {
        const drawn = frame(start + at);
        const isReplay = Boolean(replayed(drawn));
        assert.equal(texts(drawn).includes('Replay'), isReplay, 'the word is shown with the replay');
        if (isReplay) times.push(at);
    }
    return times;
};

test('the replay shows the lava as it was, also after the kill', () => {
    const LAVA = { startMs: 1000, endMs: 21_000, fromY: 640, toY: -40 };
    startGame(playing);
    update({ simTimeMs: 11_000, objectStates: {}, match: { ...playing, lava: LAVA } });
    play(1500);
    // The strokes of the canvas that the pictures copy show the surface
    const strokes = [];
    const { stroke } = canvas.ctx;
    canvas.ctx.stroke = function () { if (this.strokeStyle === LAVA_SURFACE_COLOR) strokes.push(clock.now); stroke.call(this); };
    const killedAt = clock.now;
    kill(won(), [playerDied('p2', '')]);
    play(2500); // no longer than the replay, after which pictures are taken again

    const afterKill = pictureCanvases().map(({ takenMs }) => takenMs).filter(takenMs => takenMs > killedAt);
    assert.ok(afterKill.length > 5, 'pictures after the kill');
    // In the hit-pause the frames show the world that was drawn when it began
    const pausedUntil = killedAt + 60;
    for (const takenMs of afterKill.filter(ms => ms > pausedUntil)) assert.ok(strokes.includes(takenMs), `${takenMs - killedAt} ms after it`);
    assert.ok(Math.max(...strokes) <= killedAt + 200, 'gone then');
});

test('a winning kill is shown again at half speed', () => {
    for (const phase of ['round_over', 'match_over']) {
        startGame(playing);
        play(2000);
        clock.now += 5; // between two frames
        const killedAt = clock.now;
        kill(won(phase));
        sounds.length = 0;

        let lastMs = -Infinity;
        let shown = 0;
        for (let ms = 10; ms <= 3000; ms += 10) {
            const drawn = frame(killedAt + ms);
            const picture = replayed(drawn);
            assert.equal(Boolean(picture), ms >= REPLAY_STARTS_MS && ms < REPLAY_ENDS_MS, `${ms} ms after the kill`);
            assert.equal(texts(drawn).includes('Replay'), Boolean(picture));
            // Not in the hit-pause, which shows another picture
            if (ms >= 60) assert.equal(showsWorld(drawn), !picture, 'the replay is in place of the world');
            assert.ok(texts(drawn).includes(`Ann wins the ${phase === 'round_over' ? 'round' : 'match'}`));
            if (!picture) continue;

            shown++;
            const takenMs = picture.takenMs - killedAt;
            const wantedMs = -1000 + (ms - REPLAY_STARTS_MS) / 2;
            // The time between two pictures, twice at the start, where the oldest may be gone
            assert.ok(Math.abs(takenMs - wantedMs) <= 2 * 1000 / 60, `${takenMs} ms is shown instead of ${wantedMs}`);
            assert.ok(takenMs >= lastMs, 'in order');
            lastMs = takenMs;

            // It covers the canvas, and everything else is over it
            const [first] = drawn;
            assert.equal(first.args[0], picture);
            assert.deepEqual(first.args.slice(1), [0, 0, WIDTH, HEIGHT]);
            assert.ok(texts(drawn).includes(' \u2192 '), 'the kill feed');
            assert.deepEqual(texts(picture.shows).filter(text => !['p1', 'p2'].includes(text)), [], 'no overlay is in the picture');
        }
        assert.equal(shown, 240);
        assert.deepEqual(sounds, [], 'no sound plays again');
    }
});

test('a winning kill is shown again at half speed: the game goes on', () => {
    startGame(playing);
    play(2000);
    kill();
    assert.ok(replayTimes(1000).length > 0);

    // Messages go on, and the countdown of the next round ends the replay at once
    update({ objectStates: statesById(playerState('p2', { x: 350 })), match: won() });
    assert.ok(replayed(frame(clock.now + 10)));
    const players = statesById(playerState('p1'), playerState('p2', { x: 400 }));
    update({ fullUpdate: true, objectStates: players, simTimeMs: 0, match: matchState('countdown', { round: 2, countdownEndMs: 1800 }) });
    const drawn = frame(clock.now + 10);
    assert.equal(replayed(drawn), undefined);
    assert.ok(showsWorld(drawn));
    assert.ok(texts(drawn).includes('3'));
    play(1790);
    update({ fullUpdate: true, objectStates: players, simTimeMs: 1800, match: matchState('playing', { round: 2 }) });
    assert.deepEqual(replayTimes(3000), []);

    // So does leaving the game
    kill(won('match_over'));
    assert.ok(replayTimes(1000).length > 0);
    game.exitGame();
    startGame(playing);
    assert.deepEqual(replayTimes(3000), []);
});

test('a kill soon after a countdown is shown with its end, without the numbers', () => {
    startGame(matchState('countdown', { countdownEndMs: 1800 }));
    update({ objectStates: {}, simTimeMs: 0, match: matchState('countdown', { countdownEndMs: 1800 }) });
    play(1800);
    const startedAt = clock.now;
    update({ objectStates: {}, simTimeMs: 1800, match: playing });
    play(300);
    const killedAt = clock.now;
    kill();

    const pictures = new Set();
    for (let ms = REPLAY_STARTS_MS; ms < REPLAY_ENDS_MS; ms += 10) pictures.add(replayed(frame(killedAt + ms)));
    assert.ok([...pictures].some(({ takenMs }) => takenMs < startedAt));
    assert.ok([...pictures].some(({ takenMs }) => takenMs > startedAt));
    for (const picture of pictures) assert.deepEqual(texts(picture.shows).filter(text => !['p1', 'p2'].includes(text)), []);
});

test('what shows no replay', () => {
    const none = [
        ['a draw', () => kill(matchState('round_over'))],
        ['a win without a death, because the others left', () => kill(won('match_over'), [])],
        ['a win because the others left, as the winner dies', () => kill(won('match_over'), [playerDied('p1', 'p1')])],
        ['a win of the match by a leave after the round', () => {
            kill(matchState('round_over'));
            kill(won('match_over'));
        }],
        ['a kill that does not end the round', () => kill(playing)],
        ['a kill after the round', () => {
            kill(matchState('round_over'));
            kill();
        }],
        ['reduced motion', () => {
            reducedMotion = true;
            kill();
        }],
    ];
    for (const [name, act] of none) {
        reducedMotion = false;
        startGame(playing);
        play(2000);
        act();
        assert.deepEqual(replayTimes(3000), [], name);
    }

    reducedMotion = false;
    startGame();
    play(2000);
    update({ objectStates: {}, events: [playerDied('p2', 'p1')] });
    assert.deepEqual(replayTimes(3000), [], 'free play');
});

test('what shows no replay: too few pictures', () => {
    const after = (ms, hiddenMs = 0) => {
        startGame(playing);
        play(ms);
        clock.now += hiddenMs;
        kill();
        return replayTimes(3000);
    };
    assert.deepEqual(after(450), []);
    assert.deepEqual(after(2000, 1000), [], 'the page was hidden, so the pictures are old');

    // A shorter one, from the first picture on
    const times = after(700);
    assert.ok(Math.abs(times[0] - REPLAY_STARTS_MS) <= 20);
    assert.ok(Math.abs(times.at(-1) - times[0] - 2 * (700 + 200)) <= 70, `${times.at(-1) - times[0]} ms`);
});

test('what shows no replay: reduced motion from the middle of it on', () => {
    startGame(playing);
    play(2000);
    kill();
    assert.ok(replayTimes(1000).length > 0);
    reducedMotion = true;
    assert.deepEqual(replayTimes(2000), []);
});

test('a replay shows what was drawn', () => {
    const cloaked = (isHidden) => playerState('p2', { x: 300, clk: isHidden });
    startGame(playing);
    update({ objectStates: statesById(cloaked(true)), match: playing });
    play(1500);
    // Its death ends the cloak, so that this client holds where it is from now on
    kill();
    assert.ok(!game.gameStateManager.gameObjects.p2.isHidden());

    const killedAt = clock.now;
    const isBodyShown = ({ shows }) => shows.some(({ name, args }) => name === 'fillText' && args[0] === 'p2');
    let before = 0;
    for (let ms = REPLAY_STARTS_MS; ms < REPLAY_ENDS_MS; ms += 10) {
        const picture = replayed(frame(killedAt + ms));
        if (picture.takenMs > killedAt) continue;
        before++;
        assert.ok(!isBodyShown(picture), `${picture.takenMs - killedAt} ms after the kill`);
        assert.ok(texts(picture.shows).includes('p1'));
    }
    assert.ok(before > 150);
});

// How many canvases the game holds for pictures, used or not
const heldCanvases = () => {
    const { pictures, spareCanvases } = game.gameStateManager.replay;
    return pictures.length + spareCanvases.length;
};

for (const fps of [60, 144]) {
    test(`pictures for the replay are used again: ${fps} frames a second`, () => {
        startGame(playing);
        play(60_000, fps);

        const { pictures } = game.gameStateManager.replay;
        assert.ok(pictureCanvases().length <= 72, `${pictureCanvases().length} canvases`);
        assert.ok(pictureCanvases().every(({ width, height }) => width === 400 && height === 300));
        assert.equal(new Set(pictures.map(picture => picture.canvas)).size, pictures.length);
        // Each picture stands for the 60th of a second from when it was drawn
        const covered = pictures.at(-1).atMs - pictures[0].atMs + 1000 / 60;
        assert.ok(covered > 1200 - 1000 / fps, `${covered} ms`);

        game.exitGame();
        assert.equal(heldCanvases(), 0);
    });
}

test('pictures for the replay are used again: none without a match', () => {
    startGame();
    play(2000);
    assert.equal(pictureCanvases().length, 0);

    // The next room may be in free play
    startGame(playing);
    play(2000);
    assert.ok(heldCanvases() > 0);
    game.handleRejoinGameResponse({ success: true, playerId: 'p1' });
    assert.equal(heldCanvases(), 0);
});

test("pictures for the replay are used again: none after the browser's Back button", () => {
    startGame(playing);
    play(2000);
    Object.assign(canvas, { clientWidth: 0, clientHeight: 0 }); // the canvas leaves the page, without a cleanup
    play(100);
    assert.equal(heldCanvases(), 0);
});

test("a team's win is shown again", () => {
    // p1 and p3 play p2 and p4, of whom p4 is dead already
    const teamMatch = (phase, state) => matchState(phase, {
        scores: [
            { playerId: 'p1', name: 'Ann', team: 1, wins: 0 }, { playerId: 'p2', name: 'Bob', team: 2, wins: 0 },
            { playerId: 'p3', name: 'Cy', team: 1, wins: 0 }, { playerId: 'p4', name: 'Dee', team: 2, wins: 0 },
        ],
        ...state,
    });
    const teamWon = (phase = 'round_over') => teamMatch(phase, { winnerTeam: 1 });
    const cases = [
        { name: 'the last of the other team killed', act: () => kill(teamWon()), want: true },
        { name: 'the match won by a kill', act: () => kill(teamWon('match_over')), want: true },
        { name: 'the last of the other team killed as a winner dies too', act: () => kill(teamWon(), [playerDied('p3', 'p2'), playerDied('p2', 'p1')]), want: true },
        { name: 'a draw', act: () => kill(teamMatch('round_over'), [playerDied('p2', 'p1'), playerDied('p1', 'p2')]), want: false },
        { name: 'a win because the other team left', act: () => kill(teamWon('match_over'), []), want: false },
        { name: 'a win because the other team left, as a winner dies', act: () => kill(teamWon('match_over'), [playerDied('p3', 'p3')]), want: false },
        { name: 'a kill that does not end the round', act: () => kill(teamMatch('playing')), want: false },
    ];
    for (const { name, act, want } of cases) {
        reducedMotion = false;
        startGame(teamMatch('playing'));
        play(2000);
        act();
        assert.equal(replayTimes(3000).length > 0, want, name);
    }
});
