import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { sprites } from '../public/Sprites.js';
import { blockState, FakeCanvas, fakeClock, installFakeBrowser, playerState, statesById } from './fake-browser.mjs';

installFakeBrowser();
const { default: game } = await import('../public/GameModule.js');

const WIDTH = 800;
const HEIGHT = 600;
const matchState = (phase, state) => ({
    phase, round: 1, roundsToWin: 3, winnerId: '', winnerName: '',
    scores: [{ playerId: 'p1', name: 'Ann', wins: 0 }, { playerId: 'p2', name: 'Bob', wins: 0 }],
    ...state,
});
const playing = matchState('playing');

let clock, canvas, created;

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
        return element;
    });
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
