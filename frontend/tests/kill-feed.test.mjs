import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { GameStateManager } from '../public/GameStateManager.js';
import { sprites } from '../public/Sprites.js';
import {
    arrowState, FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById,
} from './fake-browser.mjs';

installFakeBrowser();

beforeEach(() => { sprites.images = {}; });

// A manager that holds a player for each name, with the name as its ID
const managerWith = (...names) => {
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    manager.handleGameStateUpdate({ fullUpdate: true, objectStates: statesById(...names.map(name => playerState(name))) });
    return manager;
};
const kill = (manager, ...events) => manager.handleGameStateUpdate({ objectStates: {}, events });

// The lines of the feed as drawn, from the top: {text, colors, top, right}
const feedLines = (manager, now) => {
    const { ctx } = new FakeCanvas();
    manager.render(ctx, now);
    const arrowAt = ctx.drawn.flatMap(({ name, args }, i) => name === 'fillText' && args[0] === ' \u2192 ' ? [i] : []);
    return arrowAt.map(i => {
        const [box, ...parts] = ctx.drawn.slice(i - 2, i + 2);
        return {
            text: parts.map(({ args }) => args[0]).join(''),
            colors: parts.map(({ fillStyle }) => fillStyle),
            top: box.y,
            right: box.x + box.args[2],
        };
    });
};
const texts = (manager, now) => feedLines(manager, now).map(({ text }) => text);

test('the kill feed keeps four lines for 4 s', (t) => {
    const clock = fakeClock(t);
    const start = clock.now;
    const manager = managerWith('Ann', 'Bob', 'Cat');
    const kills = [['Ann', 'Bob'], ['Bob', 'Ann'], ['Cat', 'Ann'], ['Ann', 'Cat'], ['Bob', 'Cat']];
    kills.forEach(([killer, victim], i) => {
        clock.now = start + i * 100;
        kill(manager, playerDied(victim, killer));
    });

    const newestFirst = ['Bob \u2192 Cat', 'Ann \u2192 Cat', 'Cat \u2192 Ann', 'Bob \u2192 Ann'];
    const lines = feedLines(manager, start + 400);
    assert.deepEqual(lines.map(({ text }) => text), newestFirst);
    assert.ok(lines.every(({ top }, i) => i === 0 || top > lines[i - 1].top), 'the newest is at the top');
    assert.ok(lines.every(({ right }) => right === 790));
    const color = (name) => manager.gameObjects[name].getPlayerColor();
    assert.deepEqual([lines[0].colors[0], lines[0].colors[2]], [color('Bob'), color('Cat')]);

    assert.deepEqual(texts(manager, start + 4099), newestFirst);
    assert.deepEqual(texts(manager, start + 4100), newestFirst.slice(0, 3));
    assert.deepEqual(texts(manager, start + 4399), newestFirst.slice(0, 1));
    assert.deepEqual(texts(manager, start + 4400), []);
});

test('the kill feed survives an unknown player', (t) => {
    const clock = fakeClock(t);
    const manager = managerWith('Ann', 'Bob');
    manager.handleGameStateUpdate({ objectStates: statesById(arrowState('a1')) });

    kill(manager,
        playerDied('Ann', 'left'),
        playerDied('Bob', ''),
        playerDied('left', 'Ann'),
        playerDied('Bob', 'Ann'),
        { type: 'object_destroyed', data: { objectID: 'a1', x: 50, y: 50 } });

    assert.deepEqual(texts(manager, clock.now), ['Ann \u2192 Bob', 'Ann \u2192 ?', '? \u2192 Bob', '? \u2192 Ann']);
    assert.equal('a1' in manager.gameObjects, false, 'later events still apply');
});

test('the kill feed names the lava in place of a killer', (t) => {
    const clock = fakeClock(t);
    const manager = managerWith('Ann');
    const inLava = playerDied('Ann', '');
    inLava.data.cause = 'lava';
    kill(manager, inLava);
    kill(manager, playerDied('Ann', ''));
    assert.deepEqual(texts(manager, clock.now), ['? \u2192 Ann', 'Lava \u2192 Ann']);
});

test('a player who leaves after a kill stays named', (t) => {
    const clock = fakeClock(t);
    const manager = managerWith('Ann', 'Bob');
    const color = manager.gameObjects.Ann.getPlayerColor();
    kill(manager, playerDied('Bob', 'Ann'));
    manager.handleGameStateUpdate({ fullUpdate: true, objectStates: statesById(playerState('Bob')) });

    const [line] = feedLines(manager, clock.now);
    assert.equal(line.text, 'Ann \u2192 Bob');
    assert.equal(line.colors[0], color);
});

test('names in the kill feed are cut to 16 characters', (t) => {
    const clock = fakeClock(t);
    const [long, emoji] = ['ABCDEFGHIJKLMNOPQRSTUV', '\u{1F3F9}'.repeat(20)];
    const manager = managerWith(long, emoji);
    kill(manager, playerDied(emoji, long));
    assert.deepEqual(texts(manager, clock.now), [`ABCDEFGHIJKLMNOP \u2192 ${'\u{1F3F9}'.repeat(16)}`]);
});

test('the kill feed starts below the training box, and is empty after a reset', (t) => {
    const clock = fakeClock(t);
    const manager = managerWith('Ann', 'Bob');
    kill(manager, playerDied('Bob', 'Ann'));
    assert.equal(feedLines(manager, clock.now)[0].top, 10);

    manager.handleGameStateUpdate({ trainingInfo: { tickMultiplier: 1, episode: 1, totalKills: 1, elapsedTime: 2 } });
    const { ctx } = new FakeCanvas();
    manager.drawTrainingInfo(ctx);
    const [box] = ctx.drawn;
    assert.equal(feedLines(manager, clock.now)[0].top, box.y + box.args[3] + 10);

    manager.reset();
    assert.deepEqual(texts(manager, clock.now), []);
});
