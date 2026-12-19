import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Constants } from '../public/Constants.js';
import { GameStateManager } from '../public/GameStateManager.js';
import { OWN_ONLY_SOUNDS, SoundPlayer, SOUNDS } from '../public/Sounds.js';
import { sprites } from '../public/Sprites.js';
import {
    arrowState, FakeAudioContext, FakeCanvas, fakeClock, installFakeBrowser, playerDied, playerState, statesById,
} from './fake-browser.mjs';

const browser = installFakeBrowser();
const { default: game } = await import('../public/GameModule.js');

const SHOT_START = 10_000;
const charging = { sht: true, shts: SHOT_START, ac: 3 };

let stored;

beforeEach(() => {
    stored = {};
    window.AudioContext = FakeAudioContext;
    window.localStorage = {
        getItem: (key) => stored[key] ?? null,
        setItem: (key, value) => { stored[key] = value; },
    };
    FakeAudioContext.created = [];
    sprites.images = {};
});

// A manager that has seen the states, with the sounds it plays listed as
// [name, whether the current player caused it]
const managerWith = (...states) => {
    const manager = new GameStateManager();
    manager.setCanvasSize(800, 800);
    const played = [];
    manager.sounds.play = (name, isOwn) => played.push([name, isOwn]);
    manager.setCurrentPlayerObjectId('p1');
    manager.handleGameStateUpdate({ fullUpdate: true, objectStates: statesById(...states) });
    return { manager, played };
};

const changes = [
    { name: 'shot', sound: 'shot', from: charging, to: { sht: false, ac: 2 } },
    { name: 'shot with the last arrow', sound: 'shot', from: { ...charging, ac: 1 }, to: { sht: false, ac: 0 } },
    { name: 'cancelled shot', sound: null, from: charging, to: { sht: false, ac: 3 } },
    { name: 'charge that starts', sound: null, from: { ac: 3 }, to: charging },
    { name: 'break', sound: 'break', from: charging, to: { sht: false, ac: 3, shcd: SHOT_START + 2800 } },
    { name: 'pickup', sound: 'pickup', from: { ac: 2 }, to: { ac: 3 } },
    { name: 'pickup while charging', sound: 'pickup', from: charging, to: { ...charging, ac: 4 } },
    { name: 'death while charging', sound: null, from: charging, to: { sht: false, dead: true, ac: 3 } },
    { name: 'respawn', sound: null, from: { dead: true, ac: 3 }, to: { ac: 4 } },
    { name: 'movement', sound: null, from: { x: 100 }, to: { x: 120, dx: 300 } },
];

test('each change plays its sound once', (t) => {
    const clock = fakeClock(t);
    for (const id of ['p1', 'p2']) {
        for (const { name, sound, from, to } of changes) {
            const { manager, played } = managerWith(playerState(id, from));
            const next = { objectStates: statesById(playerState(id, to)) };
            manager.handleGameStateUpdate(next);
            manager.handleGameStateUpdate(next);
            // The cues of a bow are heard only by its player
            const heard = sound && (id === 'p1' || !OWN_ONLY_SOUNDS.has(sound));
            assert.deepEqual(played, heard ? [[sound, id === 'p1']] : [], `${name} of ${id}`);
        }
    }

    // An arrow's landing is caused by whoever shot it
    for (const own of ['p1', 'p2']) {
        const { manager, played } = managerWith(arrowState('a', { own }));
        const landed = { objectStates: statesById(arrowState('a', { own, dx: 0, ag: true })) };
        manager.handleGameStateUpdate(landed);
        manager.handleGameStateUpdate(landed);
        assert.deepEqual(played, [['landing', own === 'p1']]);
    }

    for (const killerID of ['p1', 'p2']) {
        const { manager, played } = managerWith(playerState('p1'), playerState('p2'), playerState('p3'));
        manager.handleGameStateUpdate({
            objectStates: statesById(playerState('p3', { dead: true })),
            events: [playerDied('p3', killerID)],
        });
        assert.deepEqual(played, [['kill', killerID === 'p1']]);
    }

    // Full charge comes with time, not with a message
    for (const id of ['p1', 'p2']) {
        const { manager, played } = managerWith(playerState(id, { ac: 3 }));
        const chargeAt = clock.now;
        manager.handleGameStateUpdate({ objectStates: statesById(playerState(id, charging)) });
        const { ctx } = new FakeCanvas();
        const fullMs = Constants.SHOT_FULL_CHARGE_SEC * 1000;
        manager.render(ctx, chargeAt + fullMs - 1);
        assert.deepEqual(played, []);
        for (const ms of [0, 16, 500, 1500]) manager.render(ctx, chargeAt + fullMs + ms);
        assert.deepEqual(played, id === 'p1' ? [['fullCharge', true]] : [], 'only its player hears it');
    }
});

test('a shot that ends before full charge, or is seen again only after the break, has no full charge sound', (t) => {
    const clock = fakeClock(t);
    const { ctx } = new FakeCanvas();

    const { manager, played } = managerWith(playerState('p1', { ac: 3 }));
    const chargeAt = clock.now;
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', charging)) });
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { ac: 3 })) });
    manager.render(ctx, chargeAt + 900);
    assert.deepEqual(played, []);

    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', charging)) });
    manager.render(ctx, chargeAt + 1800);
    assert.deepEqual(played, []);
});

test('the current player hears its bow get ready after a shot or a break, once', (t) => {
    const clock = fakeClock(t);
    const { ctx } = new FakeCanvas();
    for (const [end, cooldownSec] of [
        [{ sht: false, ac: 2 }, Constants.SHOT_COOLDOWN_SEC],
        [{ sht: false, ac: 3, shcd: SHOT_START + 2800 }, Constants.SHOT_BREAK_COOLDOWN_SEC],
    ]) {
        for (const id of ['p1', 'p2']) {
            const { manager, played } = managerWith(playerState(id, charging));
            const endAt = clock.now;
            manager.handleGameStateUpdate({ objectStates: statesById(playerState(id, end)) });
            played.length = 0;
            manager.render(ctx, endAt + cooldownSec * 1000 - 1);
            assert.deepEqual(played, []);
            for (const ms of [0, 16, 500]) manager.render(ctx, endAt + cooldownSec * 1000 + ms);
            assert.deepEqual(played, id === 'p1' ? [['ready', true]] : [], `ready for ${id}`);
        }
    }

    // A cancel has no cooldown
    const { manager, played } = managerWith(playerState('p1', charging));
    const endAt = clock.now;
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { sht: false, ac: 3 })) });
    for (const ms of [0, 600, 1200]) manager.render(ctx, endAt + ms);
    assert.deepEqual(played, []);
});

test('only the current player hears that it can dash again, once', (t) => {
    const clock = fakeClock(t);
    const { ctx } = new FakeCanvas();
    const cooldownMs = Constants.DASH_COOLDOWN_SEC * 1000;
    for (const id of ['p1', 'p2']) {
        const { manager, played } = managerWith(playerState(id, { dcd: 0 }));
        const dashAt = clock.now;
        manager.handleGameStateUpdate({ objectStates: statesById(playerState(id, { dsh: true, dcd: SHOT_START + 500 })) });
        manager.handleGameStateUpdate({ objectStates: statesById(playerState(id, { dsh: false, dcd: SHOT_START + 500 })) });
        manager.render(ctx, dashAt + cooldownMs - 1);
        assert.deepEqual(played, []);
        for (const ms of [0, 16, 500]) manager.render(ctx, dashAt + cooldownMs + ms);
        assert.deepEqual(played, id === 'p1' ? [['dashReady', true]] : [], `dash of ${id}`);
    }

    // A room reset moves dcd with no dash
    const { manager, played } = managerWith(playerState('p1', { dcd: 0 }));
    const resetAt = clock.now;
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { dcd: SHOT_START })) });
    for (const ms of [0, 600, 1200]) manager.render(ctx, resetAt + ms);
    assert.deepEqual(played, []);
});

test('a ready or dash-ready sound heard too late, as after a hidden page, is skipped', (t) => {
    const clock = fakeClock(t);
    const { ctx } = new FakeCanvas();
    const late = Constants.CUE_SOUND_LATE_MS;
    for (const lateness of [late - 1, late]) {
        const { manager, played } = managerWith(playerState('p1', { ...charging, dcd: 0 }));
        const endAt = clock.now;
        manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { sht: false, ac: 2, dcd: 0 })) });
        manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { ac: 2, dsh: true, dcd: SHOT_START + 500 })) });
        played.length = 0;
        // The shot and the dash end their cooldowns at the same time
        const dueAt = endAt + Constants.SHOT_COOLDOWN_SEC * 1000;
        manager.render(ctx, dueAt + lateness);
        manager.render(ctx, dueAt + lateness + 500);
        assert.deepEqual(played, lateness < late ? [['ready', true], ['dashReady', true]] : [], `${lateness} ms late`);
    }
});

test('a death, a cloak or a new charge before the cooldown ends leaves no ready sound', (t) => {
    const clock = fakeClock(t);
    const { ctx } = new FakeCanvas();
    for (const [name, after] of [
        ['death', { dead: true, ac: 2 }],
        ['cloak', { clk: true, ac: 2 }],
        ['new charge', { ...charging, ac: 2 }],
    ]) {
        const { manager, played } = managerWith(playerState('p1', { ...charging, dcd: 0 }));
        const endAt = clock.now;
        manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { sht: false, ac: 2, dsh: true, dcd: SHOT_START + 500 })) });
        manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { ...after, dcd: SHOT_START + 500 })) });
        played.length = 0;
        for (const ms of [0, 100, 500, 600, 1200]) manager.render(ctx, endAt + ms);
        const heard = played.map(([sound]) => sound).filter(sound => sound === 'ready' || sound === 'dashReady');
        // A new charge ends only the shot's cooldown
        assert.deepEqual(heard, name === 'new charge' ? ['dashReady'] : [], name);
    }
});

test('no ready sound after the last arrow, and no dash-ready sound until a committed player lands', (t) => {
    const clock = fakeClock(t);
    const { ctx } = new FakeCanvas();
    const last = managerWith(playerState('p1', { ...charging, ac: 1 }));
    const endAt = clock.now;
    last.manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { sht: false, ac: 0 })) });
    last.played.length = 0;
    for (const ms of [500, 520, 1000]) last.manager.render(ctx, endAt + ms);
    assert.deepEqual(last.played, []);

    // A jump, then an air dash: both air moves used
    const { manager, played } = managerWith(playerState('p1', { dcd: 0, jc: 1 }));
    const dashAt = clock.now;
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { dsh: true, dcd: SHOT_START + 500, jc: 2 })) });
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { dsh: false, dcd: SHOT_START + 500, jc: 2 })) });
    // A frame comes every 16 ms or so
    for (let ms = 500; ms < 2000; ms += 16) manager.render(ctx, dashAt + ms);
    assert.deepEqual(played, [], 'still in the air');
    clock.now = dashAt + 2000;
    manager.handleGameStateUpdate({ objectStates: statesById(playerState('p1', { dsh: false, dcd: SHOT_START + 500, jc: 0 })) });
    manager.render(ctx, dashAt + 2000);
    manager.render(ctx, dashAt + 2100);
    assert.deepEqual(played, [['dashReady', true]], 'heard on landing, once');
});

test('joining and resets are silent', (t) => {
    const clock = fakeClock(t);
    const states = [
        playerState('p1', charging), playerState('p2', { ac: 3 }), playerState('p3', { dead: true }),
        arrowState('a1'), arrowState('a2', { ag: true, dx: 0 }),
    ];
    const { manager, played } = managerWith(...states);
    manager.render(new FakeCanvas().ctx, clock.now + 2500);
    assert.deepEqual(played, [], 'joining, with a shot charging since before');

    for (const fullUpdate of [true, false]) {
        for (const before of [{ ac: 3 }, charging, { ac: 3, dead: true }]) {
            const reset = managerWith(playerState('p1', before), playerState('p2', before));
            const after = { ac: 4, shcd: SHOT_START + 1500 };
            reset.manager.handleGameStateUpdate({
                fullUpdate,
                objectStates: statesById(playerState('p1', after), playerState('p2', after)),
            });
            assert.deepEqual(reset.played, [], `reset by a ${fullUpdate ? 'full' : 'partial'} update`);
        }
    }
});

test('no audio leaves the game running', (t) => {
    const clock = fakeClock(t);
    const error = t.mock.method(console, 'error', () => {});
    const playGame = () => {
        game.cleanupGame();
        const canvas = new FakeCanvas();
        game.initGame(canvas, 'room', 'p1', 'token', 800, 800);
        const update = (payload) => game.handleMessage({ data: JSON.stringify({ type: 'GameState', payload }) });
        update({ fullUpdate: true, objectStates: statesById(playerState('p1', { ac: 2 }), playerState('p2', { x: 300 })) });
        update({ objectStates: statesById(playerState('p1', { ac: 3 })), events: [playerDied('p2', 'p1')] });
        game.animate(clock.now + 100);
        assert.ok(canvas.ctx.drawn.some(({ name, x }) => name === 'arc' && x > 50), 'the players are drawn');
        assert.equal(error.mock.callCount(), 0);
    };

    playGame();
    assert.equal(FakeAudioContext.created.length, 0, 'nothing is opened before the first click or key');

    for (const AudioContext of [undefined, class { constructor() { throw new Error('no audio device'); } }]) {
        window.AudioContext = AudioContext;
        browser.dispatch('mousedown', { button: 1 });
        browser.dispatch('keydown', { key: 'x' });
        playGame();
    }

    // A browser that still refuses: the sounds are dropped, not kept for later
    window.AudioContext = class extends FakeAudioContext {
        resume() { return Promise.reject(new Error('not allowed')); }
    };
    browser.dispatch('keydown', { key: 'x' });
    playGame();
    assert.deepEqual(FakeAudioContext.created[0].started, []);

    // With sound, the same game plays
    FakeAudioContext.created[0].resume = FakeAudioContext.prototype.resume;
    browser.dispatch('mousedown', { button: 1 });
    playGame();
    assert.equal(FakeAudioContext.created.length, 1);
    assert.equal(FakeAudioContext.created[0].started.length, SOUNDS.pickup.length + SOUNDS.kill.length);
});

const unlockedPlayer = () => {
    const player = new SoundPlayer();
    player.unlock();
    return { player, started: player.audioCtx.started };
};

test('every sound can be played, and is quieter from another player', (t) => {
    const clock = fakeClock(t);
    const { player, started } = unlockedPlayer();
    const { currentTime } = player.audioCtx;
    for (const [name, layers] of Object.entries(SOUNDS)) {
        started.length = 0;
        player.play(name, true);
        clock.now += 1000;
        player.play(name, false);
        clock.now += 1000;

        assert.equal(started.length, 2 * layers.length, name);
        const [own, others] = [started.slice(0, layers.length), started.slice(layers.length)];
        others.forEach(({ peak }, i) => assert.ok(peak > 0 && peak < own[i].peak, name));
        layers.forEach(({ at = 0, sec }, i) => {
            assert.equal(own[i].start, currentTime + at, name);
            assert.equal(own[i].stop, currentTime + at + sec, name);
        });
    }
});

test('the same sound does not start twice within 50 ms', (t) => {
    const clock = fakeClock(t);
    const { player, started } = unlockedPlayer();
    const startsAfter = (name, ms) => {
        clock.now += ms;
        const before = started.length;
        player.play(name, true);
        return started.length > before;
    };

    assert.equal(startsAfter('landing', 0), true);
    assert.equal(startsAfter('landing', 49), false);
    assert.equal(startsAfter('shot', 0), true, 'another sound may');
    assert.equal(startsAfter('landing', 1), true);
});

test('M and the button mute, and the choice is kept', (t) => {
    const clock = fakeClock(t);
    const muted = [];
    game.cleanupGame();
    game.gameStateManager.sounds = new SoundPlayer();
    game.initGame(new FakeCanvas(), 'room', 'p1', 'token', 800, 800, { onMutedChange: (isMuted) => muted.push(isMuted) });
    const playedAfter = (act) => {
        act();
        clock.now += 1000;
        const { audioCtx } = game.gameStateManager.sounds;
        const before = audioCtx.started.length;
        game.gameStateManager.sounds.play('shot', true);
        return audioCtx.started.length > before;
    };

    assert.equal(playedAfter(() => browser.dispatch('keydown', { key: 'm' })), false);
    assert.equal(new SoundPlayer().muted, true, 'after a reload');
    assert.equal(playedAfter(() => game.toggleMuted()), true);
    assert.equal(new SoundPlayer().muted, false, 'after a reload');
    assert.deepEqual(muted, [true, false]);

    // Not a shortcut, a held key, or typing in the lobby
    for (const event of [{ metaKey: true }, { ctrlKey: true }, { altKey: true }, { repeat: true }, { target: { closest: () => ({}) } }]) {
        browser.dispatch('keydown', { key: 'm', ...event });
    }
    assert.equal(game.isMuted(), false);
});

test('a mute that cannot be stored holds until the page closes', () => {
    Object.defineProperty(window, 'localStorage', { configurable: true, get: () => { throw new Error('denied'); } });
    const player = new SoundPlayer();
    assert.equal(player.muted, false);
    player.setMuted(true);
    assert.equal(player.muted, true);
    delete window.localStorage;
});
